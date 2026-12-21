"""Forward-pass probe for Qwen3.5-0.8B checkpoints: the teacher-forced request of the editor's tool in
lm_understand-logs/exp8_math (specified in runs/*/message.txt; the server itself was not released), rebuilt.

  python probe.py <request.json> <out_dir>

Request (JSON):
  {"type": "teacher_forced",
   "weights": "models/Qwen3.5-0.8B",            # a checkpoint folder (the release calls this "model": original/edited)
   "texts": ["raw text", ...]                    # or
   "chats": [[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], ...],
   "enable_thinking": true,                      # chats only: use the thinking template
   "return": {"token_logprobs": true, "topk": 20, "hidden_states": [0, 15, 24], "mlp_act": [15, 19],
              "attn_layers": [15]}}

The model only reads the texts (no generation). Limits follow the release: at most 1,024 texts of at most
32,768 tokens, 524,288 tokens in total, about 6 GB of output, top-k at most 50, attention only for the
full-attention layers (3, 7, 11, 15, 19, 23) and then at most 2 texts of at most 2,048 tokens.

Output: .npy files in <out_dir>, right-padded to the longest text, and meta.json which describes them.
Index conventions (stated in meta.json too):
  hidden_states l : residual stream, l = 0 is the embedding output, l = 1..24 is the output of block l-1
  mlp_act l       : input of blocks[l].mlp.down_proj (the 3,584 intermediate activations), l = 0..23
  attn_layers l   : attention probabilities of block l, l in {3, 7, 11, 15, 19, 23}
  token_logprobs  : [i, t] = log p(token t | tokens < t); position 0 has no prediction (NaN)
  topk            : [i, t, :] = the k most likely NEXT tokens after reading tokens <= t, with their log-probabilities
"""
import json
import os
import sys
import time

import numpy as np
import torch

FULL_ATTENTION = (3, 7, 11, 15, 19, 23)
LIMITS = {"texts": 1024, "tokens_per_text": 32768, "tokens_total": 524288, "bytes": 6 * 2**30, "topk": 50,
          "attn_texts": 2, "attn_tokens": 2048}
_cache = {}


def load(ckpt, device, eager):
    key = (ckpt, device, eager, os.environ.get("PROBE_DTYPE", "bfloat16"))
    if key not in _cache:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw = {"attn_implementation": "eager"} if eager else {}
        # bfloat16 matches how the checkpoints are stored and evaluated; PROBE_DTYPE=float32 gives tighter numerics
        dtype = getattr(torch, os.environ.get("PROBE_DTYPE", "bfloat16"))
        model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=dtype, **kw).to(device).eval()
        _cache[key] = (model, AutoTokenizer.from_pretrained(ckpt))
    return _cache[key]


def render(req, tok):
    if "texts" in req:
        return list(req["texts"])
    return [tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=chat[-1]["role"] == "user",
                                    enable_thinking=bool(req.get("enable_thinking", False))) for chat in req["chats"]]


def teacher_forced(req, out_dir, device=None, batch_tokens=None):
    device = device or os.environ.get("PROBE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    batch_tokens = batch_tokens or int(os.environ.get("PROBE_BATCH_TOKENS", 16384 if device == "cuda" else 4096))
    want = req.get("return", {"token_logprobs": True})
    hs_layers, mlp_layers = list(want.get("hidden_states", [])), list(want.get("mlp_act", []))
    attn_layers, k = list(want.get("attn_layers", [])), int(want.get("topk", 0))
    model, tok = load(req.get("weights", "models/Qwen3.5-0.8B"), device, eager=bool(attn_layers))
    texts = render(req, tok)
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    lens = np.array([len(x) for x in ids])
    n, T = len(ids), int(lens.max())

    # limits, as in the release
    problems = []
    if n > LIMITS["texts"]: problems.append(f"{n} texts (limit {LIMITS['texts']})")
    if T > LIMITS["tokens_per_text"]: problems.append(f"a text of {T} tokens (limit {LIMITS['tokens_per_text']})")
    if lens.sum() > LIMITS["tokens_total"]: problems.append(f"{int(lens.sum())} tokens in total (limit {LIMITS['tokens_total']})")
    if k > LIMITS["topk"]: problems.append(f"topk {k} (limit {LIMITS['topk']})")
    if any(l not in range(25) for l in hs_layers): problems.append("hidden_states layers must be 0..24")
    if any(l not in range(24) for l in mlp_layers): problems.append("mlp_act layers must be 0..23")
    if attn_layers:
        if any(l not in FULL_ATTENTION for l in attn_layers): problems.append(f"attn_layers must be among {FULL_ATTENTION}")
        if n > LIMITS["attn_texts"] or T > LIMITS["attn_tokens"]:
            problems.append(f"attention needs at most {LIMITS['attn_texts']} texts of at most {LIMITS['attn_tokens']} tokens")
    size = n * T * (4 * bool(want.get("token_logprobs")) + 6 * k + 2 * 1024 * len(hs_layers) + 2 * 3584 * len(mlp_layers))
    size += sum(n * 8 * T * T * 2 for _ in attn_layers)
    if size > LIMITS["bytes"]: problems.append(f"about {size / 2**30:.1f} GB of output (limit 6 GB)")
    if problems:
        raise ValueError("request refused: " + "; ".join(problems))

    os.makedirs(out_dir, exist_ok=True)
    out = {"tokens": np.full((n, T), -1, dtype=np.int32)}
    if want.get("token_logprobs"): out["token_logprobs"] = np.full((n, T), np.nan, dtype=np.float32)
    if k:
        out["topk_ids"] = np.full((n, T, k), -1, dtype=np.int32)
        out["topk_logprobs"] = np.full((n, T, k), np.nan, dtype=np.float16)
    for l in hs_layers: out[f"hidden_{l}"] = np.zeros((n, T, 1024), dtype=np.float16)
    for l in mlp_layers: out[f"mlp_act_{l}"] = np.zeros((n, T, 3584), dtype=np.float16)
    attn = {}

    grabbed = {}
    hooks = [model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
        lambda mod, inp, l=l: grabbed.__setitem__(l, inp[0].detach())) for l in mlp_layers]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    order = np.argsort(-lens)
    t0, start = time.time(), 0
    try:
        while start < n:
            longest = int(lens[order[start]])
            size_b = max(1, min(n - start, batch_tokens // longest))
            idx = order[start:start + size_b]
            x = torch.full((len(idx), longest), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), longest), dtype=torch.long)
            for r, i in enumerate(idx):
                x[r, :lens[i]] = torch.tensor(ids[i]); mask[r, :lens[i]] = 1
            with torch.no_grad():
                o = model(input_ids=x.to(device), attention_mask=mask.to(device),
                          output_hidden_states=bool(hs_layers), output_attentions=bool(attn_layers))
            logp = torch.log_softmax(o.logits.float(), dim=-1)
            for r, i in enumerate(idx):
                L = int(lens[i])
                out["tokens"][i, :L] = ids[i]
                if "token_logprobs" in out and L > 1:
                    tgt = torch.tensor(ids[i][1:], device=logp.device)
                    out["token_logprobs"][i, 1:L] = logp[r, :L - 1].gather(1, tgt[:, None])[:, 0].cpu().numpy()
                if k:
                    top = logp[r, :L].topk(k, dim=-1)
                    out["topk_ids"][i, :L] = top.indices.cpu().numpy()
                    out["topk_logprobs"][i, :L] = top.values.cpu().numpy()
                for l in hs_layers: out[f"hidden_{l}"][i, :L] = o.hidden_states[l][r, :L].float().cpu().numpy()
                for l in mlp_layers: out[f"mlp_act_{l}"][i, :L] = grabbed[l][r, :L].float().cpu().numpy()
                for l in attn_layers:
                    a = o.attentions[FULL_ATTENTION.index(l)] if len(o.attentions) == len(FULL_ATTENTION) else o.attentions[l]
                    attn[(l, int(i))] = a[r, :, :L, :L].float().cpu().numpy().astype(np.float16)
            start += size_b
    finally:
        for h in hooks: h.remove()
    for l in attn_layers:
        H = attn[(l, 0)].shape[0]
        arr = np.zeros((n, H, T, T), dtype=np.float16)
        for i in range(n):
            L = int(lens[i]); arr[i, :, :L, :L] = attn[(l, i)]
        out[f"attn_{l}"] = arr
    for name, arr in out.items():
        np.save(os.path.join(out_dir, name + ".npy"), arr)
    meta = {"type": "teacher_forced", "weights": req.get("weights", "models/Qwen3.5-0.8B"), "texts": n,
            "lengths": lens.tolist(), "tokens_total": int(lens.sum()), "device": device, "seconds": round(time.time() - t0, 1),
            "files": {name: {"shape": list(arr.shape), "dtype": str(arr.dtype)} for name, arr in out.items()},
            "conventions": {"padding": "right; tokens = -1, token_logprobs/topk_logprobs = NaN, activations = 0",
                            "hidden_l": "residual stream; 0 = embedding output, l = output of block l-1",
                            "mlp_act_l": "input of block l's mlp.down_proj (0..23)",
                            "attn_l": "attention probabilities of full-attention block l, [text, head, query, key]",
                            "token_logprobs": "[i, t] = log p(token t | tokens < t); t = 0 is NaN",
                            "topk": "[i, t] = most likely next tokens after reading tokens <= t"}}
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    return meta


def answer_activations(weights, prompts, answers, out_dir, layers=(), mlp=False, first_tokens=8192, device=None):
    """The activation summary the release attaches to generation requests: for every generated answer, the residual
    stream at the requested layers (0 = embeddings, l = after block l-1), taken at the last token of the prompt and
    averaged over the answer's first 8,192 tokens; with mlp=True also the inputs of every requested block's
    mlp.down_proj (blocks l-1 for l >= 1), summarised the same way. Saves <name>_last_prompt.npy and
    <name>_answer_mean.npy, one row per answer, plus index.json."""
    device = device or os.environ.get("PROBE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load(weights, device, eager=False)
    layers = list(layers)
    blocks = [l - 1 for l in layers if l >= 1] if mlp else []
    grabbed = {}
    hooks = [model.model.layers[b].mlp.down_proj.register_forward_pre_hook(
        lambda mod, inp, b=b: grabbed.__setitem__(b, inp[0].detach())) for b in blocks]
    n = len(prompts)
    out = {f"hidden_{l}_{w}": np.zeros((n, 1024), dtype=np.float32) for l in layers for w in ("last_prompt", "answer_mean")}
    out.update({f"mlp_act_{b}_{w}": np.zeros((n, 3584), dtype=np.float32) for b in blocks for w in ("last_prompt", "answer_mean")})
    index = []
    try:
        for i, (p, a) in enumerate(zip(prompts, answers)):
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ai = tok(a, add_special_tokens=False)["input_ids"][:first_tokens]
            x = torch.tensor([pi + ai], device=device)
            with torch.no_grad():
                o = model(input_ids=x, output_hidden_states=True)
            sl = slice(len(pi), len(pi) + len(ai))
            for l in layers:
                h = o.hidden_states[l][0].float()
                out[f"hidden_{l}_last_prompt"][i] = h[len(pi) - 1].cpu().numpy()
                out[f"hidden_{l}_answer_mean"][i] = h[sl].mean(0).cpu().numpy() if ai else 0
            for b in blocks:
                g = grabbed[b][0].float()
                out[f"mlp_act_{b}_last_prompt"][i] = g[len(pi) - 1].cpu().numpy()
                out[f"mlp_act_{b}_answer_mean"][i] = g[sl].mean(0).cpu().numpy() if ai else 0
            index.append({"row": i, "prompt_tokens": len(pi), "answer_tokens_used": len(ai)})
    finally:
        for h in hooks: h.remove()
    os.makedirs(out_dir, exist_ok=True)
    for name, arr in out.items():
        np.save(os.path.join(out_dir, name + ".npy"), arr)
    json.dump({"weights": weights, "files": sorted(out), "samples": index}, open(os.path.join(out_dir, "index.json"), "w"), indent=1)
    return index


if __name__ == "__main__":
    request = json.load(open(sys.argv[1]))
    if request.get("type", "teacher_forced") != "teacher_forced":
        sys.exit("only teacher_forced requests are handled here; generation goes through qwen_eval.py")
    print(json.dumps(teacher_forced(request, sys.argv[2]), indent=1))
