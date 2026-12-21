import json, collections, random, sys, torch
sys.path.insert(0,'/workspace/edit/tools'); import editlib as E
from transformers import AutoModelForCausalLM, AutoTokenizer
tok=AutoTokenizer.from_pretrained(E.ORIGINAL)
WAIT=[13784,13428,3655,11158]
def load(path=E.ORIGINAL):
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager").cuda().eval()
def rows(split): return [json.loads(l) for l in open(f'/workspace/edit/results/original__{split}__nothink__4096__s4__n100_full.jsonl')]
def build(split, maxw=3, seed=0, maxlen=3000):
    """returns list of (ids, Dpos, Cpos, row). pos = index t (in full ids) of token whose next token is Wait (D) or a matched non-Wait (C)."""
    rng=random.Random(seed); R=rows(split); out=[]; W=set(WAIT)
    prevD=collections.Counter(); items=[]
    for r in R:
        p=tok(r['prompt'],add_special_tokens=False).input_ids; t=tok(r['text'],add_special_tokens=False).input_ids
        ids=p+t; idx=[i for i in range(len(p)+20,len(ids)) if ids[i] in W][:maxw]
        idx=[i for i in idx if i<maxlen]
        items.append((r,ids,len(p),idx))
        for i in idx: prevD[ids[i-1]]+=1
    for r,ids,lp,idx in items:
        D=[i-1 for i in idx]; C=[]
        if not idx and not r['cut']:      # clean finished attempt: matched control positions
            cand=[i for i in range(lp+20,min(len(ids)-1,maxlen)) if ids[i] in prevD and ids[i+1] not in W]
            # sample proportional to prevD frequency
            if cand:
                w=[prevD[ids[i]] for i in cand]
                # normalise by how common the token is in this text
                cnt=collections.Counter(ids[i] for i in cand); w=[prevD[ids[i]]/cnt[ids[i]] for i in cand]
                C=sorted(set(rng.choices(cand,weights=w,k=4)))
        if D or C: out.append((ids[:max(D+C)+2],D,C,r))
    return out
