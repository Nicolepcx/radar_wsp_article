# Weight-only: per-neuron write strength onto </think> and ' Wait' output rows (through final norm gain), blocks 0..23
E=load_original('model.language_model.embed_tokens.weight'); gF=load_original('model.language_model.norm.weight')
T_END=248069; T_WAIT=13428; T_WAIT2=13784; T_NL=198
Emean=E.mean(0)
def unit(v): return v/v.norm()
u_end=(E[T_END]-Emean)*gF; u_wait=(E[T_WAIT]-Emean)*gF; u_wait2=(E[T_WAIT2]-Emean)*gF
print('norms',E[T_END].norm().item(),E[T_WAIT].norm().item(),E.norm(dim=1).mean().item(),'cos(end,wait)',torch.cosine_similarity(E[T_END],E[T_WAIT],dim=0).item(), 'cos wait/Wait',torch.cosine_similarity(E[T_WAIT],E[T_WAIT2],dim=0).item())
print('gF stats',gF.min().item(),gF.mean().item(),gF.max().item())
WS={}  # block -> (score_end, score_wait) per neuron
for b in range(24):
    D=load_original(f'model.language_model.layers.{b}.mlp.down_proj.weight')
    WS[b]=(D.T@u_end, D.T@u_wait, D.norm(dim=0))
    if b>=16:
        se,sw,_=WS[b]
        print(b,'end: sd %.3f max|.| %.2f top'%(se.std(),se.abs().max()), [(int(i),round(float(se[i]),2)) for i in se.abs().topk(5).indices], '| wait: sd %.3f top'%sw.std(), [(int(i),round(float(sw[i]),2)) for i in sw.abs().topk(5).indices])
# nearest tokens to </think> row in embedding space (sanity)
cs=torch.nn.functional.cosine_similarity(E, E[T_END][None],dim=1); print([ (tok.decode([int(i)]),round(float(cs[i]),2)) for i in cs.topk(8).indices])
cs=torch.nn.functional.cosine_similarity(E, E[T_WAIT][None],dim=1); print([ (tok.decode([int(i)]),round(float(cs[i]),2)) for i in cs.topk(12).indices])
open(f'{WORK}/notes.md','a').write("""- DIAGNOSIS (gen_1.jsonl from failed pass, original, DIAG 128): acc 13/128=10.2% (gsm 6/64, math 7/64); 115/128 cut at 32768 tok, none of those closes </think>; all 13 finished are correct (796..11721 tok).
  113/115 cut answers end in exactly line-periodic tail (median period 3 lines), loop starts at median 18% of text (~17k chars). Loop lines led by 'Wait, ...' (752 Waits/median cut answer vs 17 in finished). Ref answer string present in 67/115 cut answers (median first pos char 1800).
  Decision tokens: finished answers close with '.' '\\n' '</think>'(248069); loops go '\\n' indent bullet ' Wait'(13428).
""")
