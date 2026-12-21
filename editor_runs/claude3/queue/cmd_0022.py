# Causal test edit H7: zero o_proj columns of the 7 strongest induction heads (necessity test for loop lock-in)
HEADS7=[(15,7),(23,5),(11,1),(19,5),(23,7),(23,0),(23,4)]
def set_heads(heads, scale):
    byL=collections.defaultdict(list)
    for L,h in heads: byL[L].append(h)
    for L,hs in byL.items():
        n=f'model.language_model.layers.{L}.self_attn.o_proj.weight'; W=load_original(n).clone()
        for h in hs: W[:, h*256:(h+1)*256] *= scale
        save_edit(n, W)
        print(n, 'heads',hs,'scale',scale, 'rel change %.3f'%float((W-load_original(n)).norm()/load_original(n).norm()))
set_heads(HEADS7, 0.0)
print(edited())
# also record baseline numbers for later comparison
BASE={}
for a,I in enumerate(INFO):
    s0,p,K,n=I['s0'],I['p'],I['K'],I['n']
    BASE[a]=dict(pre=float(np.nanmean(LP[a,I['npr']:s0-300])), near=float(np.nanmean(LP[a,s0-300:s0])), cyc=[float(np.array(LP[a,s0+c*p:min(s0+(c+1)*p,n)]).mean()) for c in range(K)])
print(BASE)
open(os.path.join(WORK,'notes.md'),'a').write("""- repetition direction (late cycles - cycle 0, matched tokens): |d|/|h| ~0.25-0.35 in layers 10-22, cos between texts .76 (L2) -> ~.3 (L10-22).
- repetition neurons (consistent both texts, eff=delta/sd): L11N1700 +.18/+.19 (eff 5.4), L12N1226 +.27/+.59, L10N2480 -, L9N42 +, L12N161 -, L10N825 +, L11N498 +, L14N639 +; concentrated in blocks 7-15.
- EDIT TEST H7 (necessity): zero o_proj cols of heads (15,7),(23,5),(11,1),(19,5),(23,7),(23,0),(23,4) -> TF edited pass on same 2 texts.
""")
