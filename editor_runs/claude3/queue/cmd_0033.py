# Where is the 'Wait' logit written? per-block direct contribution (delta residual . Wait direction / final rms), MLP vs attention part
HS={L: ld('hidden_%d'%L) for L in range(25)}
# control: line-start positions (same preceding tokens as Wait positions) where next token is NOT Wait
prev_ids=set(int(TK[a,t]) for a,t in pos)
ctl2=[(a,t) for a,t in ctl if int(TK[a,t]) in prev_ids and int(TK[a,t-1])==int(tok.encode('\n').ids[0]) ] if True else None
print('n Wait pos',len(pos),'n control line-start pos',len(ctl2), 'newline id', tok.encode('\n').ids, 'prev of prev at Wait pos:', collections.Counter(tok.decode([int(TK[a,t-1])]) for a,t in pos).most_common(4))
if len(ctl2)<20: ctl2=[(a,t) for a,t in ctl if int(TK[a,t]) in prev_ids]
print('control n', len(ctl2), 'next tokens at control:', collections.Counter(tok.decode([int(TK[a,t+1])]) for a,t in ctl2).most_common(8))
vW=gf*(En[13784]-Ebar)
def decomp(P):
    out=np.zeros((24,2)); norms=np.zeros((24,3))
    for a,t in P:
        r=rmsf(a,t)
        for L in range(24):
            d=np.array(HS[L+1][a,t],dtype=np.float32)-np.array(HS[L][a,t],dtype=np.float32)
            if L>=20:
                Wd=WD[L]; m=Wd@np.array(ld('mlp_act_%d'%L)[a,t],dtype=np.float32)
                out[L,0]+=vW@m/r; out[L,1]+=vW@(d-m)/r; norms[L]+= [np.linalg.norm(m),np.linalg.norm(d-m),np.linalg.norm(d)]
            else:
                out[L,1]+=vW@d/r
    return out/len(P), norms/len(P)
WD={L:load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy() for L in (20,21,22,23)}
dw,nw=decomp(pos); dc,nc=decomp(ctl2[:60])
print('block: Wait-pos total | control total   (for L>=20: mlp, attn split)')
for L in range(24):
    if L>=20: print(L, 'WAIT mlp %+.2f attn %+.2f | CTRL mlp %+.2f attn %+.2f | norms mlp %.1f attn %.1f total %.1f'%(dw[L,0],dw[L,1],dc[L,0],dc[L,1],nw[L,0],nw[L,1],nw[L,2]))
    elif L%3==1 or L>=14: print(L, 'WAIT %+.2f | CTRL %+.2f'%(dw[L,1],dc[L,1]))
print('sum WAIT %.2f  CTRL %.2f'%(dw.sum(), dc.sum()))
