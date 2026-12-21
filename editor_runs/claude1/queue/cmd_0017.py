# Where is the </think>-vs-indent gap produced in the last block? Decompose recorded h24 = h23 + attn23 + mlp23 along d = (E_end - E_indent)*g
D23=load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy()
d=(Ee-Ei)
def dec(i,t):
    m=D23@A[23][i,t]; a=H[24][i,t]-H[23][i,t]-m; r=rms(H[24][i,t])
    return np.array([H[23][i,t]@d, a@d, m@d])/r, r
print('pos: [h23, attn23, mlp23] contributions to (</think> - indent) logit, in nats')
x,_=dec(1,tc); print('closing',np.round(x,2),'sum',x.sum().round(2))
L0=np.array([dec(0,t)[0] for t in nl0]); L1=np.array([dec(1,t)[0] for t in nl1])
print('loop-text NL mean',np.round(L0.mean(0),2),'sd',np.round(L0.std(0),2)); print('text1 other NL mean',np.round(L1.mean(0),2),'sd',np.round(L1.std(0),2))
print('norms: mlp23 out rms',rms(D23@A[23][0,nl0[5]]),'attn23 rms',rms(H[24][0,nl0[5]]-H[23][0,nl0[5]]-D23@A[23][0,nl0[5]]))
# per-neuron in mlp23 along d: closing vs NL baseline
wd=D23.T@d
base=np.concatenate([A[23][1,nl1],A[23][0,nl0]])
cb=base.mean(0)*wd; cc=A[23][1,tc]*wd
o=np.argsort(cb)
print('most negative neurons at ordinary NL (contrib units; /3.8 for nats): [neuron, baseline contrib, closing contrib, baseline act mean, act sd, closing act]')
for j in o[:14]: print('  n%d  %.2f  %.2f  act %.2f sd %.2f  close %.2f  w %.2f'%(j,cb[j],cc[j],base[:,j].mean(),base[:,j].std(),A[23][1,tc,j],wd[j]))
print('most positive at closing:')
for j in np.argsort(-(cc-cb))[:14]: print('  n%d  base %.2f  close %.2f  act %.2f -> %.2f  w %.2f'%(j,cb[j],cc[j],base[:,j].mean(),A[23][1,tc,j],wd[j]))
print('sum base %.2f sum close %.2f ; cumulative of top-k (close-base):'%(cb.sum(),cc.sum()),[round(float(np.sort(cc-cb)[::-1][:k].sum()),1) for k in (5,10,20,50,100,3584)])
# are these neurons also active on all tokens? mean |act| over all tokens of text0
allm=np.abs(A[23][0,:n0]).mean(0); print('all-token mean|act| for top5 neg:',[(int(j),round(float(allm[j]),2)) for j in o[:5]])
