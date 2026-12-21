# Detector 3063 over long single-line loop (text C) and 4-line loop (text D), with p(</think>) under edit v2
F9=f'{WORK}/fwd_9/'; tk9=np.load(F9+'tokens.npy'); h9=np.load(F9+'hidden_24.npy'); ki9=np.load(F9+'topk_ids.npy'); kl9=np.load(F9+'topk_logprobs.npy')
A9={b:np.load(F9+f'mlp_act_{b}.npy') for b in range(18,24)}
nC=int((tk9[0]>=0).sum()); nD=int((tk9[1]>=0).sum()); print(nC,nD)
def pE9(i,t): return float(np.exp(lsm(h9[i,t])[248069]))
def gap_orig(i,t):  # undo edit linearly on pre-norm estimate: report edited gap and act
    z=h9[i,t]@En.T; return z[248069]-z.max()
nlC=[t for t in range(60,nC) if int(tk9[0,t])==198]; nlD=[t for t in range(60,nD) if int(tk9[1,t])==198]
aC=A9[23][0,:,3063]; aD=A9[23][1,:,3063]
print('TEXT C (single-line loop). per line break from first Wait line: act3063@NL / act@next-indent / p(</think>) edited / top1')
k0=[i for i,t in enumerate(nlC) if 'Wait' in tok.decode([int(x) for x in tk9[0,nlC[i-1]+1:t]])][0]
for n_,t in enumerate(nlC[k0:]):
    if n_<8 or n_%4==0 or n_>=38: print('  rep %2d t=%4d  NL %.2f  ind %.2f  pE %.4f  top1 %r %.2f'%(n_,t,aC[t],aC[t+1] if t+1<nC else np.nan,pE9(0,t),tok.decode([int(ki9[0,t,0])]),np.exp(kl9[0,t,0])))
print('TEXT D (4-line cycle): per line break: line / act@NL / act@next tok / pE edited / top1')
c0=[i for i,t in enumerate(nlD) if 'Okay' in tok.decode([int(x) for x in tk9[1,nlD[i-1]+1:t]])][0]
for n_,t in enumerate(nlD[c0:]):
    cyc=n_//4
    if cyc in (0,1,2,3,8,17): print('  cyc %2d line %d %-28r NL %.2f next %.2f pE %.4f top1 %r %.2f'%(cyc,n_%4,tok.decode([int(x) for x in tk9[1,nlD[c0+n_-1]+1:t]])[:26],aD[t],aD[t+1] if t+1<nD else np.nan,pE9(1,t),tok.decode([int(ki9[1,t,0])]),np.exp(kl9[1,t,0])))
