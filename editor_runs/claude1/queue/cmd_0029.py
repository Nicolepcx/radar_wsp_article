# Causal check of flip (s=2): edited vs original, paired per token. Prediction: delta logit(' Okay') ~ +2*0.97*act/(0.25/rms) at loop line starts; nothing elsewhere
F6=f'{WORK}/fwd_6/'; h6=np.load(F6+'hidden_24.npy'); lp6=np.load(F6+'token_logprobs.npy'); ki6=np.load(F6+'topk_ids.npy'); kl6=np.load(F6+'topk_logprobs.npy'); a6=np.load(F6+'mlp_act_23.npy')
print('activation of 3063 unchanged by edit: max |diff| %.4f'%np.abs(a6[0,:nA,3063]-ACT[23][0,:nA,3063]).max())
def lsm(hv): 
    z=hv@En.T; z=z-z.max(); return z-np.log(np.exp(z).sum())
WAIT=13428
print(' t   next        act   p(Okay) orig->edit   p(Wait) orig->edit   dlogodds(Okay)  top1 edited')
xs=[];ys=[]
for t in [304,332,389,417,445,473,501,557,613,697,708,718,728,738,748,758,778,798,828]:
    lo=lsm(H5[24][0,t]); le=lsm(h6[0,t]); dz=(le[OK]-le[262])-(lo[OK]-lo[262]); xs.append(a[t]); ys.append(dz)
    print(' %d %-10r %5.2f   %.4f -> %.4f      %.3f -> %.3f      %+.2f      %r %.2f'%(t,tok.decode([int(tA[t+1])]),a[t],np.exp(lo[OK]),np.exp(le[OK]),np.exp(lo[WAIT]),np.exp(le[WAIT]),dz,tok.decode([int(ki6[0,t,0])]),np.exp(kl6[0,t,0])))
print('slope of dlog-odds(Okay vs indent-token ref) on activation: %.2f nats per unit (predicted ~ +1.9 if rms 0.25)'%np.polyfit(xs,ys,1)[0], ' corr %.3f'%np.corrcoef(xs,ys)[0,1])
# specificity: change in log p(actual token) at all positions, split by activation level of the neuron at the predicting position
dl=(lp6[0,1:nA]-lp5[0,1:nA]); act_prev=a[:nA-1]
for lo_,hi_ in [(-9,0.2),(0.2,0.5),(0.5,1.0),(1.0,9)]:
    m=(act_prev>=lo_)&(act_prev<hi_); print('  text A, act in [%.1f,%.1f): n=%d  mean dlogp %.4f  mean|dlogp| %.4f  max|.| %.3f'%(lo_,hi_,m.sum(),dl[m].mean(),np.abs(dl[m]).mean(),np.abs(dl[m]).max()))
dlB=(lp6[1,1:nB]-lp5[1,1:nB]); print('  text B (finished, no loop): mean|dlogp| %.4f max %.3f ; closing p(</think>) %.3f -> %.3f'%(np.abs(dlB).mean(),np.abs(dlB).max(),np.exp(lp5[1,tcB+1]),np.exp(lp6[1,tcB+1])))
# p(</think>) at loop line breaks
print('p(</think>) at line breaks orig -> edited:',[(t,'%.5f->%.5f'%(np.exp(lsm(H5[24][0,t])[248069]),np.exp(lsm(h6[0,t])[248069]))) for t in (303,707,717,727,737,757,837,444,696)])
