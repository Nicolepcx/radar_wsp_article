# Hypothesis: (1) outlier Wait-writing neurons fire before 'Wait'; (2) a few late neurons carry the </think> logit at the true closing
A={b:ld(f'mlp_act_{b}') for b in range(12,24)}
H={l:ld(f'hidden_{l}') for l in range(16,25)}
n0=int((tk[0]>=0).sum()); n1=int((tk[1]>=0).sum())
bw=[t for t in range(n0-1) if int(tk[0,t+1]) in (13428,13784)]            # before-Wait positions (loop text)
ind0=[t for t in range(60,n0-1) if int(tk[0,t])==262 and int(tk[0,t-1]) in (198,271) and t not in bw]  # other line-start indents
print('before-Wait',bw,'other indents',len(ind0), 'indent tok', repr(tok.decode([262])))
cand=[(16,998),(17,1915),(18,881),(20,405),(22,573),(23,346),(23,1385)]
for b,j in cand:
    a=A[b][0,:n0,j]; print('L%d n%d  w_wait %.2f | act before-Wait %s | other indents mean %.2f sd %.2f | all tokens mean %.2f sd %.2f max %.2f | text1 before-Wait(t=306) %.2f'%(b,j,WS[b][1][j],np.round(a[bw],2),a[ind0].mean(),a[ind0].std(),a.mean(),a.std(),np.abs(a).max(),A[b][1,306,j]))
# top contributors (act*weight) to Wait logit at before-Wait positions minus other indents
print('--- direct contribution to Wait direction: mean(before-Wait) - mean(other indents), top per block')
tot=0
for b in range(12,24):
    c=(A[b][0,bw].mean(0)-A[b][0,ind0].mean(0))*WS[b][1].numpy(); o=np.argsort(-c)[:4]
    print(b,'sum %.2f'%c.sum(),[(int(j),round(float(c[j]),2)) for j in o])
# </think>: closing position in text1
tc=[t for t in range(n1-1) if int(tk[1,t+1])==248069][0]; print('closing pos',tc,repr(tok.decode([int(x) for x in tk[1,tc-6:tc+2]])),'p',np.exp(lp[1,tc+1]))
nl1=[t for t in range(80,n1-1) if int(tk[1,t]) in (198,) and t!=tc]; nl0=[t for t in range(60,n0) if int(tk[0,t])==198]
print('--- direct contribution to </think> direction: closing - mean(other line breaks in both texts), top +/- per block')
for b in range(12,24):
    base=np.concatenate([A[b][1,nl1],A[b][0,nl0]]).mean(0)
    c=(A[b][1,tc]-base)*WS[b][0].numpy(); o=np.argsort(-c)
    print(b,'sum %.2f'%c.sum(),[(int(j),round(float(c[j]),2)) for j in o[:4]],[(int(j),round(float(c[j]),2)) for j in o[-3:]])
# residual projection on </think> and Wait directions across layers (normalised by resid norm)
ue=u_end.numpy(); uw=u_wait.numpy()
for l in range(16,25):
    h=H[l]; f=lambda i,T: float(np.mean([h[i,t]@ue/np.linalg.norm(h[i,t])*32 for t in T]))
    print(l,'</think> proj: closing %.2f | text1 other NL %.2f | loop NL %.2f'%(f(1,[tc]),f(1,nl1),f(0,nl0)))
