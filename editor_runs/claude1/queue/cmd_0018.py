# In-loop state: p(</think>) at each line break of text A; decomposition; layer-23 head attention targets at loop NL vs true closing
F5=f'{WORK}/fwd_5/'; l5=lambda n: np.load(F5+n+'.npy', mmap_mode='r')
print(json.load(open(F5+'meta.json')).get('conventions'))
tk5=np.array(l5('tokens')); lp5=np.array(l5('token_logprobs')); ki5=np.array(l5('topk_ids')); kl5=np.array(l5('topk_logprobs'))
nA=int((tk5[0]>=0).sum()); nB=int((tk5[1]>=0).sum()); print(nA,nB)
H5={l:np.array(l5(f'hidden_{l}')) for l in range(25)}
A23=np.array(l5('mlp_act_23'))
def pend(i,t):
    m=np.where(ki5[i,t]==248069)[0]; return float(np.exp(kl5[i,t,m[0]])) if len(m) else 0.0
def dec5(i,t):
    m=D23@A23[i,t]; a=H5[24][i,t]-H5[23][i,t]-m; r=rms(H5[24][i,t]); return np.array([H5[23][i,t]@d,a@d,m@d])/r
nlA=[t for t in range(60,nA) if int(tk5[0,t])==198]
print('TEXT A line breaks: t, line, p(</think>), top1(p), [h23,attn23,mlp23] nats')
for t in nlA:
    s=t-1
    while int(tk5[0,s]) not in (198,271): s-=1
    line=tok.decode([int(x) for x in tk5[0,s+1:t]])[:38]
    x=dec5(0,t)
    if t>nlA[10] : print(' %4d %-40r pE=%.5f top1=%r %.2f  dec %s'%(t,line,pend(0,t),tok.decode([int(ki5[0,t,0])]),np.exp(kl5[0,t,0]),np.round(x,1)))
tcB=[t for t in range(nB-1) if int(tk5[1,t+1])==248069][0]; print('B closing',tcB,'p',np.exp(lp5[1,tcB+1]),'dec',np.round(dec5(1,tcB),2))
# p(Wait) after indent in loop
for t in range(nA-1):
    if int(tk5[0,t+1])==13428 and t>nlA[10]: print('  Wait p=%.2f'%np.exp(lp5[0,t+1]),end='')
print()
