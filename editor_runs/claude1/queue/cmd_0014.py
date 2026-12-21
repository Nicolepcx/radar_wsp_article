# Hypothesis: outlier 'Wait'-writing neurons fire right before 'Wait'; </think> is far from winning at line breaks in the looping text
F=f'{WORK}/fwd_4/'; print(os.listdir(F)[:40])
ld=lambda n: np.load(F+n+'.npy')
tk=ld('tokens'); lp=ld('token_logprobs'); ki=ld('topk_ids'); kl=ld('topk_logprobs')
WAITS={13428,13784,3783,7343}  # ' Wait','Wait', maybe ' wait','wait'
print([ (w,tok.decode([w])) for w in WAITS])
def show(i,t):  # prediction after reading token t
    return ' | '.join('%r %.2f'%(tok.decode([int(a)]),np.exp(b)) for a,b in zip(ki[i,t,:6],kl[i,t,:6]))
for i in range(2):
    n=int((tk[i]>=0).sum()); print('TEXT',i,n)
    for t in range(n-1):
        if int(tk[i,t+1]) in (13428,13784):
            print('  before Wait t=%d ctx=%r p(next)=%.3f :: %s'%(t,tok.decode([int(x) for x in tk[i,max(0,t-6):t+1]]),np.exp(lp[i,t+1]),show(i,t)))
    # line breaks: p(</think>) if in top20
    nl=[t for t in range(n) if int(tk[i,t]) in (198,271) and t>30]
    pe=[]
    for t in nl:
        m=np.where(ki[i,t]==248069)[0]; pe.append(np.exp(kl[i,t,m[0]]) if len(m) else 0.0)
    print('  line breaks:',len(nl),' </think> in top20 at',sum(p>0 for p in pe),' max p',max(pe),' p20 floor median',np.median(np.exp(kl[i,nl,19])))
    for t in nl:
        if pe[nl.index(t)]>0: print('   t=%d ctx=%r p(</think>)=%.4f :: %s'%(t,tok.decode([int(x) for x in tk[i,max(0,t-8):t+1]]),pe[nl.index(t)],show(i,t)))
