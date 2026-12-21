# Which layer-23 / layer-19 heads copy the loop pattern? Attention mass by key-token class, from NL queries (loop vs closing) and indent queries
AT={l:np.array(l5(f'attn_{l}')) for l in (19,23)}; print(AT[23].shape)
tA=tk5[0,:nA]; 
cls=np.zeros(nA,dtype=int)  # 0 other,1 BOS/prompt(<54),2 NL,3 indent-after-NL,4 Wait,5 token after Wait-line NL... 
pr_end=[t for t in range(nA) if int(tA[t])==248068][0]
for t in range(nA):
    if t<=pr_end: cls[t]=1
    elif int(tA[t])==198 or int(tA[t])==271: cls[t]=2
    elif int(tA[t])==262 and int(tA[t-1]) in (198,271): cls[t]=3
    elif int(tA[t]) in (13428,13784): cls[t]=4
names=['other','prompt','NL','indent','Wait']
loopNL=[t for t in nlA if t>=757]; loopIN=[t+1 for t in nlA if 747<=t<837]; ready=[303]; okNL=[707,717]
def mass(l,i,Q,cl,n):
    out=[]
    for hd in range(8):
        a=AT[l][i,hd][Q][:,:n]; out.append([a[:,cl==c].sum(1).mean() for c in range(5)])
    return np.array(out)
for l in (23,19):
    print('LAYER',l,'rows=heads; cols=',names)
    for nm,Q in [('loop NL (Wait,I\'ll write x4+)',loopNL),('Ready/closing NL',ready),('Yes./Okay NL',okNL),('loop indent->Wait',loopIN)]:
        m=mass(l,0,Q,cls,nA); print(' ',nm); print('   '+'  '.join('h%d:'%h+'/'.join('%.2f'%x for x in m[h]) for h in range(8)))
# for layer 23, loop NL: top keys of each head at the last loop NL (t=837) and at t=303
for t in (837,303,717):
    print('query t=%d'%t)
    for hd in range(8):
        a=AT[23][0,hd,t,:nA]; o=np.argsort(-a)[:4]; print('   h%d'%hd,[(int(k),tok.decode([int(tA[k])]),tok.decode([int(tA[k+1])]) if k+1<nA else '',round(float(a[k]),2)) for k in o])
