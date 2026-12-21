# rest of pass-5 table: end of text 1, and thinking-phase loop (text 2)
LP={}
def row(i,t):
    if (i,t) not in LP: LP[(i,t)]=logp(i,t)[0]
    l=LP[(i,t)]
    top=' '.join(f"{tok.decode([int(k)])!r}:{v:.2f}" for k,v in zip(ki[i,t,:3],kl[i,t,:3]))
    return f"{t:3d} {tok.decode([int(tk[i,t])])!r:9} n3063={a23[i,t,3063]:5.2f} n471={a23[i,t,471]:5.2f} | </think>={l[TH]:6.1f} Wait={l[WAIT]:6.1f} Final={l[FINAL]:6.1f} Thus={l[43022]:6.1f} Therefore={l[52971]:6.1f} | next={tok.decode([int(tk[i,t+1])])!r} | {top}"
n=int((tk[1]>=0).sum())
for t in range(276,n-1): print(row(1,t))
n=int((tk[2]>=0).sum()); print('=== text 2',n)
for t in range(n-1):
    if tk[2,t] in (NL,NN): print(row(2,t))
print(row(2,n-2))
