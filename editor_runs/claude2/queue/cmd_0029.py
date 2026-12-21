# Where does the AND neuron fire off-newline, and where is Final most probable in the control text?
rows=[]
for i in range(3):
    n=int(v7[i].sum())
    for t in range(n):
        if tk7[i,t] not in (NL,NN) and c23[i,t,sstar]>2.0:
            l=lp7(i,t); ctx=tok.decode([int(x) for x in tk7[i,max(0,t-5):t+1]]); nxt=tok.decode([int(tk7[i,t+1])]) if t+1<n else ''
            rows.append((round(float(c23[i,t,sstar]),1),i,t,repr(ctx[-40:]),repr(nxt),round(float(l[FINAL]),1),round(float(c23[i,t,471]),2)))
for r_ in sorted(rows,reverse=True): print(r_)
n=int(v7[2].sum()); fl=[(round(float(lp7(2,t)[FINAL]),1),t,repr(tok.decode([int(x) for x in tk7[2,max(0,t-4):t+1]])),repr(tok.decode([int(tk7[2,t+1])])) if t+1<n else '',round(float(c23[2,t,sstar]),1)) for t in range(n)]
print(sorted(fl,reverse=True)[:6])
