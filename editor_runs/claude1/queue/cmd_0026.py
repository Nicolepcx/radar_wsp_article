# Profile of block-23 neuron 3063: by position inside the loop, by repetition count, and outside loops; size of closing direction
J=3063; a=ACT[23][0,:nA,J]
print('activation at each line break of text A from t=246 on (t:act):'); print(' '.join('%d:%.2f'%(t,a[t]) for t in nlA if t>=246))
# inside loop, non-NL tokens
inl=[t for t in range(444,838) if t not in nlA]; print('inside loop, non-line-break tokens: mean %.3f sd %.3f max %.3f (n=%d); top5 tokens:'%(a[inl].mean(),a[inl].std(),a[inl].max(),len(inl)),[(t,tok.decode([int(tA[t])]),round(float(a[t]),2)) for t in np.array(inl)[np.argsort(-a[inl])[:5]]])
allo=np.concatenate([ACT[23][1,5:nB,J],A[23][0,5:n0,J],A[23][1,5:n1,J],a[5:388]]); print('all non-loop tokens n=%d: mean %.3f sd %.3f max %.3f; n>0.3: %d'%(len(allo),allo.mean(),allo.std(),allo.max(),(allo>0.3).sum()))
# top non-loop tokens for it in pass-4 looping transcript (real text)
aa=A[23][0,:n0,J]; o=np.argsort(-aa)[:6]; print('top in real transcript (pass 4 text 0):',[(int(t),repr(tok.decode([int(x) for x in tk[0,max(0,t-5):t+1]])),round(float(aa[t]),2)) for t in o])
col=DW[23][:,J]; print('|dg| %.3f  |col| %.3f  col.dg %.4f  cos %.3f'%(np.linalg.norm(dg),np.linalg.norm(col),col@dg,col@dg/np.linalg.norm(dg)/np.linalg.norm(col)))
# what does the neuron currently write to? top tokens of its column via gain-weighted output rows
sc_=(En*g_)@col; o=np.argsort(-sc_)[:10]; o2=np.argsort(sc_)[:10]
print('column promotes:',[tok.decode([int(i)]) for i in o]); print('column suppresses:',[tok.decode([int(i)]) for i in o2])
# what reads: gate/up weights top input alignment with late 'Wait'? skip. pre-norm scale estimate
print('rms pre-norm estimates (fit s) at loop NL ~0.21-0.25; rms h23 0.285')
