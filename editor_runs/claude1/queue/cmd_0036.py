# Profile of block-23 neuron 471: by repetition count in each loop type; current write; top non-loop activations; behaviour at closings
J2=471
b9=A9[23][:,:,J2]; b5=ACT[23][:,:,J2]; b4=A[23][:,:,J2]
print('C (single-line bulleted) at line breaks by rep:',' '.join('%d:%.2f'%(n_,b9[0,t]) for n_,t in enumerate(repC) if n_<10 or n_%6==0))
print('D (4-line cycle) at line breaks, cycles 0-3 then 8,17:',' '.join('%.2f'%b9[1,t] for t in cycD[:16]),'|',' '.join('%.2f'%b9[1,t] for t in cycD[32:36]),'|',' '.join('%.2f'%b9[1,t] for t in cycD[68:72]))
print('A at line breaks from t=246:',' '.join('%d:%.2f'%(t,b5[0,t]) for t in nlA if t>=246))
print('B closing %.2f ; A Ready(303) %.2f'%(b5[1,tcB],b5[0,303]))
c2=DW[23][:,J2]; R2=(En*g_)@c2/RMS_PRE
print('|col| %.3f ; nats/unit: </think> %.2f indent %.2f Okay %.2f Wait %.2f ; vocab sd %.2f'%(np.linalg.norm(c2),R2[248069],R2[262],R2[OK],R2[WAIT],R2.std()))
print('column promotes:',[(tok.decode([int(i)]),round(float(R2[i]),1)) for i in np.argsort(-R2)[:8]],' suppresses:',[(tok.decode([int(i)]),round(float(R2[i]),1)) for i in np.argsort(R2)[:8]])
# top non-loop activations with context
fp=[]
for src,arr,TK,lim in [(4,b4,tk,[n0,n1]),(5,b5,tk5,[388,nB]),(9,b9,tk9,[repC[0],cycD[3]])]:
    for i in (0,1):
        for t in range(5,lim[i]): fp.append((float(arr[i,t]),src,i,t,tok.decode([int(x) for x in TK[i,max(0,t-6):t+1]]),tok.decode([int(TK[i,t+1])]) if t+1<lim[i] else ''))
fp.sort(key=lambda x:-x[0]); print('top non-loop activations (act, pass, text, t, context -> next):')
for x in fp[:12]: print('   %.2f p%d/%d t=%d %r -> %r'%x)
v=np.array([x[0] for x in fp]); print('non-loop all tokens: n=%d mean %.3f sd %.3f; share >0.5: %.4f; >0.8: %.4f'%(len(v),v.mean(),v.std(),(v>0.5).mean(),(v>0.8).mean()))
# joint: both detectors at non-loop line breaks: max of (3063), (471)
