# Scale check (linear readout of recorded final states) + print compact real loop tails / closing tails for the next teacher-forced pass
h=H[24]; rms=lambda v: np.sqrt((v**2).mean())
Ee=E[T_END].numpy()*gF.numpy(); Ei=E[262].numpy()*gF.numpy()
for nm,i,T in [('closing',1,[tc]),('loopNL',0,nl0[-5:])]:
    for t in T:
        v=h[i,t]; print(nm,t,'rms %.2f'%rms(v),'readout </think>-indent %.2f'%((v@(Ee-Ei))/rms(v)), 'top1',repr(tok.decode([int(ki[i,t,0])])),'%.2f'%kl[i,t,0])
print('rms by layer at loop NL:',[round(float(np.mean([rms(H[l][0,t]) for t in nl0])),2) for l in range(16,25)])
# compact tails
short=sorted([r for r in cut if r['source']=='gsm8k'], key=lambda r: len(r['prompt']))
k=0
for r in short:
    p_,off=ROW[r['id']][1],ROW[r['id']][2]
    tail=r['text'][-260:]
    if 'Wait' in tail and p_ is not None and p_<=6:
        print('LOOP',r['id'],'period',p_,'promptlen',len(r['prompt'])); print(json.dumps(r['prompt'][14:r['prompt'].find('\nPlease reason')])); print(json.dumps(r['text'][-420:])); k+=1
    if k==4: break
for r in sorted(ok,key=lambda r: len(r['prompt']))[:5]:
    t=r['text']; i=t.find('</think>'); print('OK',r['id'],r['tokens']); print(json.dumps(r['prompt'][14:r['prompt'].find('\nPlease reason')])); print(json.dumps(t[max(0,i-330):i]))
