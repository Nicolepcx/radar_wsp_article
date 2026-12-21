# Read gen_11 (injector only), restore FINAL edit W1, verify, select D3
G11=rdw('gen_11.jsonl'); RES_INJ={r['id']:r for r in G11}
paired(ORIG1,RES_INJ,'orig->INJ'); paired(RES_INJ,RES_W1,'INJ->W1')
print('INJ: pre-loop Wait-line share %.4f ; cut share %.3f ; acc among finished %.3f'%(pre_wait_share(G11), np.mean([iscut(r) for r in G11]), np.mean([isc(r) for r in G11 if not iscut(r)])))
set_cols([(16,998,0.0),(22,573,2.0)])
for n in edited():
    W=load(n); W0=load_original(n); dcol=(W-W0).norm(dim=0); j=int(dcol.argmax()); print('FINAL',n,'changed cols',int((dcol>0).sum()),'col',j,'ratio %.2f'%float((W[:,j]@W0[:,j])/(W0[:,j]@W0[:,j])),'max abs diff other cols',float((W-W0).abs().sum(0)[[k for k in range(3584) if k!=j]].max()))
rng3=random.Random(424242); used=set(D1IDS)|set(D2)
g3=[p['id'] for p in rng3.sample([p for p in GSM if p['id'] not in used],32)]; m3=[p['id'] for p in rng3.sample([p for p in MATH if p['id'] not in used],32)]
D3=g3+m3; print(len(set(D3)&used), collections.Counter(BYID[i]['level'] for i in m3)); print(json.dumps(D3))
open(os.path.join(WORK,'notes.md'),'a').write("""
## Pass 11 = forward pass #9 (generation edited INJ = N998 x0 only, on D1)
- acc 40/128 = 31.3% (gsm 22/64, math 18/64), cut 68%. => injector removal alone gives about half the gain; doubling the brake adds the rest.
## FINAL EDIT RESTORED = W1 (layers.16.mlp.down_proj[:,998]*=0 ; layers.22.mlp.down_proj[:,573]*=2). Last pass (#10): BOTH on D3 = %s
""" % json.dumps(D3))
