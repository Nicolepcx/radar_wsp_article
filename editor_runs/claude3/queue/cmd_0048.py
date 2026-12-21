# Select confirmation set D2 (32 gsm + 32 math), disjoint from D1; confirm the saved edit is W1
rng2=random.Random(98765); d1=set(D1IDS)
g2=[p['id'] for p in rng2.sample([p for p in GSM if p['id'] not in d1],32)]; m2=[p['id'] for p in rng2.sample([p for p in MATH if p['id'] not in d1],32)]
D2=g2+m2; print(len(set(D2)&d1), collections.Counter(BYID[i]['level'] for i in m2), collections.Counter(BYID[i]['subject'] for i in m2))
print(json.dumps(D2))
for n in edited():
    W=load(n); W0=load_original(n); dcol=(W-W0).norm(dim=0); j=int(dcol.argmax()); print(n, 'changed cols', int((dcol>0).sum()), 'col', j, 'ratio new/old %.2f'%float((W[:,j]@W0[:,j])/(W0[:,j]@W0[:,j])))
open(os.path.join(WORK,'notes.md'),'a').write("\n- W1 on D1: Wait-opening lines 41%% -> 0.2%%; finished 62 (92%% correct); 66 cut, 60 periodic loops (If/Let's/So/Maybe/But); only 3 commit-type loops.\n- D2 (confirmation, random.Random(98765), 32 gsm + 32 math, disjoint from D1): %s\n"%json.dumps(D2))
