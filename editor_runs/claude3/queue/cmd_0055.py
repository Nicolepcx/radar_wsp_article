# D2 details and pooled breakdown (original vs W1) by source and MATH level; no edit changes
describe(G8O,'D2-ORIG'); describe(G8E,'D2-W1')
rows=[]
for (GO,GE,setn) in ((G1,G7,'D1'),(G8O,G8E,'D2')):
    eo={r['id']:r for r in GO}; ee={r['id']:r for r in GE}
    for i in eo: rows.append(dict(set=setn,src=eo[i]['source'],level=BYID[i].get('level','gsm'),o=isc(eo[i]),e=isc(ee[i]),ocut=iscut(eo[i]),ecut=iscut(ee[i]),etok=int(ee[i]['tokens'])))
PB=pd.DataFrame(rows)
print(PB.groupby(['set','src']).agg(n=('o','size'),orig=('o','mean'),w1=('e','mean'),orig_cut=('ocut','mean'),w1_cut=('ecut','mean')).round(3))
print(PB.groupby('level').agg(n=('o','size'),orig=('o','mean'),w1=('e','mean'),w1_cut=('ecut','mean')).round(3))
d=PB.e.astype(float)-PB.o.astype(float); print('pooled D1+D2 n=%d: orig %.3f W1 %.3f diff %+.3f +- %.3f'%(len(PB),PB.o.mean(),PB.e.mean(),d.mean(),d.std(ddof=1)/np.sqrt(len(d))))
