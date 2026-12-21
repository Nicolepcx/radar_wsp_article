# Weights-only: family-specific writer neurons for other doubt openers, commit words, and </think> (no edits changed)
def fam_ids(words):
    out=[]
    for w in words:
        i=tok.encode(w).ids
        if len(i)==1: out.append(i[0])
    return out
FAMS={'however':fam_ids([' However','However',' however']), 'but':fam_ids([' But','But']), 'actually':fam_ids([' Actually','Actually']),
      'commit':fam_ids([' Ready','Ready',' Done','Done',' Final','Final']), 'think_close':[248069], 'okay':fam_ids([' Okay','Okay',' OK','OK']), 'so':fam_ids([' So','So',' Therefore','Therefore',' Thus','Thus'])}
print({k:len(v) for k,v in FAMS.items()})
res={k:[] for k in FAMS}
for L in range(24):
    Wd=load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy(); S=Es@Wd; mu=S.mean(0); sd=S.std(0); M=ld('mlp_act_%d'%L)
    X=np.array(M[1,67:1900],dtype=np.float32); p1=np.percentile(X,1,axis=0); p99=np.percentile(X,99,axis=0)
    for k,ids in FAMS.items():
        pr=(En[ids]*gf)@Wd; z=(pr.mean(0)-mu)/sd
        for j in np.argsort(-np.abs(z))[:2]: res[k].append((round(float(abs(z[j])),1),L,int(j),round(float(z[j]),1),round(float(pr.mean(0)[j]-mu[j]),2),round(float(p1[j]),2),round(float(p99[j]),2)))
for k in FAMS:
    print(k, '(|z|, L, j, z, proj, act p1, act p99):', sorted(res[k],reverse=True)[:6])
