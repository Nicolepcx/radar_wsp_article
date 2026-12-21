# Do repetition neurons write along the measured repetition direction? (weights x measured direction; no edits changed)
REP = NEU[(NEU.eff.abs()>1.2)].copy()
print('n rep neurons', len(REP), 'pos', int((REP.eff>0).sum()), 'neg', int((REP.eff<0).sum()), REP.groupby('L').size().to_dict())
rows=[]
for L,grp in REP.groupby('L'):
    W=load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy()
    dshared=(DIRS[L+1][0]/np.linalg.norm(DIRS[L+1][0])+DIRS[L+1][1]/np.linalg.norm(DIRS[L+1][1])); dshared/=np.linalg.norm(dshared)
    # predicted write of these neurons in loop = sum_j delta_j * w_j
    wr=sum(float(r.dmin)*W[:,int(r.j)] for _,r in grp.iterrows())
    allcos=(W/np.linalg.norm(W,axis=0,keepdims=True)).T@dshared
    cosj=[float(np.sign(r.eff)*allcos[int(r.j)]) for _,r in grp.iterrows()]
    rows.append(dict(L=L,n=len(grp),write_norm=np.linalg.norm(wr),cos_write_dir=float(wr@dshared/np.linalg.norm(wr)),mean_signed_cos=np.mean(cosj),bg_abs_cos=float(np.abs(allcos).mean()),dir_norm=float(np.mean([np.linalg.norm(d) for d in DIRS[L+1]]))))
print(pd.DataFrame(rows).round(3).to_string())
