# Weight analysis: per-head gate rows -- coherence (mean-row norm vs row norm), min-norm direction for uniform gate shift, and linear readout of the measured repetition direction on gates
HN={L: float(np.linalg.norm(np.array(ld('hidden_%d'%L)[0,1500:1900],dtype=np.float32),axis=1).mean()) for L in (11,15,19,23)}
GATE={}
rows=[]
for L in (11,15,19,23):
    Q=load_original(f'model.language_model.layers.{L}.self_attn.q_proj.weight').numpy()
    g=load_original(f'model.language_model.layers.{L}.input_layernorm.weight').numpy()
    rms=HN[L]/32.0
    for h in range(8):
        Wg=Q[h*512+256:(h+1)*512]*g[None,:]          # (256,1024) acting on x/rms
        m=Wg.mean(0); rown=np.linalg.norm(Wg,axis=1).mean()
        sv=np.linalg.svd(Wg,compute_uv=False)
        dmin=-np.linalg.pinv(Wg)@np.ones(256)        # min-norm delta (in x/rms units) for uniform -1 shift
        GATE[(L,h)]=dict(Wg=Wg,m=m,dmin=dmin)
        rd=[float((Wg@(DIRS[L][a]/rms)).mean()) for a in (0,1)]
        rdfrac=[float(((Wg@(DIRS[L][a]/rms))<0).mean()) for a in (0,1)]
        rows.append(dict(L=L,h=h,ind=round(float(piv.loc[(L,h),'ind_mean']),2),mean_row_norm=np.linalg.norm(m),row_norm=rown,sv1=sv[0],sv2=sv[1],
                         unit_shift_resid_norm=np.linalg.norm(dmin)*rms, meanrow_shift_resid_norm=rms/np.linalg.norm(m), rep_shift_t0=rd[0],rep_shift_t1=rd[1],frac_neg_t1=rdfrac[1]))
GT=pd.DataFrame(rows); print('resid norms',HN)
print(GT.round(3).to_string())
