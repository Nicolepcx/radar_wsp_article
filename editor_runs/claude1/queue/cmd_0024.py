# Recover pre-norm h24 direction (hidden_24/g), fit scale, validate per-head reconstruction of block-23 attention write; then per-head write along dg by key class
mask=np.abs(g_)>0.5; print('dims used',mask.sum())
def true_attn(i,q):
    v=np.zeros(1024); v[mask]=H5[24][i,q][mask]/g_[mask]
    base=H5[23][i,q]+D23@A23[i,q]
    # choose s so that rms(s*v)==? unknown: fit s minimizing |s v - base - recon| is circular; instead use norm constraint: v has rms 1 on all dims => pre = s*v, s = rms(pre). fit s by LS of base onto v (attn small)
    s=(base[mask]@v[mask])/(v[mask]@v[mask]); best=None
    return s, v, base
for q in (303,717,837,696):
    s,v,base=true_attn(0,q)
    for layout in ('inter','block'):
        r=recon(0,q,nA,layout)
        # refine s including recon
        s2=((base+r)[mask]@v[mask])/(v[mask]@v[mask]); ta=(s2*v-base)[mask]
        print(q,layout,'s=%.3f  corr(true attn, recon)=%.3f  norm true %.3f recon %.3f'%(s2,np.corrcoef(ta,r[mask])[0,1],np.linalg.norm(ta),np.linalg.norm(r[mask])))
