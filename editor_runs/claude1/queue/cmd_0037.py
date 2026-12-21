# Direct-effect estimate for adding k2 nats/unit of the closing direction to neuron 471's column: p(</think>) at non-loop mid-line, non-loop NL, loop NL
H4_24=H[24]
def est(hv,act,k2):
    z=(hv@En.T).astype(np.float64); z=z+act*k2*(R/6.1)   # R: readout of unit closing column (per 6.1-nat swing), from v2 design
    z-=z.max(); p=np.exp(z)/np.exp(z).sum(); return p[248069]
# R currently is readout of the v2 column of 3063 (includes flipped Okay part). Build pure closing-direction readout instead:
Rc=(En*g_)@(uhat*(6.0*RMS_PRE/np.linalg.norm(dg)))/RMS_PRE
def est(hv,act,k2):
    z=(hv@En.T).astype(np.float64)+act*(k2/6.0)*Rc; z-=z.max(); p=np.exp(z); return p[248069]/p.sum()
sets={'nonloop mid-line (orig, p4 t0 + p5 A<388 + B)':[(H4_24,b4,tk,0,t) for t in range(55,n0) if int(tk[0,t]) not in (198,271)]+[(H5[24],b5,tk5,0,t) for t in range(55,388) if int(tk5[0,t]) not in (198,271)]+[(H5[24],b5,tk5,1,t) for t in range(77,tcB) if int(tk5[1,t]) not in (198,271)],
      'nonloop line breaks':[(H4_24,b4,tk,0,t) for t in nl0]+[(H5[24],b5,tk5,0,t) for t in nlA if t<=360 and t!=303]+[(H5[24],b5,tk5,1,t) for t in nlB if t<tcB],
      'A loop NL (orig)':[(H5[24],b5,tk5,0,t) for t in [444,500,556,612,668,696,747,777,807,837]]}
for k2 in (0,6,10,14):
    print('k2=%d'%k2)
    for nm,S in sets.items():
        p=np.array([est(Hh[i,t],arr[i,t],k2) for Hh,arr,TK,i,t in S])
        print('   %-48s n=%d  median %.2e  p95 %.2e  max %.3f  n>1%%: %d  sum(expected closings) %.3f'%(nm,len(p),np.median(p),np.percentile(p,95),p.max(),(p>0.01).sum(),p.sum()))
    # C loop under v2 baseline
    p=np.array([est(h9[0,t],b9[0,t],k2) for t in repC[2:]]); print('   C loop NL (v2 baseline) reps 2..39: median %.3f min %.4f ; rep2 %.4f rep5 %.3f rep10 %.3f rep20 %.3f rep39 %.3f'%(np.median(p),p.min(),p[0],p[3],p[8],p[18],p[-1]))
