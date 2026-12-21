# Census of heavy neurons (large |activation|) in blocks 10-23 on the two recorded texts, with tokens promoted in their active direction
Evoc=(En[:151000]*gf)
cen=[]
for L in range(10,24):
    M=ld('mlp_act_%d'%L); X=np.concatenate([np.array(M[a,INFO[a]['npr']:INFO[a]['s0']+INFO[a]['p']],dtype=np.float32) for a in (0,1)],0)
    p1=np.percentile(X,0.5,axis=0); p99=np.percentile(X,99.5,axis=0); Wd=load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy()
    for j in np.where((p1<-3.0)|(p99>3.0))[0]:
        sign=-1 if -p1[j]>p99[j] else 1; s=Evoc@(Wd[:,j]*sign); top=np.argsort(-s)[:6]; z=float((s[top[0]]-s.mean())/s.std())
        cen.append((L,int(j),round(float(p1[j]),1),round(float(p99[j]),1),round(z,1),[tok.decode([int(i)]) for i in top]))
print('n heavy neurons', len(cen))
for c in sorted(cen,key=lambda c:-c[4])[:40]: print(c)
