# Extend probe edit to 16 functionals (32 spare neurons)
srcs=(471,3063,16,66,2374,564,1301,2051)
spare=[int(j) for j in order[:60] if int(j) not in srcs][:32]
print('max importance of spares',mxc[spare].max().round(3),'vs median',np.median(mxc).round(3))
Wg=Wg0.clone(); Wu=Wu0.clone(); Wd=Wd0.clone(); probes={}; k=0
for j in srcs:
    for nm,w in (('gate',Wg0[j]),('up',Wu0[j])):
        for sgn in (1,-1):
            s=spare[k]; k+=1; Wg[s]=sgn*w; Wu[s]=sgn*w; Wd[:,s]=0; probes[(j,nm,sgn)]=s
save_edit(P23+'gate_proj.weight',Wg); save_edit(P23+'up_proj.weight',Wu); save_edit(P23+'down_proj.weight',Wd)
pickle.dump(probes,open(os.path.join(WORK,'probes.pkl'),'wb'))
print(len(probes),edited())
