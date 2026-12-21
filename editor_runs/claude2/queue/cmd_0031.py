# Recover 32 functionals from pass 8; tabulate at loop newlines, false-positive token, other newlines, other tokens
D8=os.path.join(WORK,'fwd_8'); d23=np.load(os.path.join(D8,'mlp_act_23.npy')).astype(np.float64); tk8=np.load(os.path.join(D8,'tokens.npy')); assert (tk8==tk7).all()
keys=[k for k in dict.fromkeys(k for (k,s) in probes2)]
F2={}
for key in keys:
    ap=d23[:,:,probes2[(key,1)]]; am=d23[:,:,probes2[(key,-1)]]; F2[key]=np.where(ap>=am,inv(ap),-inv(am))
for j in (471,66,3063):
    rec=silu(F2[(j,'gate')])*F2[(j,'up')]; print(j,'validation err',np.abs(rec-d23[:,:,j])[v7].max().round(3))
isnl8=((tk8==NL)|(tk8==NN))&v7
loop8={0:[215,237,259,281],1:[203,218,233,248,263]}; late8=[(0,237),(0,259),(0,281),(1,233),(1,248),(1,263)]
ml8=np.zeros_like(v7); 
for i,ts in loop8.items(): ml8[i,ts]=True
ml8[0,[129,149,171,193]]=True; ml8[1,[173,188]]=True   # early loop reps excluded from "other NL"
ml8[0,291]=True; ml8[1,[272,287]]=True                  # NLs after Final line (special)
oth8=isnl8&~ml8; off8=v7&~isnl8
print('n otherNL',int(oth8.sum()),'n off',int(off8.sum()))
for key in keys:
    x=F2[key]; lt=[round(float(x[i,t]),2) for i,t in late8]
    print(f"{str(key):16} late {lt} | FP {x[2,196]:6.2f} | otherNL min/50/max {np.percentile(x[oth8],[0,50,100]).round(2)} | off p1/50/99 {np.percentile(x[off8],[1,50,99]).round(2)}")
