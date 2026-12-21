# TF analysis 3: repetition direction per layer (h at cycle c minus h at cycle 0, matched tokens) and repetition neurons (same contrast on mlp_act)
open(os.path.join(WORK,'notes.md'),'a').write("""
## Pass 3 = forward pass #1 (TF original, 2 loop texts: math_train_algebra_620 [p=32,s=1612,K=10], gsm8k_train_6929 [p=22,s=1751,K=9]); dir WORK/fwd_3
- loop-token mean prob by cycle: algebra .926,.960,.948,...,.972 ; gsm .924,.934,.967,.979,.986,.991,.993,.995,.996. weakest in-cycle position p: gsm .37->.866->.995->.999.
- induction-target attention in loop (text0/text1): L15H7 .67/.73, L23H5 .53/.61, L11H1 .65/.33, L19H5 .44/.36, L23H7 .33/.32, L23H0 .25/.37, L23H4 .26/.32; ~0 pre-loop.
""")
def cyc_mean(X, a, I, c):   # mean over positions of cycle c -> returns (p, d) array
    s0,p=I['s0'],I['p']; return np.array(X[a, s0+c*p:s0+(c+1)*p], dtype=np.float32)
print('layer: cos(dir_text0, dir_text1) | |dir|/|h| | corr of projection with cycle index')
DIRS={}
for L in range(1,25):
    Hh=ld('hidden_%d'%L); ds=[]
    for a,I in enumerate(INFO):
        K=I['K']-1 if a==0 else I['K']
        base=cyc_mean(Hh,a,I,0); late=np.mean([cyc_mean(Hh,a,I,c) for c in range(3,K)],0)
        ds.append((late-base).mean(0)); 
    cos=float(np.dot(ds[0],ds[1])/np.linalg.norm(ds[0])/np.linalg.norm(ds[1]))
    DIRS[L]=ds
    hn=float(np.linalg.norm(np.array(Hh[0,1700:1900],dtype=np.float32),axis=1).mean())
    if L%2==0 or L>=20: print(L, 'cos %.3f'%cos, '|d0| %.2f |d1| %.2f |h| %.1f'%(np.linalg.norm(ds[0]),np.linalg.norm(ds[1]),hn))
# neurons
NEU=[]
for L in range(24):
    M=ld('mlp_act_%d'%L); zs=[]; dm=[]
    for a,I in enumerate(INFO):
        K=I['K']-1 if a==0 else I['K']
        base=cyc_mean(M,a,I,0); late=np.mean([cyc_mean(M,a,I,c) for c in range(3,K)],0)
        d=(late-base); zs.append(d.mean(0)/(d.std(0)/np.sqrt(d.shape[0])+1e-6)); dm.append(d.mean(0))
    sd=np.array(M[0,200:1600],dtype=np.float32).std(0)+1e-6
    for j in range(3584): NEU.append((L,j,dm[0][j],dm[1][j],zs[0][j],zs[1][j],sd[j]))
NEU=pd.DataFrame(NEU,columns=['L','j','d0','d1','z0','z1','sd'])
NEU['zmin']=np.sign(NEU.z0)*np.minimum(NEU.z0.abs(),NEU.z1.abs())*(np.sign(NEU.z0)==np.sign(NEU.z1))
NEU['dmin']=np.sign(NEU.d0)*np.minimum(NEU.d0.abs(),NEU.d1.abs())*(np.sign(NEU.d0)==np.sign(NEU.d1))
NEU['eff']=NEU.dmin/NEU.sd
print('typical act sd', NEU.sd.median())
print(NEU.reindex(NEU.eff.abs().sort_values(ascending=False).index).head(25).round(3).to_string())
print('count |eff|>1 by layer', NEU[NEU.eff.abs()>1].groupby('L').size().to_dict())
