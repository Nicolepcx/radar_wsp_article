# Hypothesis: adding a 'Final' direction to detector columns 471/3063 makes Final competitive at loop line starts only
g=load_original('model.language_model.norm.weight').numpy().astype(np.float64)
Wd=load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy().astype(np.float64)
E64=E.astype(np.float64)
nhat=h24.astype(np.float64)/g       # x/rms(x)
print('rms nhat', np.sqrt((nhat[0,:50]**2).mean(-1))[:5])
mlp_out=a23.astype(np.float64)@Wd.T
part=h23.astype(np.float64)+mlp_out   # x minus attn23 output
r=(part*nhat).sum(-1)/(nhat*nhat).sum(-1)
resid=part-r[...,None]*nhat
valid=tk>=0
print('r stats',np.percentile(r[valid],[5,25,50,75,95]).round(3),'rel resid (attn part)',np.percentile(np.linalg.norm(resid,axis=-1)[valid]/np.linalg.norm(part,axis=-1)[valid],[25,50,75]).round(2))
# current columns and directions
Ebar=E64.mean(0)
u_close=g*(E64[TH]-E64[262]); u_close/=np.linalg.norm(u_close)
f_fin=g*(E64[FINAL]-Ebar); f_fin/=np.linalg.norm(f_fin)
for j in (3063,471): print(j,'col norm',np.linalg.norm(Wd[:,j]).round(3),'proj on u_close',(Wd[:,j]@u_close).round(3),'proj on f',(Wd[:,j]@f_fin).round(3))
print('|g*(E_F-Ebar)|',np.linalg.norm(g*(E64[FINAL]-Ebar)).round(3),'|g*dE_close|',np.linalg.norm(g*(E64[TH]-E64[262])).round(3),'cos(u,f)',(u_close@f_fin).round(3))
def predict(i,t,delta):   # delta: residual-space vector added pre-norm
    x=r[i,t]*nhat[i,t]+delta; h=g*x/np.sqrt((x**2).mean()); lg=h@E64.T; return lg-(np.log(np.exp(lg-lg.max()).sum())+lg.max())
def show(i,t,cF,c3=None):
    c3=cF/2 if c3 is None else c3
    d=(a23[i,t,471]*cF+a23[i,t,3063]*c3)*f_fin
    l0=predict(i,t,0*f_fin); l1=predict(i,t,d); k=np.argsort(-l1)[:2]
    return f"Final {l0[FINAL]:6.1f}->{l1[FINAL]:6.1f} close {l0[TH]:6.1f}->{l1[TH]:6.1f} Wait {l0[WAIT]:5.1f}->{l1[WAIT]:5.1f} top {[tok.decode([int(q)]) for q in k]}"
for (i,t) in [(0,245),(0,260),(0,275),(0,290),(1,255),(1,264),(1,273),(2,237),(2,259),(2,281)]:
    for cF in (1.0,1.5,2.0):
        print(i,t,f"a471={a23[i,t,471]:.2f} a3063={a23[i,t,3063]:.2f} cF={cF}",show(i,t,cF))
