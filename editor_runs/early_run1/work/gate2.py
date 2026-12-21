import torch, sys
sys.path.insert(0,'/workspace/edit/tools'); import editlib as E
from mk import direction
tr=torch.load('acts2_math_train.pt'); va=torch.load('acts2_math_val.pt')
def split(a,L=15):
    return a['X'][L].float(), torch.tensor([m[1] for m in a['meta']]), torch.tensor([m[2] for m in a['meta']])
X,k,pos=split(tr); Xv,kv,posv=split(va)
mu=X.mean(0); e=X[k>=4].mean(0)-X[k==1].mean(0); e=e/e.norm()
def auc(s1,s0):
    s=torch.cat([s1,s0]); r=s.argsort().argsort().float()+1
    return ((r[:len(s1)].sum()-len(s1)*(len(s1)+1)/2)/(len(s1)*len(s0))).item()
s=X@e; sv=Xv@e
print('val AUC deep(>=4) vs first Wait: %.3f ; deep vs C %.3f ; corr with token position (val) %.2f'%(auc(sv[kv>=4],sv[kv==1]),auc(sv[kv>=4],sv[kv==0]),torch.corrcoef(torch.stack([sv,posv.float()]))[0,1]))
def table(ss,kk,pp,f=lambda v:v):
    for lab,m in (('C',kk==0),('#1',kk==1),('#2',kk==2),('#3',kk==3),('#4-5',(kk>=4)&(kk<=5)),('#6+',kk>=6)):
        v=f(ss[m]); print('   %-5s n=%4d  mean %.2f  [10%% %.2f, 50%% %.2f, 90%% %.2f]  pos %.0f'%(lab,len(v),v.mean(),v.quantile(0.1),v.quantile(0.5),v.quantile(0.9),pp[m].float().mean()))
print('feature s (train)'); table(s,k,pos); print('feature s (val)'); table(sv,kv,posv)
# threshold: 80th percentile of first-Wait positions (train); gain so that median deep position gives z=4
c=s[k==1].quantile(0.8).item(); zdeep=4.0; gain=zdeep/(s[k>=4].median().item()-c)
read=lambda XX: XX@mu/mu.norm()**2
gate=lambda XX: torch.nn.functional.silu(gain*(XX@e-c*read(XX)))*read(XX)
g=gate(X); gv=gate(Xv); norm=g[k>=4].mean().item()
print('threshold c=%.2f gain=%.3f ; neuron activation / (mean at deep, train):'%(c,gain)); table(g/norm,k,pos); print(' val:'); table(gv/norm,kv,posv)
torch.save({'e':e,'mu':mu,'c':c,'gain':gain,'norm':norm,'absact15':tr['absact15']},'gate_dir.pt')
