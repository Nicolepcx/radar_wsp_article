import torch, statistics
tr=torch.load('acts2_math_train.pt'); va=torch.load('acts2_math_val.pt')
def split(a,L=15):
    X=a['X'][L].float(); k=torch.tensor([m[1] for m in a['meta']]); pos=torch.tensor([m[2] for m in a['meta']]); return X,k,pos,a['H16'].float()
X,k,pos,H=split(tr); Xv,kv,posv,Hv=split(va)
mu=X.mean(0); print('|mu| %.2f mean |x| %.2f ; (x.mu)/|mu|^2: mean %.2f sd %.3f'%(mu.norm(),X.norm(dim=-1).mean(),(X@mu/mu.norm()**2).mean(),(X@mu/mu.norm()**2).std()))
deep=k>=4; norm=(k<=1)
e=X[deep].mean(0)-X[norm].mean(0); e=e/e.norm()
def auc(s1,s0):
    s=torch.cat([s1,s0]); r=s.argsort().argsort().float()+1
    return ((r[:len(s1)].sum()-len(s1)*(len(s1)+1)/2)/(len(s1)*len(s0))).item()
print('train n deep',deep.sum().item(),'normal',norm.sum().item())
s=X@e; sv=Xv@e
print('val AUC deep(>=4) vs normal(C + first Wait): %.3f ; deep vs first-Wait only: %.3f ; deep vs C: %.3f'%(auc(sv[kv>=4],sv[kv<=1]),auc(sv[kv>=4],sv[kv==1]),auc(sv[kv>=4],sv[kv==0])))
for nm,ss,kk,pp in (('train',s,k,pos),('val',sv,kv,posv)):
    print(nm,'gate feature by Wait index (mean, 10th, 90th pct) and mean token position:')
    for lab,m in (('C',kk==0),('#1',kk==1),('#2',kk==2),('#3',kk==3),('#4-5',(kk>=4)&(kk<=5)),('#6-9',(kk>=6)&(kk<=9)),('#10+',kk>=10)):
        v=ss[m]; 
        if len(v): print('   %-5s n=%4d  %.2f  [%.2f, %.2f]  pos %.0f'%(lab,len(v),v.mean(),v.quantile(0.1),v.quantile(0.9),pp[m].float().mean()))
# correlation with position alone
import math
allv=torch.cat([sv]); print('val corr(feature, token position) %.2f'%torch.corrcoef(torch.stack([sv,posv.float()]))[0,1])
torch.save({'e':e,'mu':mu},'gate_dir.pt')
