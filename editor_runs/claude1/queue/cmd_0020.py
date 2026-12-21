# Attribution of the recorded layer-23 attention write along d=(</think>-indent) to heads and key-token classes (linear readout of recorded attn probs and states)
pre='model.language_model.layers.23.'
Wq=load_original(pre+'self_attn.q_proj.weight').numpy(); Wv=load_original(pre+'self_attn.v_proj.weight').numpy(); Wo=load_original(pre+'self_attn.o_proj.weight').numpy(); wln=load_original(pre+'input_layernorm.weight').numpy()
def xn(i,T): 
    h=H5[23][i,T]; return h/np.sqrt((h**2).mean(-1,keepdims=True)+1e-6)*wln
def head_parts(i,q,n,layout):
    X=xn(i,np.arange(n)); V=X@Wv.T                       # [n,512]
    xq=xn(i,[q])[0]; qq=(Wq@xq)
    outs=[]
    for k in range(8):
        v=V[:,(k//4)*256:(k//4+1)*256]
        if layout=='inter': g=qq.reshape(8,512)[k,256:]
        else: g=qq[2048+256*k:2048+256*(k+1)]
        g=1/(1+np.exp(-g)); a=AT[23][i,k,q,:n]
        outs.append((a[:,None]*v)*g[None,:])              # [n,256] per key
    return outs
def recon(i,q,n,layout):
    z=np.concatenate([o.sum(0) for o in head_parts(i,q,n,layout)]); return Wo@z
for layout in ('inter','block'):
    errs=[]
    for q in (303,717,837):
        true=H5[24][0,q]-H5[23][0,q]-D23@A23[0,q]; r=recon(0,q,nA,layout); errs.append((float(np.corrcoef(true,r)[0,1]), float(np.linalg.norm(r)/np.linalg.norm(true))))
    print(layout,'corr / norm ratio vs recorded attn out:',np.round(errs,3))
