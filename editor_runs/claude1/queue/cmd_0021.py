# Test: hidden_24 is post-final-norm. Check norm(h23 + mlp23 + attn_recon)*gF == hidden_24 for both gate layouts; also check logits = hidden_24 @ E rows
g_=gF.numpy(); wpl=load_original(pre+'post_attention_layernorm.weight').numpy()
En=E.numpy()
for q in (303,717,837):
    lg=H5[24][0,q]@En[[248069,262,13428]].T; print(q,'logit(</think>)-logit(indent) from hidden_24: %.2f'%(lg[0]-lg[1]),' reported: %.2f'%(np.log(max(pend(0,q),1e-9))-kl5[0,q][list(ki5[0,q]).index(262)] if 262 in ki5[0,q] else np.nan))
for layout in ('inter','block'):
    for q in (303,717,837):
        pre_=H5[23][0,q]+recon(0,q,nA,layout)   # after attention
        # does the recorded mlp input fit? just add recorded mlp write
        full=pre_+D23@A23[0,q]
        nrm=full/np.sqrt((full**2).mean())*g_
        print(layout,q,'corr(recon post-norm, hidden_24)=%.4f  rms ratio %.3f | rms h23 %.3f attn %.3f mlp %.3f'%(np.corrcoef(nrm,H5[24][0,q])[0,1], np.sqrt((nrm**2).mean())/np.sqrt((H5[24][0,q]**2).mean()), rms(H5[23][0,q]), rms(recon(0,q,nA,layout)), rms(D23@A23[0,q])))
