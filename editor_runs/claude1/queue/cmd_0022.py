# Layer-by-layer: where does the closing readout (</think> - indent, gain-weighted) diverge between 'Okay/Yes/Ready' line breaks and 'Wait' line breaks?
dg=(En[248069]-En[262])*g_
ACT={b:np.array(l5(f'mlp_act_{b}')) for b in range(24)}
DW={b:load_original(f'model.language_model.layers.{b}.mlp.down_proj.weight').numpy() for b in range(24)}
groups={'Ready303':[303],'Okay717':[717],'Yes707':[707],'Wait1st727':[727],'WaitLate':[797,807,817,827,837],'WhatIf':[584,612,640,668,696],'early272':[272,246]}
cum={k:np.array([[H5[l][0,t]@dg for l in range(24)] for t in T]).mean(0) for k,T in groups.items()}
mlpc={k:np.array([[(DW[b]@ACT[b][0,t])@dg for b in range(24)] for t in T]).mean(0) for k,T in groups.items()}
print('cumulative readout h_l.dg at layers 0,4,8,12,14,16,18,20,22,23  + final(pre-norm est = h23+step23?)')
for k in groups: print(' %-11s'%k, np.round(cum[k][[0,4,8,12,14,16,18,20,22,23]],2), ' true logit gap %.2f'%np.mean([ (H5[24][0,t]@(En[248069]-En[262])) for t in groups[k]]))
print('difference Okay717 - WaitLate: per-block step (total | mlp | attn=rest) for blocks 0..22')
a=cum['Okay717']; b=cum['WaitLate']; st=(a[1:]-a[:-1])-(b[1:]-b[:-1]); ml=(mlpc['Okay717']-mlpc['WaitLate'])[:23]
for l in range(23): print('  blk%2d step %.3f  mlp %.3f  attn %.3f'%(l,st[l],ml[l],st[l]-ml[l]), '*' if abs(st[l])>0.15 else '')
print('  blk23 mlp %.3f'%(mlpc['Okay717']-mlpc['WaitLate'])[23])
print('same for Okay717 - Wait1st727:')
b=cum['Wait1st727']; st2=(a[1:]-a[:-1])-(b[1:]-b[:-1]); ml2=(mlpc['Okay717']-mlpc['Wait1st727'])[:23]
print('  steps',np.round(st2,2)); print('  mlp  ',np.round(ml2,2), 'blk23 mlp %.2f'%(mlpc['Okay717']-mlpc['Wait1st727'])[23])
print('rms h23 at these:',{k:round(float(np.mean([rms(H5[23][0,t]) for t in T])),3) for k,T in groups.items()})
