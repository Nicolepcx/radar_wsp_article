# 'About-to-doubt' neurons: blocks 12-22, Wait positions vs other line starts; (i) direct push toward Wait, (ii) activation contrast, consistency across the two texts
posA=[np.array([t for a,t in pos if a==k]) for k in (0,1)]; ctlA=[np.array([t for a,t in ctl2 if a==k]) for k in (0,1)]
print('Wait pos per text', [len(x) for x in posA], 'control per text', [len(x) for x in ctlA])
rmean=np.mean([rho(a,t)[0] for a,t in pos])
cand=[]
for L in range(12,23):
    Wd=load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy(); M=ld('mlp_act_%d'%L); pw=(vWu@Wd)/rmean
    dm=[]; z=[]
    for k in (0,1):
        A=np.array(M[k][posA[k]],dtype=np.float32); B=np.array(M[k][ctlA[k]],dtype=np.float32)
        d=A.mean(0)-B.mean(0); se=np.sqrt(A.var(0)/len(A)+B.var(0)/len(B))+1e-4; dm.append(d); z.append(d/se)
    dmean=(dm[0]*len(posA[0])+dm[1]*len(posA[1]))/(len(posA[0])+len(posA[1]))
    push=dmean*pw
    zc=np.sign(z[0])*np.minimum(np.abs(z[0]),np.abs(z[1]))*(np.sign(z[0])==np.sign(z[1]))
    o=np.argsort(-push)[:6]
    print(f'block {L}: MLP Wait-specific push total {push.sum():+.2f}; top5 sum {np.sort(push)[::-1][:5].sum():+.2f}, top20 {np.sort(push)[::-1][:20].sum():+.2f}; neurons', [(int(j), round(float(push[j]),2), round(float(dm[0][j]),2), round(float(dm[1][j]),2)) for j in o])
    for j in np.argsort(-np.abs(zc))[:3]: cand.append((L,int(j),float(zc[j]),float(dm[0][j]),float(dm[1][j]),float(push[j])))
print('most consistent activation contrasts (L, j, min z, d_text0, d_text1, push):')
for c in sorted(cand,key=lambda c:-abs(c[2]))[:14]: print('  ',c[0],c[1],np.round(c[2:],2).tolist())
