# Find all 'wait-family' writer neurons by weights (lens z-score of wait tokens), then check their recorded activation at sentence ends / Wait positions
open(os.path.join(WORK,'notes.md'),'a').write("""
## Doubt-marker analysis (original gen_1 + TF pass 3)
- finished answers end thinking with a commit line ('Ready to generate response.', 'Final check complete.', 'Done.') then </think>.
- 'Wait' is the top line opener; share of lines by quarter of pre-loop text: math cut 9/17/23/37%, gsm cut 5/9/13/20%; finished math 2->7%. 82% (gsm) / 92% (math) of loop units contain 'Wait'.
- NOTE hidden_24 from the tool is POST final norm (norm ~131).
- L16 N998: down_proj column suppresses exactly the wait-token family; activation strongly negative (to -6) at ends of statements/questions => pushes 'Wait'. Direct Wait-specific push ~+1.7 logits at Wait line starts (largest single neuron). Others: L20 N1111 (Oh/Ah/Well), L18 N1261 (Let).
""")
WFAM=[13784,13428,11158,3655]+[tok.encode(s).ids[0] for s in [' WAIT','WAIT',' waits',' waiting'] if len(tok.encode(s).ids)==1]
print('wait family ids', WFAM, [tok.decode([i]) for i in WFAM])
rs=np.random.RandomState(0); samp=rs.choice(150000, 20000, replace=False)
Es=(En[samp]*gf); Ew=(En[WFAM[:4]]*gf)
rows=[]
for L in range(24):
    Wd=load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy()
    S=Es@Wd; mu=S.mean(0); sd=S.std(0); zw=((Ew@Wd).mean(0)-mu)/sd
    M=ld('mlp_act_%d'%L)
    for j in np.argsort(-np.abs(zw))[:4]:
        aw=np.mean([float(M[a,t,j]) for a,t in pos]); ac=np.mean([float(M[a,t,j]) for a,t in ctl2]); x=np.array(M[1,67:1900,j],dtype=np.float32)
        rows.append(dict(L=L,j=int(j),z=float(zw[j]),proj=float((Ew@Wd).mean(0)[j]-mu[j]),act_wait=aw,act_ctrl=ac,p1=float(np.percentile(x,1)),p99=float(np.percentile(x,99)),mean=float(x.mean())))
Z=pd.DataFrame(rows); Z['push_wait']=Z.proj*Z.act_wait/rmean; Z['push_ctrl']=Z.proj*Z.act_ctrl/rmean; Z['range_push']=np.where(Z.proj<0, Z.proj*Z.p1, Z.proj*Z.p99)/rmean
print(Z.reindex(Z.z.abs().sort_values(ascending=False).index).head(24).round(2).to_string())
