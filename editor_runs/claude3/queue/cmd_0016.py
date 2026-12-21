# Print two short loop texts (prompt + reasoning through ~10 loop cycles) as JSON strings for the inline TF request
open(os.path.join(WORK,'notes.md'),'a').write("\n- forward tool: 'texts_file' not supported (failed pass 2, free) -> TF texts must be typed inline; plan: 2 short loop texts with attn+hidden+mlp_act.\n")
SEL={}
for cid,K in (('math_train_algebra_620',10),('gsm8k_train_6929',12)):
    c = C[C.id==cid].iloc[0]; r=G1[int(c.i)]; ids=r['_ids']; end=int(c.s)+K*int(c.p)
    txt = r['prompt']+tok.decode(ids[:end]); SEL[cid]=dict(txt=txt, p=int(c.p), s=int(c.s), K=K, npr=int(c.npr), ids=tok.encode(txt).ids)
    print(cid, 'p',c.p,'s',c.s,'npr',c.npr,'ntok',len(SEL[cid]['ids']),'chars',len(txt), 'ref', BYID[cid]['answer'])
    print(json.dumps(txt))
