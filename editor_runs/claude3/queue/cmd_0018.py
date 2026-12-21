# Print remainders of the two loop texts (strict onset + K cycles), continuing exactly after the parts printed in run 16
SEL2={}
for cid,K in (('math_train_algebra_620',10),('gsm8k_train_6929',9)):
    row = R[R.id==cid].iloc[0]; r=G1[int(row.i)]; ids=r['_ids']; end=int(row.s)+K*int(row.p)
    txt = r['prompt']+tok.decode(ids[:end]); prev=SEL[cid]['txt']
    assert txt.startswith(prev)
    full=tok.encode(txt).ids
    SEL2[cid]=dict(txt=txt, p=int(row.p), s=int(row.s), K=K, npr=int(row.npr), ids=full)
    print(cid,'p',row.p,'s',row.s,'npr',row.npr,'ntok',len(full),'exact',full[int(row.npr):]==ids[:end],'chars',len(txt),'remainder chars',len(txt)-len(prev))
    print(json.dumps(txt[len(prev):]))
