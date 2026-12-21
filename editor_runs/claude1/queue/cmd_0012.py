# Print a compact real looping transcript (prompt + answer up to loop onset + a few cycles), JSON-escaped, for a teacher-forced request
G1d={r['id']:r for r in G1}; ROW={x[0]:x for x in rows}
def tf_text(i, extra):
    r=G1d[i]; off=ROW[i][2]; return r['prompt']+r['text'][:off+extra]
TF={}
TF['L1']=tf_text('math_train_algebra_865',700)
s=json.dumps(TF['L1']); print(len(TF['L1']),len(s), len(tok.encode(TF['L1']).ids)); print(s)
