# Combined edit: wired v2 neuron + 64 probe slots; build 3 new loop-shape texts
build2(0.085)
Wg=load(P23+'gate_proj.weight').clone(); Wu=load(P23+'up_proj.weight').clone(); Wd=load(P23+'down_proj.weight').clone()
used=set(j for j,_ in srcs2)|{sstar}
spare3=[int(j) for j in order2 if int(j) not in used][:2*(len(srcs2)+2)]
probes3={}; k=0
def addp(key,w):
    global k
    for sgn in (1,-1):
        s=spare3[k]; k+=1; Wg[s]=sgn*w; Wu[s]=sgn*w; Wd[:,s]=0; probes3[(key,sgn)]=s
for (j,nm) in srcs2: addp((j,nm),(Wg0 if nm=='gate' else Wu0)[j])
for tid in (NL,NN): addp(('emb',tid),Et[tid]/Et[tid].norm()*0.5)
save_edit(P23+'gate_proj.weight',Wg); save_edit(P23+'up_proj.weight',Wu); save_edit(P23+'down_proj.weight',Wd)
pickle.dump(probes3,open(os.path.join(WORK,'probes3.pkl'),'wb'))
def mkloop(nm,s,reps,head_chars=120,phase=None):
    r=find(nm,s); t=r['text']; u_,p=unit(r); i=t.find('</think>')
    if i>=0 and loopstart(t,p)>i:
        vis=t[i+8:]; body=cutnl(t[:i],head_chars)+'</think>'+cutnl(vis,head_chars+60)+u_*reps
    else: body=cutnl(t,head_chars)+u_*reps
    return r['prompt']+body
M1=mkloop('g10','gsm8k_train_653',5); M2=mkloop('g11','gsm8k_train_4478',19,head_chars=100); M3=mkloop('g10','algebra_1028',7)
MM=[M1,M2,M3]; print([len(tok.encode(t).ids) for t in MM])
json.dump(MM,open(os.path.join(WORK,'tf_m.json'),'w'))
print(',\n'.join(json.dumps(t,ensure_ascii=False) for t in MM))
