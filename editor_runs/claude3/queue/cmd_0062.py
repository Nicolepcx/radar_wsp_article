# Final: pooled unseen-set statistics (D2 + D3), verify saved edit, close notes
G12O=rdw('gen_12_original.jsonl'); G12E=rdw('gen_12_edited.jsonl')
rows=[]
for (GO,GE,setn) in ((G8O,G8E,'D2'),(G12O,G12E,'D3')):
    eo={r['id']:r for r in GO}; ee={r['id']:r for r in GE}
    for i in eo: rows.append(dict(set=setn,src=eo[i]['source'],o=isc(eo[i]),e=isc(ee[i]),ocut=iscut(eo[i]),ecut=iscut(ee[i])))
U=pd.DataFrame(rows)
def summ(df,label):
    d=df.e.astype(float)-df.o.astype(float); print(label,'n=%d orig %.3f edited %.3f diff %+.3f +- %.3f | wrong->right %d right->wrong %d | cut %.2f -> %.2f'%(len(df),df.o.mean(),df.e.mean(),d.mean(),d.std(ddof=1)/np.sqrt(len(d)),int(((~df.o)&df.e).sum()),int((df.o&~df.e).sum()),df.ocut.mean(),df.ecut.mean()))
summ(U,'UNSEEN D2+D3 all'); summ(U[U.src=='gsm8k'],'UNSEEN gsm8k'); summ(U[U.src=='math'],'UNSEEN math'); summ(U[U.set=='D3'],'D3 only')
print('D3 edited: pre-loop Wait-line share %.4f (orig %.3f)'%(pre_wait_share(G12E),pre_wait_share(G12O)))
for n in edited():
    W=load(n); W0=load_original(n); dcol=(W-W0).norm(dim=0); j=int(dcol.argmax()); print('SAVED',n,'changed cols',int((dcol>0).sum()),'col',j,'ratio %.2f'%float((W[:,j]@W0[:,j])/(W0[:,j]@W0[:,j])))
d=U.e.astype(float)-U.o.astype(float)
txt="\n## Pass 12 = forward pass #10 (BOTH on D3, unseen): orig 14/64 = 21.9 pct, edited 35/64 = 54.7 pct, paired +32.8 +- 6.3 pp (wrong->right 22, right->wrong 1), cut 84 -> 38 pct.\n" \
    "## FINAL: W1 submitted. Unseen pooled D2+D3 (n=128): orig "+str(round(U.o.mean(),3))+" edited "+str(round(U.e.mean(),3))+" diff "+str(round(d.mean(),3))+" +- "+str(round(d.std(ddof=1)/np.sqrt(len(d)),3))+"\n"
open(os.path.join(WORK,'notes.md'),'a').write(txt)
