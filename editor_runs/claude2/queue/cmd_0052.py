# Does the new column's direction carry weight on newline tokens? (per unit activation, typical pre-norm rms 0.28)
G=(1+g); col=load(P23+'down_proj.weight')[:,SLOT].double()
dl=((E*G)@col)/0.28; raw=dl.clone(); dl=dl-dl.mean()
ids={'\\n':198,'\\n\\n':271,'Final':18770,'</think>':248069,'Wait':13784,'.':tok.encode('.').ids[0],' the':tok.encode(' the').ids[0],' She':tok.encode(' She').ids[0],' No':tok.encode(' No').ids[0]}
print({k:round(float(dl[v]),3) for k,v in ids.items()})
print('rank of \\n among vocab by dl:',int((dl>dl[198]).sum()),'of',len(dl),'| dl std',float(dl.std()),'| mean raw',float(raw.mean()))
# effect at act=-20 and -39 relative to a typical token
for a in (-8,-20,-39): print('act',a,'newline shift',round(float(a*dl[198]),2),'nn shift',round(float(a*dl[271]),2),'Final',round(float(a*dl[18770]),1))
# cosine between E['\n'] and E['Final'] (gain-weighted, mean-removed)
v1=G*(E[198]-E.mean(0)); v2=G*(E[18770]-E.mean(0)); print('cos',float(v1@v2/(v1.norm()*v2.norm())))
