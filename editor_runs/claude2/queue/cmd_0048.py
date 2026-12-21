# Rebuild candidate v2 from the notes recipe after session restart; reload splits
import os,json,numpy as np,torch
P23='model.language_model.layers.23.mlp.'
Wg0=load_original(P23+'gate_proj.weight').clone(); Wu0=load_original(P23+'up_proj.weight').clone(); Wd0=load_original(P23+'down_proj.weight').clone()
E=load_original('model.language_model.embed_tokens.weight').double(); g=load_original('model.language_model.norm.weight').double()
FINAL=18770; assert tok.decode([FINAL])=='Final'
f=(1+g)*(E[FINAL]-E.mean(0)); f=(f/f.norm()).float()
SLOT=1965
def build2(c):
    Wg=Wg0.clone(); Wu=Wu0.clone(); Wd=Wd0.clone()
    Wg[SLOT]=6.0*(Wg0[471]+0.5*Wg0[3063]); Wu[SLOT]=Wg0[66]-1.6*Wu0[66]; Wd[:,SLOT]=c*f
    save_edit(P23+'gate_proj.weight',Wg); save_edit(P23+'up_proj.weight',Wu); save_edit(P23+'down_proj.weight',Wd)
build2(0.085)
print([(n.split('.')[-2], int(((load(n)-load_original(n)).abs().sum(dim=(1 if 'down' not in n else 0))>0).sum())) for n in edited()], float(load(P23+'down_proj.weight')[:,SLOT].norm()), float(load(P23+'gate_proj.weight')[SLOT].norm()), float(load(P23+'up_proj.weight')[SLOT].norm()))
my=json.load(open(os.path.join(WORK,'splits2.json'))); print({k:len(v) for k,v in my.items()}, my['DEV'][:2], my['DEV'][-1])
open(os.path.join(WORK,'notes.md'),'a').write("- run moved to new machine (GPU free); session restarted; candidate v2 rebuilt from recipe (c=0.085). Next: paired gen DEV.\n")
