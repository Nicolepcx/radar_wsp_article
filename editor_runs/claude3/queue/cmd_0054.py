# Dose-response point: half strength W0.5 = L16 N998 x0.5, L22 N573 x1.5 (saved for a generation on D1)
open(os.path.join(WORK,'notes.md'),'a').write("""
- commit-line scan of W1 outputs (D1+D2): 84% of finished answers have commit lines (median 2 failed attempts before close); only 15/100 cut answers have any commit line => 'close after commit' could rescue only a few %; not pursued.
- 'Let's' follow-ups similar in cut vs finished => 'let' neuron (L18 N1261) not a doubt unit; not pursued.
## Dose-response: W0.5 = N998 x0.5, N573 x1.5 -> generation edited on D1 (forward pass #7)
""")
set_cols([(16,998,0.5),(22,573,1.5)])
for n in edited():
    W=load(n); W0=load_original(n); dcol=(W-W0).norm(dim=0); j=int(dcol.argmax()); print(n,'changed cols',int((dcol>0).sum()),'col',j,'ratio %.2f'%float((W[:,j]@W0[:,j])/(W0[:,j]@W0[:,j])))
