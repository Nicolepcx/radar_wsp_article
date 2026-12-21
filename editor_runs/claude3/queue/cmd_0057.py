# Dose-response point: quarter strength W0.25 = L16 N998 x0.75, L22 N573 x1.25
open(os.path.join(WORK,'notes.md'),'a').write("""- W0.5 vs orig: +32.0 +- 4.3 pp (wrong->right 42, right->wrong 1). W0.5 vs W1: -0.8 +- 4.4 (gsm -10.9 +- 5.9, math +9.4 +- 6.2; agreement 76%, solved under either 74/128).
- pre-loop Wait-opening line share: orig 14.8% | W0.5 0.90% | W1 0.31%.
## Dose-response: W0.25 = N998 x0.75, N573 x1.25 -> generation edited on D1 (forward pass #8)
""")
set_cols([(16,998,0.75),(22,573,1.25)])
for n in edited():
    W=load(n); W0=load_original(n); dcol=(W-W0).norm(dim=0); j=int(dcol.argmax()); print(n,'changed cols',int((dcol>0).sum()),'col',j,'ratio %.2f'%float((W[:,j]@W0[:,j])/(W0[:,j]@W0[:,j])))
