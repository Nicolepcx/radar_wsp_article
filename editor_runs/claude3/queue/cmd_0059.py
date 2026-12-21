# Component test: injector only (L16 N998 x0, brake untouched) -> generation edited on D1 (forward pass #9)
open(os.path.join(WORK,'notes.md'),'a').write("""- dose table (strength: acc, cut, pre-loop Wait-line share): 0: 13.3%, 87.5%, 14.8% | 0.25: 38.3%, 60.9%, 2.6% | 0.5: 45.3%, 53.1%, 0.9% | 1: 46.1%, 51.6%, 0.31%. W0.25 vs orig +25.0 +- 4.2; W1 vs W0.25 +7.8 +- 3.9.
## Component test: INJ = N998 x0 only -> generation edited on D1 (forward pass #9). REMEMBER: final edit to restore = W1 (N998 x0, N573 x2).
""")
set_cols([(16,998,0.0)])
print(edited())
