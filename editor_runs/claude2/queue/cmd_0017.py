# Check final-norm parametrization: which of h24/g, h24/(1+g) has unit RMS?
print('g stats',g.mean().round(3),g.std().round(3),g.min().round(3),g.max().round(3))
H=h24.astype(np.float64)[valid]
for nm,den in [('g',g),('1+g',1+g)]:
    q=H/den; print(nm,'rms pctl',np.percentile(np.sqrt((q**2).mean(-1)),[1,25,50,75,99]).round(4))
