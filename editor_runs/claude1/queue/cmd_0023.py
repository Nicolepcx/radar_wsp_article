# Neuron-level: which late-MLP neurons write against closing specifically at loop/'Wait' line breaks (vs early line breaks and vs closings)?
nlB=[t for t in range(80,nB) if int(tk5[1,t])==198]
G={'loop':[(0,t) for t in [727,737,747,757,767,777,787,797,807,817,827,837,416,444,472,500,528,556,584,612,640,668,696]],
   'early':[(0,t) for t in nlA if t<300]+[(1,t) for t in nlB if t<600],
   'close':[(0,303),(1,tcB)], 'okay':[(0,707),(0,717),(0,360)]}
print({k:len(v) for k,v in G.items()})
res={}
for b in (20,21,22,23):
    w=DW[b].T@dg
    C={k:np.array([ACT[b][i,t] for i,t in v]).mean(0)*w for k,v in G.items()}
    S={k:np.array([ACT[b][i,t] for i,t in v]).std(0)*np.abs(w) for k,v in G.items()}
    res[b]=(w,C)
    print('BLOCK',b,'total write along dg:',{k:round(float(C[k].sum()),2) for k in C})
    o=np.argsort(C['loop']-C['close'])[:8]
    print('  most anti-closing in loop relative to closings: n: loop / early / okay / close (sd loop)')
    for j in o: print('    n%-5d %.3f / %.3f / %.3f / %.3f  (%.3f)  w=%.3f'%(j,C['loop'][j],C['early'][j],C['okay'][j],C['close'][j],S['loop'][j],w[j]))
    o=np.argsort(C['loop'])[:6]; print('  most negative in loop absolute:',[(int(j),round(float(C['loop'][j]),3),round(float(C['early'][j]),3),round(float(C['close'][j]),3)) for j in o])
    dif=np.sort(C['loop']-C['close']); print('  sum of (loop-close) over most negative 5/20/100 neurons: %.2f %.2f %.2f ; over all %.2f'%(dif[:5].sum(),dif[:20].sum(),dif[:100].sum(),dif.sum()))
