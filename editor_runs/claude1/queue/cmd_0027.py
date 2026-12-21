# Direct effect of neuron 23/3063's column on key tokens (per unit activation, in nats assuming pre-norm rms 0.25); current ranks of Okay-family at loop line starts
ids={x:tok.encode(x,add_special_tokens=False).ids for x in [' Okay','Okay',' OK','OK',' Wait','Wait','   ',' So',' Let',' Yes','\n',' Ready',' Final',' I',' Actually',' Hmm',' But',' However']}
print({k:v for k,v in ids.items() if len(v)!=1})
W_=(En*g_)@col
print('per unit activation, nats (col.(g*E_x)/0.25):',{k:round(float(W_[v[0]]/0.25),2) for k,v in ids.items() if len(v)==1},' </think>: %.2f'%(W_[248069]/0.25))
print('sd of column readout over vocab (nats/unit): %.2f ; Okay-family z-score: %.1f'%(W_.std()/0.25,(W_[ids[' Okay'][0]]-W_.mean())/W_.std()))
# other neurons in block 23 that write strongly to ' Okay' (is 3063 unique?)
wk=DW[23].T@((En[ids[' Okay'][0]]-En.mean(0))*g_); o=np.argsort(wk)[:6]; o2=np.argsort(-wk)[:6]
print("block23 neurons most suppressing ' Okay':",[(int(j),round(float(wk[j]),3)) for j in o],' most promoting:',[(int(j),round(float(wk[j]),3)) for j in o2])
# at loop indent positions (query = indent, next token is line start): where is ' Okay' in the top-20 and its prob?
OK=ids[' Okay'][0]
for t in [305-1,388+1,416+1,444+1,556+1,696+1,707+1,717+1,727+1,737+1,777+1,827+1]:
    m=np.where(ki5[0,t]==OK)[0]; pk=np.exp(kl5[0,t,m[0]]) if len(m) else 0
    print('  t=%d next=%r act3063=%.2f  p(Okay)=%.4f  top3: %s'%(t,tok.decode([int(tA[t+1])]),a[t],pk,' | '.join('%r %.2f'%(tok.decode([int(x)]),np.exp(y)) for x,y in zip(ki5[0,t,:4],kl5[0,t,:4]))))
