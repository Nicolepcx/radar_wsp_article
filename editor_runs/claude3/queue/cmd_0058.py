# Read gen_10 (quarter strength on D1): Wait rate, paired stats; dose-response table
G10=rdw('gen_10.jsonl'); RES_Q={r['id']:r for r in G10}
paired(ORIG1,RES_Q,'orig->W0.25'); paired(RES_Q,RES_W1,'W0.25->W1')
tab=[]
for name,G in (('s=0 (orig)',G1),('s=0.25',G10),('s=0.5',G9),('s=1 (W1)',G7)):
    acc=np.mean([isc(r) for r in G]); cut=np.mean([iscut(r) for r in G]); fin=[r for r in G if not iscut(r)]
    tab.append((name, round(acc,3), round(np.sqrt(acc*(1-acc)/len(G)),3), round(cut,3), round(float(pre_wait_share(G)),4), sum(len(re.findall(r'[Ww]ait',r['text'].split('</think>')[0])) for r in fin)/max(1,len(fin)), round(np.mean([isc(r) for r in fin]),3), int(np.mean([int(r['tokens']) for r in G]))))
print('strength | acc | se | cut share | pre-loop Wait-line share | wait strings per finished answer | acc among finished | mean tokens')
for t in tab: print(t)
open(os.path.join(WORK,'notes.md'),'a').write("""
## Pass 10 = forward pass #8 (generation edited W0.25 on D1)
- acc 49/128 = 38.3% (gsm 24/64, math 25/64), cut 60.9%.
- DOSE-RESPONSE on D1 (strength: acc, cut share): 0: 13.3%, 87% | 0.25: 38.3%, 61% | 0.5: 45.3%, 53% | 1.0: 46.1%, 52%.
""")
