# Build TF set 1: loop texts (<=4096 tok, >=4 cycles) + healthy finished answers (<=4096 tok); save to WORK/tf1_texts.json
TF1=[]
for _,c in C[C.ntok<=4096].sort_values('ntok').iterrows():
    TF1.append(dict(kind='loop', gi=int(c.i), id=c.id, p=int(c.p), s=int(c.s), K=int(c.K), npr=int(c.npr), ntok=int(c.ntok), txt=c.txt))
for gi,r in enumerate(G1):
    if r['cut'] in (False,'False'):
        txt = r['prompt']+r['text']; full=tok.encode(txt).ids; npr=len(tok.encode(r['prompt']).ids)
        print('healthy', r['id'], len(full), 'has im_end at end:', r['text'][-12:].replace('\n','\\n'))
        if len(full)<=4096: TF1.append(dict(kind='healthy', gi=gi, id=r['id'], npr=npr, ntok=len(full), txt=txt))
print(len(TF1), collections.Counter(t['kind'] for t in TF1), sum(t['ntok'] for t in TF1), max(t['ntok'] for t in TF1))
json.dump([t['txt'] for t in TF1], open(os.path.join(WORK,'tf1_texts.json'),'w'))
print(os.path.getsize(os.path.join(WORK,'tf1_texts.json')), WORK)
