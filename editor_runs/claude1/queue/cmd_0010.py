# Groundwork: token ids; which token precedes "Wait" in loops; earliest loop onsets; weight-only ranking of late MLP neurons on (</think> - Wait)
import torch
for s in ['</think>','<think>','Wait',' Wait','\n','\n\n','    *   Wait','*Wait','<|im_end|>']:
    print(repr(s), tok.encode(s, add_special_tokens=False).ids)
r=cut[0]; e=tok.encode(r['text'][-400:], add_special_tokens=False); print([tok.decode([i]) for i in e.ids][-60:])
# token before </think> in successes
for r in ok[:5]:
    t=r['text']; i=t.find('</think>'); e=tok.encode(t[max(0,i-40):i+8], add_special_tokens=False); print([tok.decode([x]) for x in e.ids][-6:])
# what token precedes 'Wait' in cut texts
c=collections.Counter()
for r in cut[:40]:
    ids=tok.encode(r['text'][:60000], add_special_tokens=False).ids
    W=set(tok.encode('Wait',add_special_tokens=False).ids+tok.encode(' Wait',add_special_tokens=False).ids)
    for a,b in zip(ids[:-1],ids[1:]):
        if b in W: c[(tok.decode([a]),tok.decode([b]))]+=1
print(c.most_common(12))
# earliest loop onsets
srt=sorted(rows,key=lambda x:(x[2] if x[2] is not None else 1e9)); print([(x[0],x[1],x[2]) for x in srt[:12]])
