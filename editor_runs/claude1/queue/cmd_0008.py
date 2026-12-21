# Diagnose: failure categories and lengths of the original model on DIAG (from gen_1.jsonl of the failed pass)
import numpy as np
G1=[json.loads(l) for l in open(f'{WORK}/gen_1.jsonl')]
for src in ['gsm8k','math',None]:
    R=[r for r in G1 if src is None or r['source'].startswith(src)]
    print(src, len(R), 'acc', np.mean([r['correct'] for r in R]).round(3), 'cut', np.mean([r['cut'] for r in R]).round(3),
          collections.Counter(r['failure'] for r in R), 'medtok', np.median([r['tokens'] for r in R]))
print(collections.Counter(r['source'] for r in G1))
print(sorted(r['tokens'] for r in G1 if not r['cut']))
# has </think> ?
print('think closed among cut:', sum('</think>' in r['text'] for r in G1 if r['cut']), 'of', sum(r['cut'] for r in G1))
print('think closed among not cut:', sum('</think>' in r['text'] for r in G1 if not r['cut']))
# look at one cut example: head, and tail
r=[r for r in G1 if r['cut']][0]
t=r['text']; print(len(t)); print('HEAD>>',t[:1500]); print('MID>>',t[len(t)//2:len(t)//2+600]); print('TAIL>>',t[-600:])
