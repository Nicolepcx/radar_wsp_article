# Orientation 2: README/stats of practice set; fix diagnostic and held-out samples
print(open(f'{PRACTICE}/README.txt').read()[:3000])
s=open(f'{PRACTICE}/stats.json').read(); print(s[:2500])
import random
rng=random.Random(12345)
g=[p['id'] for p in P['gsm8k_train']]; m=[p['id'] for p in P['math_train']]
rng.shuffle(g); rng.shuffle(m)
DIAG=g[:64]+m[:64]
DEV=g[64:96]+m[64:96]          # for dose-response checks
HELD=g[1000:1032]+m[1000:1032] # final confirmation, never used for choosing
BYID={p['id']:p for f in P for p in P[f]}
json.dump({'DIAG':DIAG,'DEV':DEV,'HELD':HELD},open(f'{WORK}/splits.json','w'))
open(f'{WORK}/notes.md','w').write("# notes (claude1)\n\n- run 3: splits fixed in WORK/splits.json: DIAG (64 gsm8k + 64 math), DEV (32+32), HELD (32+32, untouched until final).\n")
import collections
print(collections.Counter(BYID[i].get('level','gsm') for i in DIAG))
print(open(f'{MODEL}/chat_template.jinja').read()[-900:])
