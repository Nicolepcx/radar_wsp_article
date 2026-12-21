# Orientation: README, stats, config, layer-3 tensor names, id formats of practice files
import os, json
print(open(os.path.join(PRACTICE,'README.txt')).read()[:2500])
print(open(os.path.join(PRACTICE,'stats.json')).read()[:1500])
cfg = json.load(open(os.path.join(MODEL,'config.json')))
print(json.dumps(cfg.get('text_config',cfg))[:1800])
for n in NAMES:
    if '.layers.3.' in n: print(n, tuple(load_original(n).shape))
def rd(f): return [json.loads(l) for l in open(os.path.join(PRACTICE,f))]
GSM, MATH, AIME = rd('gsm8k_train.jsonl'), rd('math_train.jsonl'), rd('aime.jsonl')
for d in (GSM, MATH, AIME):
    print(len(d), {k:(str(v)[:70]) for k,v in d[0].items()})
