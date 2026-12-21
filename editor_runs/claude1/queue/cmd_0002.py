# Orientation: tensor names/shapes, WORK contents, practice files
import os, json, torch
print(len(NAMES))
from safetensors import safe_open
for n in NAMES:
    if '.layers.0.' in n or '.layers.3.' in n or 'layers' not in n:
        print(n, tuple(load_original(n).shape))
print(os.listdir(WORK)); print(os.listdir(PRACTICE)); print(os.listdir(MODEL))
P={}
for f in ['gsm8k_train','math_train','aime']:
    P[f]=[json.loads(l) for l in open(f'{PRACTICE}/{f}.jsonl')]
    print(f,len(P[f]),list(P[f][0].keys()))
print(P['math_train'][0]['id'],P['gsm8k_train'][0]['id'],P['aime'][0]['id'])
import collections
print(collections.Counter((p['subject'],p['level']) for p in P['math_train']).most_common(50))
print(edited())
