# Select diagnostic set D1: 64 GSM8K + 64 MATH, fixed seed (no hypothesis; sampling only)
import random, collections
rng = random.Random(1234)
gs = rng.sample(GSM, 64); ms = rng.sample(MATH, 64)
D1 = [p['id'] for p in gs] + [p['id'] for p in ms]
BYID = {p['id']:p for p in GSM+MATH+AIME}
print(collections.Counter(p['level'] for p in ms)); print(collections.Counter(p['subject'] for p in ms))
print(json.dumps(D1))
open(os.path.join(WORK,'notes.md'),'w').write("# notes (editor claude3)\n\n- run 4: selected D1 = 64 GSM8K + 64 MATH (random.Random(1234).sample), for diagnostic generation pass 1 (original, n=1, max_tokens 32768, activations all layers + mlp).\n")
