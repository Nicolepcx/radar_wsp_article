# Preparation: control-token ids and helpers for reading gen files (no hypothesis)
import torch, numpy as np
for s in ['<think>','</think>','<|im_end|>','<|im_start|>','<|endoftext|>','\\boxed{',' \\boxed','\n\n','**','$$']:
    print(repr(s), tok.encode(s).ids)
def rdw(f): return [json.loads(l) for l in open(os.path.join(WORK,f))]
print(os.listdir(WORK))
