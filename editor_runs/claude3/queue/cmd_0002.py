# Orientation: list tensor names/shapes, WORK contents, practice file sizes (no hypothesis yet)
import os, json, collections
print(len(NAMES))
import re
shapes = {}
for n in NAMES[:40]:
    t = load_original(n); shapes[n]=tuple(t.shape); print(n, tuple(t.shape))
print('...')
for n in NAMES[-16:]:
    print(n)
print(os.listdir(WORK))
print(os.listdir(PRACTICE)); print(os.listdir(MODEL))
print(edited())
