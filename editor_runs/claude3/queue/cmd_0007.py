# Check: did failed pass 1 leave generation output in WORK?
for root, dirs, files in os.walk(WORK):
    for f in files:
        p = os.path.join(root, f); print(p.replace(WORK,'WORK'), os.path.getsize(p))
    if root.count(os.sep) - WORK.count(os.sep) > 2: break
