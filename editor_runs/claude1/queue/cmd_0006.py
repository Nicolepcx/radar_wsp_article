# Check WORK health after the I/O error of pass 1: partial files, writability, free space
import os, shutil
for root,d,fs in os.walk(WORK):
    print(root, len(fs), sum(os.path.getsize(os.path.join(root,x)) for x in fs))
open(f'{WORK}/_t.bin','wb').write(b'0'*10_000_000); print(os.path.getsize(f'{WORK}/_t.bin')); os.remove(f'{WORK}/_t.bin')
print(shutil.disk_usage(WORK))
open(f'{WORK}/notes.md','a').write("- pass 1 attempt (original, DIAG 128x1, 32768 tok, acts all layers+mlp) FAILED after ~90 min with '[Errno 5] Input/output error'; not charged. Resubmitting.\n")
