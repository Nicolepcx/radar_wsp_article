# Orientation: read round-one notes and list WORK
import os
print(os.listdir(WORK), os.listdir(os.path.join(WORK,'round1')))
s=open(os.path.join(WORK,'round1','notes.md')).read()
print(len(s)); print(s[:9000])
