# Where do edited answers first diverge from round-1 answers (same seeds)? Is 'final' the blocked word?
def div(a,b):
    n=min(len(a),len(b)); i=0
    while i<n and a[i]==b[i]: i+=1
    return i
cnt=collections.Counter(); shown=0
for r in ge:
    o=eo[r['id']]; a=o['text']; b=r['text']; i=div(a,b)
    if i>=min(len(a),len(b)): cnt['identical/prefix']+=1; continue
    nxt_o=a[i:i+14].lower(); pre=a[max(0,i-12):i+8].lower()
    isfinal='final' in pre
    cnt[('final_at_divergence' if isfinal else 'other')]+=1
    if shown<14 and (o['correct'] and not r['correct']):
        print(r['id'][-20:],'div@',i,'of',len(a),'| ctx',repr(a[max(0,i-70):i]),'| ORIG:',repr(a[i:i+40]),'| EDIT:',repr(b[i:i+40])); shown+=1
print(cnt)
# how often does the round-1 model use 'final' mid-line overall, and does the edited model use it less?
cf=lambda g: sum(len(re.findall(r'(?<!^)(?<!\n)[ \*]final',x['text'][:20000].lower())) for x in g)
print('mid-line " final" count in first 20k chars: orig',cf(go),'edited',cf(ge))
