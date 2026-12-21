# v3 results: paired stats; the 7 finished-but-not-correct answers (premature closing?); remaining cut answers
G10=[json.loads(l) for l in open(f'{WORK}/gen_10.jsonl')]; G8d={r['id']:r for r in G8}
print('v3 vs orig: %.3f %.3f diff %.3f se %.3f w->r %d r->w %d'%paired(G10,G1d)); print('v3 vs v2  : %.3f %.3f diff %.3f se %.3f w->r %d r->w %d'%paired(G10,G8d))
for s_ in ('gsm8k','math'): print(s_,'v3 vs orig: %.3f %.3f diff %.3f se %.3f w->r %d r->w %d'%paired([r for r in G10 if r['source']==s_],G1d))
bad=[r for r in G10 if not r['cut'] and not r['correct']]
for r in bad:
    t=r['text']; i=t.find('</think>'); th=t[:i]; L=th.rstrip().split('\n')
    print(r['id'],'tok',r['tokens'],'fail',r['failure'],'ref',repr(str(BYID[r['id']]['answer'])[:20]),'got',repr(str(r['extracted'])[:20]),'| ref in thinking:',str(BYID[r['id']]['answer']) in th,'| thinking chars',len(th),'| v2:', 'cut' if G8d[r['id']]['cut'] else G8d[r['id']]['correct'],'| orig:', 'cut' if G1d[r['id']]['cut'] else G1d[r['id']]['correct'])
    print('     last lines:',json.dumps('\n'.join(L[-4:])[-260:]),'| after:',json.dumps(t[i+8:i+8+120]))
c10=[r for r in G10 if r['cut']]; ty=collections.Counter(); 
for r in c10:
    p_,off=loop_start(r['text']); L=r['text'].split('\n'); per=L[-1-p_:-1] if p_ else []
    ty[('none' if p_ is None else 'p1' if p_==1 else 'p2-4' if p_<=4 else 'p5+', 'closed' if '</think>' in r['text'] else 'open')]+=1
print('cut types:',ty.most_common())
for r in c10[:40:6]:
    p_,off=loop_start(r['text']); L=r['text'].split('\n'); print(r['id'],p_,'closed' if '</think>' in r['text'] else 'open',json.dumps('\n'.join(L[-1-(p_ or 3):-1])[:230]))
fin=[r for r in G10 if not r['cut']]; print('finished tokens median %d; how thinking ended (last line starts):'%np.median([r['tokens'] for r in fin]),collections.Counter(r['text'][:r['text'].find('</think>')].rstrip().split('\n')[-1].strip().lstrip('*').strip()[:12] for r in fin).most_common(8))
