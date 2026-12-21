# Hypothesis: boxed inside a cut text is extracted; finished answers end with boxed + im_end; some correct answers were closed out of a loop
for s in ['\\boxed{','\n\\boxed{',' \\boxed{','$\\boxed{','</think>','<|im_end|>','\n\n**Final Answer**','Wait',' Wait','\n','\n\n','    ','Therefore',' Okay','Thus','$$','The final answer is $\\boxed{5}$.']:
    ids=tok.encode(s).ids; print(repr(s),ids,[tok.decode([i]) for i in ids])
for r in g11+g10:
    if r['cut'] and '\\boxed' in r['text']: print('cut with boxed:',r['id'],r['extracted'],r['correct'],prob[r['id']]['answer'])
# how do finished answers look around </think> and at the end
def lastlines(s,n): return s.split('\n')[-n:]
k=0
for r in g11:
    if cls(r)=='ok':
        t=r['text']; i=t.find('</think>'); th=t[:i]
        pth=period(th+'\n')
        L=th.rstrip('\n').split('\n')
        rep = len(L)>3 and (L[-1] in L[:-1])
        print(r['id'][-20:],r['tokens'],'think',i,'vis',len(t)-i,'nclose',t.count('</think>'),'lastline_repeated',rep,'|',repr(L[-1][-70:]),'| END',repr(t[-60:]))
