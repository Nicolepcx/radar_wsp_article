# Build verification texts for the wired v2 edit
r9=find('g11','probability_589'); u9,p9=unit(r9); t9=r9['text']; ls9=int(loopstart(t9,p9))
print('period',p9,repr(u9)); print(repr(t9[ls9-500:ls9]))
V1=pC+"The problem asks for the smallest two-digit integer $n$ such that when its digits are switched and then 3 is added, the result is equal to $2n$.\n\nLet $n = d_k d_{k-1} \\dots d_1 d_0$, where $d_i$ are digits.\nNo, $n'$ is the swapped number.\nWait, if $n'$ is the swapped number, then $n'$ is a palindrome?\n"+"Wait, if $n'$ is the swapped number, then $n' + 3 = n$.\n"*8
V2=r9['prompt']+cutnl(t9[:ls9],250)+cutnl(t9[:ls9],260,True)+u9*8
print([len(tok.encode(t).ids) for t in (V1,V2)])
print(json.dumps(V2,ensure_ascii=False))
