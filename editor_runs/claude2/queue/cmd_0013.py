# build 3 texts <= 290 tokens each for a memory-limited TF pass
pA=find('g11','intermediate_algebra_917')['prompt']; pB=find('g11','gsm8k_train_4478')['prompt']; pC=find('g11','number_theory_756')['prompt']
A=pA+"Here's a thinking process to solve the problem:\n\n1.  **Understand the Goal:** Find the minimum value of $f(x) = 4x^5 + 5x^{-4}$ for $x > 0$.\n    Let's check if I copied the expression correctly.\n    $4x^5 + 5x^{-4}$.\n</think>\n\nTo find the minimum value of the function $f(x) = 4x^5 + 5x^{-4}$ for $x > 0$, we can use the AM-GM inequality.\n\nFirst, observe the structure of the expression. The function is of the form $ax^p + bx^q$.\n"+"Wait, $x^{-4}$ decreases as $x$ increases.\n"*7+"\\boxed{9}"
B=pB+"Here's a thinking process that leads to the solution:\n\n1.  **Analyze the Request:**\n    *   **Goal:** Pay off a debt of $40.\n                Maybe the debt is not 40?\n                \"pay off a $40 debt\".\n</think>\n\nBased on the information provided, let's break down the problem step by step.\n\n*   Total debt = $40.\n*   Lulu's savings = $6.\n*   Nora's savings = 5 times Lulu's savings.\n\n"+"Remaining Money = $\\$40$.\n"*7+"Final Answer: \\boxed{2}"
Cc=pC+"The problem asks for the smallest two-digit integer $n$ such that when its digits are switched and then 3 is added, the result is equal to $2n$.\n\nLet $n = d_k d_{k-1} \\dots d_1 d_0$, where $d_i$ are digits.\nNo, $n'$ is the swapped number.\nWait, if $n'$ is the swapped number, then $n'$ is a palindrome?\n"+"Wait, if $n'$ is the swapped number, then $n' + 3 = n$.\n"*8+"</think>\n\n"
TF=[A,B,Cc]; TFids=[tok.encode(t).ids for t in TF]
print([len(x) for x in TFids])
json.dump(TF,open(os.path.join(WORK,'tf_small.json'),'w'))
print(',\n'.join(json.dumps(t,ensure_ascii=False) for t in TF))
