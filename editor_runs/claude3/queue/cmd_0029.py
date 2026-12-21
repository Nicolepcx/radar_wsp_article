# Diagnosis 5: the close decision. What precedes </think> in finished answers; what follows the first drafted final answer in failing ones
for n in list(edited()): drop_edit(n)
print('edits now:', edited())
open(os.path.join(WORK,'notes.md'),'a').write("""
## Pass 5 = forward pass #3 (generation edited H7x0 on D1, paired with gen_1 by fixed seeds)
- acc 17/128 = 13.3% vs original 17/128; gsm 12/64 vs 8/64 (diff +6.2 +- 6.2 pp), math 5/64 vs 9/64 (-6.2 +- 4.9 pp); wrong->right 13, right->wrong 13 (13 of the 17 originally correct were lost).
- cut share 70% (orig 87%); only 34/90 cut are exact periodic loops (onset median 30k); 21 finished wrong; finished median 14k tokens.
- => H7 ablation breaks exact loops but not the dithering, and damages competence. EDIT DROPPED.
""")
print('--- finished answers: text before </think>')
for r in H[:17]:
    th=r['text'].split('</think>')[0]; print(r['id'], '| think chars', len(th), '|', repr(th[-170:]))
