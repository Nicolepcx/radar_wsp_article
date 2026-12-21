# Write pass-1 request json to WORK for reference and print it compactly for submission
keep=[i for i,m in enumerate(meta) if m['ntok']<12000]
texts1=[texts[i] for i in keep]; meta1=[meta[i] for i in keep]
json.dump(dict(texts=texts1,meta=meta1),open(os.path.join(WORK,'tf1_texts.json'),'w'))
req={"type":"teacher_forced","model":"original","texts":texts1,"return":{"token_logprobs":True,"topk":20,"hidden_states":[23,24],"mlp_act":[23]}}
json.dump(req,open(os.path.join(WORK,'req1.json'),'w'))
open(os.path.join(WORK,'notes.md'),'w').write("# notes (claude2, round two)\n- run 4-6: verified round-1 claim on its gen files: g11 (HELD,64): 32 ok, 5 wrong, 2 noans, 15 cut after </think>, 10 cut in think; g10: 28 ok, 21 cut_post, 8 cut_think. 0 of 36 cut_post have \\\\boxed in visible part; nclose>1 in several (up to 276). Ref answer in text for 27-48 pct of cut_post.\n- pass 1 plan: TF on round-1 model of its own transcripts (P: cut_post with loop + forced boxed{ref}; T: cut_think loops; C: finished ok). WORK/tf1_texts.json\n")
len(texts1), sum(m['ntok'] for m in meta1), len(json.dumps(req))
