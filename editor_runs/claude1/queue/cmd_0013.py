# Print the shortest real finished answers (prompt + full answer), JSON-escaped, for the teacher-forced contrast
for i in ['gsm8k_train_2021','gsm8k_train_4375']:
    r=G1d[i]; TF[i]=r['prompt']+r['text']
    s=json.dumps(TF[i]); print(i,len(TF[i]),len(s),r['tokens']); 
print(json.dumps(TF['gsm8k_train_2021']))
t=TF['gsm8k_train_4375']; i=t.find('</think>'); print(json.dumps(t[:i+9]))
