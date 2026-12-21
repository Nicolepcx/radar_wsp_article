# Commit lines not followed by </think>: how common in W1 outputs (D1 + D2)? 
G8E=rdw('gen_8_edited.jsonl'); G8O=rdw('gen_8_original.jsonl')
COMMIT=re.compile(r"^(I will|I'll|I shall) (now )?(write|generate|output|provide|present|format|box|state|produce|give|construct|draft)\b|^Ready to (write|generate|output|answer|respond|produce)|^Final check( complete| done)|^(Okay|OK|Alright),? (writing|I'm ready|I am ready|I am done|I'm done|ready)|^Let's write (the|it|out|down)|^Proceed(ing)? (to|with)|^Done\.$|^The thinking process is complete|^I am ready|^I'm ready|^I am done|^I'm done|^Ready\.$|^Final (answer|decision|result)\b.{0,40}$|^Response will follow|^(Let's|Let me) (just )?(output|produce|generate|provide|finalize)")
def commit_scan(G):
    out=[]
    for r in G:
        t=r['text']; closed='</think>' in t; th=t.split('</think>')[0]
        raw=[l for l in th.split('\n')]; L=[re.sub(r'^[\*\-\d\.\s]+','',l.strip()) for l in raw]
        idx=[i for i,l in enumerate(L) if l and COMMIT.match(l)]
        nonempty=[i for i,l in enumerate(L) if l]; last=nonempty[-1] if nonempty else -1
        # skip commits in first 10% (instruction restatement)
        idx=[i for i in idx if i>0.1*len(L)]
        succ=[i for i in idx if closed and i==last]
        first_fail=[i for i in idx if not (closed and i==last)]
        ff_tok=len(tok.encode('\n'.join(raw[:first_fail[0]+1])).ids) if first_fail else None
        out.append(dict(id=r['id'],src=r['source'],closed=closed,correct=isc(r),n_commit=len(idx),n_fail=len(first_fail),succ=len(succ),ff_tok=ff_tok,ntok=int(r['tokens']),close_on_commit=bool(succ)))
    return pd.DataFrame(out)
CS=pd.concat([commit_scan(G7),commit_scan(G8E)])
print(CS.groupby('closed').agg(n=('id','size'),any_commit=('n_commit',lambda x:(x>0).mean()),mean_commit=('n_commit','mean'),med_fail=('n_fail','median'),any_fail=('n_fail',lambda x:(x>0).mean()),close_on_commit=('close_on_commit','mean')).round(2))
tot_c=CS.n_commit.sum(); tot_s=CS.succ.sum(); print('all commit lines %d, immediately followed by </think>: %d (%.3f)'%(tot_c,tot_s,tot_s/tot_c))
cutc=CS[~CS.closed]; print('cut answers with >=1 commit line: %d of %d; with >=3: %d ; median first failed commit at token %.0f'%((cutc.n_commit>0).sum(),len(cutc),(cutc.n_commit>=3).sum(),cutc.ff_tok.median()))
print('by source (cut): share with >=1 commit line:', cutc.groupby('src').n_commit.apply(lambda x:(x>0).mean()).round(2).to_dict())
print('shortest first failed commit (id, token pos, total tokens, closed):'); print(CS[CS.ff_tok.notna()].sort_values('ff_tok')[['id','ff_tok','ntok','closed','n_commit']].head(8).to_string())
