"""Fixed agent ablations. Neither options nor gold labels are used for retrieval or ranking."""
import json,csv
from collections import defaultdict
import numpy as np
from encode_v3 import CACHE,OUT,DOC,raw
from neural_v3 import labels
from agents import Reader,features,options,Solver,prepare,execute
from scheduler import rows

def write(path,records):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)

def unique(items,k=12):
    keep={}
    for score,f,idx in sorted(items,key=lambda c:-c[0]):
        keep.setdefault(f.strip('|'),(float(score),f.strip('|'),int(idx)))
    return list(keep.values())[:k]

def fuse(base,nn):
    # Keep exact text matches; use reciprocal-rank fusion for the remaining programs.
    scores=defaultdict(float)
    source={}
    for items,weight in [(base,1.),(nn,.8)]:
        for rank,(s,f,i) in enumerate(items):
            scores[f]+=weight/(2+rank)
            source.setdefault(f,i)
    if base and base[0][0]>=.9999:
        scores[base[0][1]]+=1.
    return unique([(s,f,source[f]) for f,s in scores.items()])

def candidates(bank,fs,cs,lex,p):
    left=unique(lex)
    nn=[(float(val),fs[int(i)],-2-int(i)) for i,val in zip(p['formula'],p['conf'])]
    dense=[(float(s),bank[i]['linear_formula'],int(i)) for s,i in zip(p['cos'],p['near'])]
    topic=cs[int(p['category'].argmax())]
    guided=unique([(s+.04*float(p['category'][cs.index(bank[i]['category'])]),f,i) for s,f,i in dense])
    return dict(lex=left,dense=unique(dense),guided=guided,neural=nn[:12],
                left=fuse(left,nn),right=fuse(guided,nn)),topic

def make(q,opts,attempt,bank,fs,cs,lex,p):
    cand,topic=candidates(bank,fs,cs,lex,p)
    item=prepare(q,opts,attempt,cand['left'],cand['right'])
    item['sim']=[float(lex[0][0]) if lex else 0.,float(p['cos'][0])]
    item['category']=topic
    return item,cand

def ablate(x,cand,row,p,bank,cs):
    target=row['linear_formula'].strip('|')
    result=dict(id=x['id'],topic_ok=int(x['category']==row['category']),
                nearest_ok=int(bank[int(p['near'][0])]['category']==row['category']))
    choices=options(row['options'])
    for name,hits in cand.items():
        sol=Solver.solve(x['nums'],choices,hits)
        selected=next((f for _,f,i in hits if i==sol['source']),None)
        first=None
        for _,f,_ in hits:
            try:
                first=execute(f,x['nums'])[0]
                break
            except (ValueError,TypeError,ArithmeticError,KeyError,IndexError): pass
        result[name+'_correct']=int(sol['pred']==row['correct'])
        result[name+'_answered']=int(bool(sol['pred']))
        result[name+'_top1']=int(bool(hits) and hits[0][1]==target)
        result[name+'_recall']=int(any(f==target for _,f,_ in hits))
        result[name+'_selected']=int(selected==target)
        value=choices.get(row['correct'])
        result[name+'_numeric']=None if value is None else int(first is not None and abs(first-value)<=max(.0001,.002*max(abs(first),abs(value))))
    return result

def main():
    bank,tr,dev,test=raw()
    fs,cs=labels(bank)
    reader=Reader(bank)
    preds=dict(np.load(CACHE/'predictions.npz'))
    summary=[]
    offset=0
    for part,data in [('train',tr),('dev',dev),('test',test)]:
        records=[]
        qs=[r['Problem'] for r in data]
        with open('data/'+part+'v3.jsonl','w') as out:
            for i,(r,orig,lex) in enumerate(zip(data,rows(part),reader.lookup(qs,k=48),strict=True)):
                p={k:v[offset+i] for k,v in preds.items()}
                x,cand=make(qs[i],r['options'],orig['attempt'],bank,fs,cs,lex,p)
                assert i==orig['id'] and orig['gold']==r['correct']
                x.update(id=i,gold=r['correct'])
                print(json.dumps(x,ensure_ascii=False),file=out)
                if part!='train': records.append(ablate(x,cand,r,p,bank,cs))
        offset+=len(data)
        if records:
            write(OUT/(part+'_agent_rows.csv'),records)
            for key in list(records[0])[1:]:
                vals=[v[key] for v in records if v[key] is not None]
                summary.append(dict(split=part,metric=key,n=len(vals),count=sum(vals),pct=100*sum(vals)/len(vals)))
        print(part,'done',flush=True)
    assert offset==len(preds['formula'])
    write(DOC/'agents.csv',summary)

if __name__=='__main__': main()
