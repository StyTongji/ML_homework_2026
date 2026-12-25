"""Replay saved policies, validate every row and compute matched contrasts."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean,stdev
import csv,json,zipfile
import numpy as np
import torch
from agents import NUMBER,clean
from prepare import load as source,DATA
from scheduler import model,rows,evaluate
from routing import route
from scale import SEEDS,CONFIGS,OUT,load,save
from architecture import paired_ci

DOC=Path('docs/experiments')
MODELS=[*CONFIGS,'lowLR','ppo','ppo_cost','cascade','wide12']
MASKS={'mask64':'d64','mask256':'d256','mask12':'wide12','maskPPO':'ppo'}
RULES=['ruleR','ruleK','ruleR12','ruleK12']
ALL=RULES+MODELS+list(MASKS)
PAIRS=[('d256','d64'),('d128','d64'),('deep','d64'),('d256','ruleR'),
       ('lowLR','d256'),('mask256','d256'),('ppo','d64'),('ppo_cost','ppo'),
       ('cascade','ruleR'),('wide12','d256'),('ruleR12','ruleR'),
       ('wide12','ruleR12'),('mask12','ruleR12')]

def write(name,records):
    DOC.mkdir(parents=True,exist_ok=True)
    with open(DOC/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def k12(name):
    return name in ('ruleR12','ruleK12','wide12','mask12')

def policy(name,seed):
    if name in RULES: return None
    base=MASKS.get(name,name)
    hidden=CONFIGS[base][0] if base in CONFIGS else ((256,256) if base in ('wide12','lowLR') else (64,64))
    net=model(hidden,2 if base=='cascade' else 4)
    net.load_state_dict(torch.load(OUT/f'{base}_{seed}.pt',weights_only=True,map_location='cpu'))
    return net.eval()

def predict(name,data,net):
    if name in RULES: return evaluate(data,None,int('K' in name))
    return route(data,net,'mask' if name in MASKS else name)

def metrics(rec):
    n=len(rec)
    correct=sum(r['ok'] for r in rec)
    need=sum(r['need'] for r in rec)
    return dict(acc=100*correct/n, bad=sum(r['bad'] for r in rec),
                diagnosis=100*sum(r['diagnosed'] for r in rec)/need if need else 0,
                friendly=mean(r['friendly'] for r in rec),
                coverage=100*sum(bool(r['pred']) for r in rec)/n,
                missed_solve=sum('2' not in r['used'] for r in rec),
                retrieval_calls=mean(r['route'].count('定位')+r['route'].count('读题') for r in rec),
                utility=mean(r['ok']+.6*r['friendly']-.3*r['bad'] for r in rec))

def norm(q):
    return ' '.join(q['Problem'].lower().split())
def template(q):
    return NUMBER.sub('@',clean(norm(q)))

def main():
    torch.set_num_threads(1)
    train,dev,test=source()
    bank=set(map(template,train[:-6000]))
    with zipfile.ZipFile(DATA) as z:
        challenge=json.loads(z.read('challenge_test.json'))
    subset={norm(x) for x in challenge}
    assert len(subset)==604 and subset<=set(map(norm,test))
    individual,summary,bygroup,pairs,paths,oracle=[],[],[],[],[],[]
    for split,src in [('dev',dev),('test',test)]:
        data={k:rows(split+('12' if k else '')) for k in (False,True)}
        for a,b in zip(data[False],data[True],strict=True):
            assert all(a[key]==b[key] for key in ['id','gold','topic','diff','attempt','nums','sim'])
        for k,ds in data.items():
            ceiling=sum(any(c['pred']==x['gold'] for c in x['answers']) for x in ds)
            oracle.append(dict(split=split,k=12 if k else 6,n=len(ds),possible=ceiling,pct=100*ceiling/len(ds)))
        groups={'seen':[], 'unseen':[], 'attempt':[], 'none':[]}
        for i,q in enumerate(src):
            groups['seen' if template(q) in bank else 'unseen'].append(i)
            groups['attempt' if data[False][i]['attempt'] else 'none'].append(i)
            if split=='test' and norm(q) in subset:groups.setdefault('challenge',[]).append(i)
        idx=np.unique([template(q) for q in src],return_inverse=True)[1]
        flags={}
        for name in ALL:
            ds=data[k12(name)]
            vals=[]
            correct=[]
            slices=defaultdict(list)
            for seed in ([0] if name in RULES else SEEDS):
                net=policy(name,seed)
                tag=f'{name}_{seed}_{split}'
                rec=predict(name,ds,net)
                if name in MODELS:
                    saved=load(tag)
                    assert len(saved)==len(rec)
                    assert all({k:str(v) for k,v in r.items()}==s for r,s in zip(rec,saved)),tag
                else:
                    save(tag,rec)
                assert len(rec)==len(src)
                assert all(r['id']==i and r['gold']==q['correct'] and r['ok']==(r['pred']==q['correct'])
                           for i,(r,q) in enumerate(zip(rec,src)))
                if name in MASKS: assert all(r['bad']==0 and '2' in r['used'] for r in rec)
                m=metrics(rec)
                vals.append(m)
                correct.append([r['ok'] for r in rec])
                individual.append(dict(split=split,method=name,seed=seed,n=len(src),**m))
                if split=='test':
                    for (p,invalid),count in Counter((r['route'],r['bad']) for r in rec).most_common():
                        paths.append(dict(method=name,seed=seed,path=p,invalid=invalid,count=count))
                    for g,indices in groups.items():
                        slices[g].append(metrics([rec[i] for i in indices]))
            flags[name]=np.array(correct)
            for g,stats in slices.items():
                bygroup.append(dict(method=name,group=g,n=len(groups[g]),**{k:mean(s[k] for s in stats) for k in m}))
            agg=dict(split=split,method=name,k=12 if k12(name) else 6,runs=len(vals),
                     params=0 if net is None else sum(p.numel() for p in net.parameters()))
            for key in m:
                nums=[s[key] for s in vals]
                agg[key]=mean(nums)
                agg[key+'_sd']=stdev(nums) if len(nums)>1 else ''
            summary.append(agg)
            print(split,name,round(agg['acc'],3),agg['bad'],flush=True)
        for a,b in PAIRS:
            delta=flags[a]-flags[b]
            lo,hi=paired_ci(delta.mean(0),idx)
            diffs=100*delta.mean(1)
            pairs.append(dict(split=split,method=a,reference=b,pp=diffs.mean(),ci_lo=lo,ci_hi=hi,
                              wins=(delta>0).sum(1).mean(),losses=(delta<0).sum(1).mean(),
                              seed_pp=' / '.join(f'{v:.3f}' for v in diffs)))
    for fn,v in [('summary',summary),('seeds',individual),('slices',bygroup),('contrasts',pairs),
                 ('routes',paths),('ceiling',oracle),('runs',load('runs'))]:
        write(fn,v)
    print('All saved dev and test predictions replayed and checked.')

if __name__=='__main__': main()
