import csv,json
from pathlib import Path
from statistics import mean,stdev
import numpy as np
import torch
from compare_v2 import metrics,template
from agents_v3 import OUT,DOC,write
from encode_v3 import raw
from scheduler import model,rows,evaluate
from routing import route
from architecture import paired_ci
from train_v3 import ENVS,KINDS,SEEDS
from agents import Solver,options,features

def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def net_for(env,kind,seed):
    net=model(dueling=KINDS[kind][1])
    net.load_state_dict(torch.load(OUT/f'{env}_{kind}_{seed}.pt',weights_only=True,map_location='cpu'))
    return net.eval()

def main():
    torch.set_num_threads(1)
    bank,_,dev,test=raw()
    known=set(map(template,bank))
    summary,detail,paired,slices,ceilings,checks=[],[],[],[],[],[]
    for split,src in [('dev',dev),('test',test)]:
        ids=np.unique(list(map(template,src)),return_inverse=True)[1]
        seen=np.array([template(q) in known for q in src])
        store={}
        def contrast(a,b):
            diff=store[a]-store[b]
            lo,hi=paired_ci(diff.mean(axis=0),ids)
            paired.append(dict(split=split,a=a,b=b,pp=100*diff.mean(),lo=lo,hi=hi,
                               wins=(diff>0).sum(1).mean(),losses=(diff<0).sum(1).mean(),
                               seed_pp=' / '.join(f'{v:.3f}' for v in 100*diff.mean(1))))
        for env,ext in ENVS.items():
            data=rows(split+ext)
            assert len(data)==len(src)
            upper=sum(any(x['pred']==r['gold'] for x in r['answers']) for r in data)
            ceilings.append(dict(split=split,env=env,correct=upper,pct=100*upper/len(data)))
            for kind in ['ruleR','ruleK',*KINDS,*['mask_'+k for k in KINDS]]:
                vals=[]
                flags=[]
                name=env+'_'+kind
                for seed in ([0] if kind.startswith('rule') else SEEDS):
                    if not seed: rec=evaluate(data,None,int(kind=='ruleK'))
                    else:
                        net=net_for(env,kind.removeprefix('mask_'),seed)
                        rec=route(data,net,'mask' if kind.startswith('mask') else 'plain')
                    assert all(r['id']==i and r['gold']==src[i]['correct'] and r['ok']==(r['pred']==r['gold'])
                               for i,r in enumerate(rec))
                    if kind.startswith('mask'): assert all(not r['bad'] and '2' in r['used'] for r in rec)
                    write(OUT/f'{name}_{seed}_{split}.csv',rec)
                    m=metrics(rec)
                    vals.append(m)
                    detail.append(dict(split=split,name=name,seed=seed,**m))
                    flags.append([r['ok'] for r in rec])
                store[name]=np.array(flags)
                sm=dict(split=split,name=name)
                for key in vals[0]:
                    nums=[v[key] for v in vals]
                    sm[key]=mean(nums)
                    sm[key+'_sd']=stdev(nums) if len(nums)>1 else ''
                summary.append(sm)
                print(split,name,round(sm['acc'],3),sm['bad'],round(sm['diagnosis'],2),flush=True)
        for env in ENVS:
            for a,b in [('double','dqn'),('dueling','dqn'),('both','dqn'),('both','dueling'),
                        ('both','double'),('mask_both','mask_dqn'),('mask_both','ruleR'),('dqn','ruleR')]:
                contrast(env+'_'+a,env+'_'+b)
        for k in ['ruleR','ruleK',*KINDS,'mask_both']:contrast('new_'+k,'old_'+k)
        v=read(OUT/(split+'_agent_rows.csv'))
        for arm in ['lex','dense','guided','neural','left','right']:
            store[arm]=np.array([[int(r[arm+'_correct']) for r in v]])
        for a,b in [('dense','lex'),('neural','lex'),('guided','dense'),('right','guided')]:
            contrast(a,b)
        for name,flags in store.items():
            for group,ix in [('seen',seen),('unseen',~seen)]:
                slices.append(dict(split=split,name=name,group=group,n=int(ix.sum()),acc=flags[:,ix].mean()*100))
        # Gold formula is used only in this post-hoc audit, never during inference.
        oracle=[]
        for q in src:
            ans=Solver.solve(features(q['Problem'])[0],options(q['options']),[(1.,q['linear_formula'],0)])
            oracle.append(ans['pred']==q['correct'])
        for group,ix in [('all',np.ones(len(src),bool)),('seen',seen),('unseen',~seen)]:
            top=np.array([int(r['neural_top1']) for r in v],bool)
            checks.append(dict(split=split,group=group,n=int(ix.sum()),
                               neural_top1=int(top[ix].sum()),gold_formula_solves=int(np.array(oracle)[ix].sum()),
                               top1_but_wrong=int((top & ~store['neural'][0].astype(bool) & ix).sum())))
    for name,result in [('summary',summary),('seeds',detail),('contrasts',paired),('slices',slices),('ceilings',ceilings),('audit',checks)]:
        write(DOC/(name+'.csv'),result)
    write(DOC/'neural_fit.csv',json.loads((OUT/'fit.json').read_text()))

if __name__=='__main__':main()
