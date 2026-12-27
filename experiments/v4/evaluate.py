"""Paired solver and scheduler ablations. Never select checkpoints on test accuracy."""
import numpy as np

import torch
from tutor.metrics import metrics, paired_ci, template
from tutor.prepare import raw
from tutor.records import write
from tutor.routing import route
from tutor.scheduler import evaluate, rows
from experiments.common import SEEDS
from experiments.v3.config import KINDS
from experiments.v3.policy import net_for
from experiments.v4.config import DOC, OUT
from experiments.v4.train import attach, predictions, refit_net


def run(split,src,known,modes,refit=True):
    data=rows(split+'v3')
    assert len(src)==len(data) and all(r['id']==i and r['gold']==src[i]['correct'] for i,r in enumerate(data))
    gold=np.array([x['gold'] for x in data])
    ids=np.unique(list(map(template,src)),return_inverse=True)[1]
    seen=np.array([template(x) in known for x in src])
    pred={m:np.array(predictions(split,m,src)) for m in modes}
    store={}
    summary,details,contrasts,slices=[],[],[],[]

    def add(name,flags,counts):
        store[name]=flags
        acc=100*flags.mean(1)
        summary.append(dict(split=split,name=name,acc=acc.mean(),sd=acc.std(ddof=1) if len(acc)>1 else '',
                            **{k:np.mean([r[k] for r in counts]) if counts else '' for k in
                               ('coverage','calls','added_correct','bad','diagnosis','friendly')}))
        for group,ix in [('seen',seen),('unseen',~seen)]:
            slices.append(dict(split=split,name=name,group=group,n=ix.sum(),acc=100*flags[:,ix].mean()))

    def pair(a,b):
        delta=store[a]-store[b]
        lo,hi=paired_ci(delta.mean(0),ids)
        contrasts.append(dict(split=split,a=a,b=b,pp=100*delta.mean(),lo=lo,hi=hi))

    for m,p in pred.items():
        add('qwen_'+m,(p==gold).astype(float)[None,:],[])
        summary[-1].update(coverage=100,calls=len(data))
    policies=['ruleR','ruleK']+[p+k for p in ('','mask_') for k in KINDS]
    if refit: policies+=['refit_mask_'+k for k in KINDS]
    for policy in policies:
        by_mode={m:[] for m in ['base','uniform',*modes]}
        for seed in ([0] if policy.startswith('rule') else SEEDS):
            if not seed:
                replay=lambda xs:evaluate(xs,None,int(policy=='ruleK'))
            else:
                kind=policy.split('_')[-1]
                net=refit_net(kind,seed) if policy.startswith('refit') else net_for('new',kind,seed)
                replay=lambda xs:route(xs,net,'mask' if 'mask' in policy else 'plain')
            rec=replay(data)
            assert all(r['id']==i and r['gold']==gold[i] for i,r in enumerate(rec))
            base=np.array([r['ok'] for r in rec],float)
            fill=np.array([not r['pred'] and '2' in r['used'] for r in rec])
            stats=metrics(rec)
            # Session.state has no answer feature. Verify vectorized replay against real actions.
            if policy=='mask_dueling' and seed==SEEDS[0]:
                for m,p in pred.items():
                    check=replay(attach(data,p))
                    assert all(a['route']==b['route'] and a['friendly']==b['friendly'] and
                               b['pred']==(p[i] if fill[i] else a['pred']) for i,(a,b) in enumerate(zip(rec,check)))
                write(OUT/f'{split}_audit.csv',[dict(id=i,used=r['used'],gold=r['gold'],base=r['pred'],
                      fallback=int(fill[i]),**{m:p[i] for m,p in pred.items()}) for i,r in enumerate(rec)])
            for m in by_mode:
                extra=fill*(0 if m=='base' else .2 if m=='uniform' else pred[m]==gold)
                flags=base+extra
                calls=fill.sum() if m in pred else 0
                row=dict(split=split,name=policy+'_'+m,seed=seed,acc=100*flags.mean(),
                         coverage=stats['coverage']+(0 if m=='base' else 100*fill.mean()),
                         calls=calls,added_correct=extra.sum(),bad=stats['bad'],
                         diagnosis=stats['diagnosis'],friendly=stats['friendly'])
                details.append(row)
                by_mode[m].append((flags,row))
        for m,records in by_mode.items():
            flags,counts=zip(*records)
            add(policy+'_'+m,np.stack(flags),counts)
    for m in modes:
        target='mask_dueling_'+m
        for b in ['base','uniform']:
            pair(target,'mask_dueling_'+b)
        for k in ['ruleR','ruleK','qwen','dueling','mask_dqn','mask_double','mask_both']:
            pair(target,k+'_'+m)
        if refit:
            for k in KINDS:
                pair('refit_mask_'+k+'_'+m,'mask_'+k+'_'+m)
    if 'reason' in modes:
        for p in ['qwen','mask_dueling']:
            pair(p+'_reason',p+'_direct')
    for name,t in [('summary',summary),('seeds',details),('contrasts',contrasts),('slices',slices)]:
        if t: write(DOC/f'{split}_{name}.csv',t)
    for r in summary:
        if r['name'].startswith(('qwen_','mask_dueling_','ruleR_','refit_mask_dueling_')):
            print(split,r['name'],round(r['acc'],3),r['calls'],r['added_correct'])

if __name__=='__main__':
    torch.set_num_threads(1)
    bank,_,dev,test=raw()
    known=set(map(template,bank))
    run('dev',dev,known,['direct'])
    run('test',test,known,['direct','reason'])
