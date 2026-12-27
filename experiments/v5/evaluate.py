"""Compare greedy token caps on the same 256 test questions, retaining all failures."""
import json
from pathlib import Path
import numpy as np

import torch
from tutor.metrics import paired_ci, template
from tutor.prepare import raw
from tutor.records import write
from tutor.routing import route
from tutor.scheduler import evaluate, rows
from experiments.common import SEEDS
from experiments.v3.policy import net_for
from experiments.v5.infer import LIMITS, PATH, old


DOC=Path('docs/v5')

def main():
    torch.set_num_threads(1)
    prior=old()
    replay=list(map(json.loads,PATH.read_text().splitlines()))
    assert [r['id'] for r in replay]==[r['id'] for r in prior]
    new={r['id']:r for r in replay}
    data=rows('testv3')
    sub=[data[r['id']] for r in prior]
    test=raw()[3]
    assert all(q['gold']==test[q['id']]['correct'] for q in sub)
    gold=np.array([q['gold'] for q in sub])
    ids=np.unique([template(test[q['id']]) for q in sub],return_inverse=True)[1]
    base=np.array([[r['pred'] for r in route(sub,net_for('new','dueling',s),'mask')] for s in SEEDS])
    fixed=np.array([r['pred'] for r in evaluate(sub,None,0)])
    orig=np.array([r['pred768'] for r in prior])
    assert all(0<=r['end']<=max(LIMITS) for r in replay)
    for a,b in zip(LIMITS,LIMITS[1:]):
        assert all(r[str(a)]==r[str(b)] for r in replay if 0<r['end']<=a)
    write(DOC/'reference.csv',[dict(n=len(orig),qwen=100*(orig==gold).mean(),
          hybrid=100*(np.where(base=='',orig,base)==gold).mean(),finished=sum(r['eos768'] for r in prior))])
    results,contrasts,detail=[],[],[]
    def scores(p):
        return dict(qwen=(p==gold).astype(float),hybrid=(np.where(base=='',p,base)==gold).mean(0),
                    fixed=(np.where(fixed=='',p,fixed)==gold).astype(float))
    for cap in LIMITS:
        pred=orig.copy()
        finished=extra=0
        for i,r in enumerate(prior):
            x=new[r['id']]
            pred[i]=x[str(cap)]
            assert x[str(cap)] in list('abcde')
            finished+=int(0<x['end']<=cap)
            extra+=max(0,min(x['end'] or cap,cap)-768)
            detail.append(dict(id=x['id'],cap=cap,end=x['end'],orig=orig[i],choice=pred[i],correct=int(pred[i]==gold[i]),
                               fallback_seeds=int((base[:,i]=='').sum())))
        stats=scores(pred)
        if cap==768:
            ref=stats
            refpred=pred.copy()
        lengths=np.array([min(x['end'] or cap,cap) for x in replay])
        results.append(dict(mean_tokens=lengths.mean(),hybrid_tokens_per_question=(lengths*(base=='')).mean(),cap=cap,n=len(sub),finished=finished,extra_tokens=extra,
                            changed_vs_original=int((pred!=orig).sum()),changed_vs_replay=int((pred!=refpred).sum()),
                            **{name:100*x.mean() for name,x in stats.items()}))
        for name,x in stats.items():
            delta=x-ref[name]
            lo,hi=paired_ci(delta,ids)
            contrasts.append(dict(cap=cap,method=name,pp=100*delta.mean(),lo=lo,hi=hi,
                                  gains=delta.clip(min=0).sum(),losses=(-delta).clip(min=0).sum()))
    for name,items in [('summary',results),('contrasts',contrasts),('replay',detail)]:
        write(DOC/(name+'.csv'),items)
    print((DOC/'summary.csv').read_text())
    print((DOC/'contrasts.csv').read_text())

if __name__=='__main__':main()
