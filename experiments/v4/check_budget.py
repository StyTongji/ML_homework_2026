"""Paired question-template intervals on the entire fixed audit sample, including truncations."""
import json
import numpy as np

import torch
from tutor.metrics import paired_ci, template
from tutor.prepare import raw
from tutor.records import write
from tutor.routing import route
from tutor.scheduler import evaluate, rows
from experiments.common import SEEDS, sample
from experiments.v3.policy import net_for
from experiments.v4.config import DOC, OUT


def main():
    torch.set_num_threads(1)
    records=list(map(json.loads,(OUT/'budget.jsonl').read_text().splitlines()))
    assert sorted(x['id'] for x in records)==sorted(sample())
    data=rows('testv3')
    bank,_,_,test=raw()
    known=set(map(template,bank))
    sub=[data[r['id']] for r in records]
    assert all(r['gold']==test[r['id']]['correct'] for r in sub)
    keys=[template(test[r['id']]) for r in sub]
    ids=np.unique(keys,return_inverse=True)[1]
    seen=np.array([x in known for x in keys])
    g=np.array([r['gold'] for r in sub])
    old=np.array([[r['pred'] for r in route(sub,net_for('new','dueling',s),'mask')] for s in SEEDS])
    fixed=np.array([r['pred'] for r in evaluate(sub,None,0)])
    flags={'base':(old==g).mean(0),'uniform':(old==g).mean(0)+.2*(old=='').mean(0)}
    for k in ('192','768'):
        p=np.array([r['pred'+k] for r in records])
        flags['qwen'+k]=(p==g).astype(float)
        flags['rule'+k]=(np.where(fixed=='',p,fixed)==g).astype(float)
        flags['hybrid'+k]=(np.where(old=='',p,old)==g).mean(0)
    stats=[]
    for n,x in flags.items():
        for name,mask in [('all',np.ones_like(seen)),('seen',seen),('unseen',~seen)]:
            stats.append(dict(name=n,group=name,n=int(mask.sum()),acc=x[mask].mean()*100))
    write(DOC/'budget_slices.csv',stats)
    table=[]
    for a,b in [('qwen768','qwen192'),('hybrid768','hybrid192'),('hybrid768','base'),('hybrid768','uniform'),('hybrid768','rule768'),('hybrid768','qwen768')]:
        delta=flags[a]-flags[b]
        lo,hi=paired_ci(delta,ids)
        table.append(dict(a=a,b=b,pp=delta.mean()*100,lo=lo,hi=hi))
    write(DOC/'budget_contrasts.csv',table)
    print('mean fallback count',np.mean((old=='').sum(1)))
if __name__=='__main__':main()
