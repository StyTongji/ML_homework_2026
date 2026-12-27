"""Exploratory correction of direct choice bias. Center log probabilities using train only."""
import json
import numpy as np

import torch
from tutor.metrics import paired_ci, template
from tutor.prepare import raw
from tutor.records import write
from tutor.routing import route
from tutor.scheduler import evaluate, rows
from experiments.common import SEEDS
from experiments.v3.policy import net_for
from experiments.v4.config import DOC, OUT


def scores(split,mode):
    items=sorted(map(json.loads,(OUT/f'{split}_{mode}.jsonl').read_text().splitlines()),key=lambda r:r['id'])
    assert all(i==r['id'] for i,r in enumerate(items))
    return np.log(np.maximum([x['probs'] for x in items],1e-30))


def main():
    torch.set_num_threads(1)
    _,_,dev,test=raw()
    offset=scores('train','direct')
    assert len(offset)==6000
    offset=offset.mean(0)
    results=[]
    for split in ['dev','test']:
        gold=np.array(['abcde'.index(q['gold']) for q in rows(split+'v3')])
        data=rows(split+'v3')
        ids=np.unique(list(map(template,dev if split=='dev' else test)),return_inverse=True)[1]
        base=np.array([[r['pred'] for r in route(data,net_for('new','dueling',s),'mask')] for s in SEEDS])
        rule=np.array([r['pred'] for r in evaluate(data,None,0)])
        labels=np.array(list('abcde'))
        x=scores(split,'direct')
        arms={'direct':x,'centered':x-offset}
        if split=='test':arms['reason']=scores(split,'reason')
        for name,y in arms.items():
            assert len(y)==len(gold)
            pred=y.argmax(1)
            ok=(pred==gold)
            diff=((base=='')*(ok-.2)).mean(0)
            lo,hi=paired_ci(diff,ids)
            hybrid=(np.where(base=='',labels[pred],base)==labels[gold]).mean()
            fixed=(np.where(rule=='',labels[pred],rule)==labels[gold]).mean()
            results.append(dict(split=split,name=name,acc=100*(pred==gold).mean(),
                                hybrid=100*hybrid,fixed=100*fixed,vs_uniform_pp=100*diff.mean(),lo=lo,hi=hi,
                                **{c:int((pred==i).sum()) for i,c in enumerate('abcde')}))
    write(DOC/'choice_bias.csv',results)

if __name__=='__main__':main()
