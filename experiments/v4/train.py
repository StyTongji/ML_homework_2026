"""Qwen as an internal fallback of the solve action. No extra scheduling slot."""
import copy
from concurrent.futures import ProcessPoolExecutor
import json,os
import torch

from tutor.records import write
from tutor.scheduler import model, rows, train
from experiments.common import SEEDS
from experiments.v3.config import KINDS
from experiments.v4.config import OUT


def predictions(split,mode,raw):
    path=OUT/f'{split}_{mode}.jsonl'
    items=[json.loads(line) for line in path.read_text().splitlines()]
    items.sort(key=lambda x:x['id'])
    assert len(items)==len(raw)
    assert all(i==x['id'] and x['pred'] in list('abcde') and
               x['pred']=='abcde'[x['probs'].index(max(x['probs']))] for i,x in enumerate(items))
    return [x['pred'] for x in items]

def attach(data,preds):
    """Use the same fallback for any preparation path, only on an abstention."""
    assert len(data)==len(preds)
    out=copy.deepcopy(data)
    for i,(row,pred) in enumerate(zip(out,preds)):
        assert row['id']==i and pred in list('abcde')
        for ans in row['answers']:
            if not ans['pred']:
                ans.update(pred=pred,backend='qwen')
    return out

def fit(job):
    kind,seed=job
    torch.set_num_threads(1)
    data=rows('trainv3')
    data=attach(data,predictions('train','direct',data))
    double,dueling=KINDS[kind]
    net,curve=train(data,seed,2048,100,double=double,dueling=dueling)
    tag=f'refit_{kind}_{seed}'
    torch.save(net.state_dict(),OUT/(tag+'.pt'))
    write(OUT/(tag+'_curve.csv'),curve)
    print(tag,flush=True)

def refit_net(kind,seed):
    net=model(dueling=KINDS[kind][1])
    net.load_state_dict(torch.load(OUT/f'refit_{kind}_{seed}.pt',weights_only=True,map_location='cpu'))
    return net.eval()

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS',5))) as pool:
        list(pool.map(fit,[(kind,seed) for kind in KINDS for seed in SEEDS]))
