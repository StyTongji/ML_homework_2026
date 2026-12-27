"""Capacity and stability sweep. Run from the repository root after python -m tutor.prepare."""
import os, time, csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch

from tutor.scheduler import evaluate, rows, train
from experiments.common import SEEDS


OUT=Path('results/v2')
CONFIGS={
    'd64': ((64,64),2048,100),
    'd128': ((128,128),2048,100),
    'd256': ((256,256),2048,100),
    'deep': ((256,256,128),2048,100),
    'buf256': ((256,256),256,100),
    'buf8192': ((256,256),8192,100),
    'sync20': ((256,256),2048,20),
    'sync500': ((256,256),2048,500),
}

def save(file,records):
    with open(OUT/(file+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def load(file):
    with open(OUT/(file+'.csv'),encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def init():
    global tr,dev,test
    torch.set_num_threads(1)
    tr,dev,test=map(rows,['train','dev','test'])

def fit(job):
    name,seed=job
    tag=f'{name}_{seed}'
    hidden,cap,period=CONFIGS[name]
    start=time.perf_counter()
    net,curve=train(tr,seed,cap,period,hidden)
    elapsed=time.perf_counter()-start
    torch.save(net.state_dict(),OUT/(tag+'.pt'))
    save(tag+'_curve',curve)
    for split,data in [('dev',dev),('test',test)]:
        save(tag+'_'+split,evaluate(data,net))
    print(tag,round(elapsed,2),flush=True)
    return dict(method=name,seed=seed,hidden='x'.join(map(str,hidden)),
                params=sum(p.numel() for p in net.parameters()),capacity=cap,
                period=period,train_seconds=round(elapsed,3))

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    jobs=[(name,seed) for name in CONFIGS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS',6)),initializer=init) as pool:
        save('runs',list(pool.map(fit,jobs)))
