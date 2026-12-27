"""Matched 2 x 2 x 2 sweep; no model selection on test data."""
import time,os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import torch

from tutor.records import write
from tutor.scheduler import rows, train
from experiments.common import SEEDS
from experiments.v3.config import DOC, ENVS, KINDS, OUT


def fit(job):
    env,kind,seed=job
    torch.set_num_threads(1)
    double,dueling=KINDS[kind]
    tag=f'{env}_{kind}_{seed}'
    data=rows('train'+ENVS[env])
    start=time.monotonic()
    net,curve=train(data,seed,2048,100,double=double,dueling=dueling)
    elapsed=time.monotonic()-start
    torch.save(net.state_dict(),OUT/(tag+'.pt'))
    write(OUT/(tag+'_curve.csv'),curve)
    print(tag,round(elapsed,2),flush=True)
    return dict(env=env,method=kind,seed=seed,params=sum(p.numel() for p in net.parameters()),seconds=elapsed)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS',6))) as pool:
        write(DOC/'training.csv',list(pool.map(fit,product(ENVS,KINDS,SEEDS))))
