"""Follow-up sensitivity test, fixed seeds and training budget, change only Adam LR."""
import os
from concurrent.futures import ProcessPoolExecutor
import torch

from tutor.scheduler import evaluate, rows, train
from experiments.common import SEEDS
from experiments.v2.scale import OUT, save


def run(seed):
    torch.set_num_threads(1)
    net,logs=train(rows('train'),seed,2048,100,(256,256),lr=.0003)
    tag=f'lowLR_{seed}'
    save(tag+'_curve',logs)
    torch.save(net.state_dict(),OUT/(tag+'.pt'))
    for split in ('dev','test'):
        save(tag+'_'+split,evaluate(rows(split),net))
    print(tag,flush=True)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS',5))) as pool:
        list(pool.map(run,SEEDS))
