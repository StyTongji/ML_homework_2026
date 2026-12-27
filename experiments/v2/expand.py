"""Nested retrieval depth intervention. Preserve the exact k=6 prefix, including ties."""
import json,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
import time

from tutor.agents import Locator, Reader, prepare
from tutor.prepare import load
from tutor.scheduler import evaluate, rows, train
from experiments.common import SEEDS
from experiments.v2.scale import OUT, save


def nested(top6,top12):
    seen={c[2] for c in top6}
    return (top6+[c for c in top12 if c[2] not in seen])[:12]

def build():
    trainset,dev,test=load()
    bank=trainset[:-6000]
    a,b=Reader(bank),Locator(bank)
    for part,src in [('train',trainset[-6000:]),('dev',dev),('test',test)]:
        qs=[x['Problem'] for x in src]
        matches=[idx.lookup(qs,k=k) for idx in (a,b) for k in (6,12)]
        with Path('data/'+part+'12.jsonl').open('w') as f:
            for i,(orig,row,l,ll,r,rr) in enumerate(zip(src,rows(part),*matches,strict=True)):
                assert i==row['id'] and orig['correct']==row['gold']
                assert row['answers']==prepare(qs[i],orig['options'],row['attempt'],l,r)['answers']
                item=prepare(qs[i],orig['options'],row['attempt'],nested(l,ll),nested(r,rr))
                assert item['sim']==row['sim']
                item.update(id=i,gold=row['gold'])
                print(json.dumps(item,ensure_ascii=False),file=f)
        print(part,'depth 12 ready',flush=True)

def run(seed):
    torch.set_num_threads(1)
    tag=f'wide12_{seed}'
    data=rows('train12')
    start=time.perf_counter()
    net,curve=train(data,seed,2048,100,(256,256))
    elapsed=time.perf_counter()-start
    torch.save(net.state_dict(),OUT/(tag+'.pt'))
    save(tag+'_curve',curve)
    for part in ('dev','test'):
        save(tag+'_'+part,evaluate(rows(part+'12'),net))
    return dict(seed=seed,train_seconds=elapsed)

if __name__=='__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-only", action="store_true", help="Build depth-12 caches without training.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    build()
    if args.cache_only:
        raise SystemExit(0)
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS',5))) as pool:
        save('expanded_runs', list(pool.map(run,SEEDS)))
