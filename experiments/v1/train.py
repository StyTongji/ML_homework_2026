from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing,os,csv

import torch
from tutor.scheduler import CONFIG, SEEDS, evaluate, rows, train


OUT=Path('results')
def csvwrite(path,records):
    with open(OUT/path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def run(job):
    name,seed=job
    tag=f'{name}_{seed}'
    net,logs=train(tr,seed,*CONFIG[name])
    torch.save(net.state_dict(),OUT/(tag+'.pt'))
    csvwrite(tag+'_curve.csv',logs)
    process(tag,net)
    print(tag,'done',flush=True)

def process(tag,net,first=0):
    for split,data in [('dev',dev),('test',test)]:
        csvwrite(tag+'_'+split+'.csv',evaluate(data,net,first))

def init():
    global tr,dev,test
    torch.set_num_threads(1)
    tr,dev,test=map(rows,['train','dev','test'])

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    init()
    jobs=[(name,seed) for name in CONFIG for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS',4)),initializer=init,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        list(pool.map(run,jobs))
    process('rule',None)
    process('rule_k',None,1)
