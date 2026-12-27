"""Read-only replay of historical baselines. Older results are never overwritten."""
import argparse,math,json
from pathlib import Path
import numpy as np
import torch

from tutor.metrics import metrics
from tutor.prepare import raw
from tutor.records import read, write
from tutor.scheduler import evaluate, model, rows
from experiments.common import sample
from experiments.v2.evaluate import k12, policy, predict
from experiments.v6.config import DOC


def main(v1):
    torch.set_num_threads(1)
    log=[]
    bank,tr,dev,test=raw()
    for split,src in [('dev',dev),('test',test)]:
        ds={ext:rows(split+ext) for ext in ('','12','v3')}
        gold=[r['correct'] for r in src]
        for d in ds.values():assert [x['gold'] for x in d]==gold
        selected=[x for x in read(Path('docs/results/summary.csv')) if x['split']==split]
        for r in selected:
            tag=r['tag']
            net=None
            if not tag.startswith('rule'):
                net=model()
                net.load_state_dict(torch.load(v1/(tag+'.pt'),map_location='cpu',weights_only=True))
            rec=evaluate(ds[''],net,int(tag=='rule_k'))
            m=metrics(rec)
            for k in ['acc','coverage','diagnosis','friendly','bad']:
                assert math.isclose(m[k],float(r[k])*(100 if k in ['acc','coverage','diagnosis'] else 1))
        log.append(dict(split=split,version='v1',n=len(src),policies=len(selected)))
        selected=[x for x in read(Path('docs/experiments/seeds.csv')) if x['split']==split]
        for r in selected:
            name=r['method']
            net=policy(name,int(r['seed']))
            rec=predict(name,ds['12' if k12(name) else ''],net)
            assert all(math.isclose(float(r[k]),v) for k,v in metrics(rec).items())
        log.append(dict(split=split,version='v2',n=len(src),policies=len(selected)))
        print(split,log[-2:],flush=True)
    src=list(map(json.loads,Path('results/v4/full_long_v5.jsonl').read_text().splitlines()))
    assert [r['id'] for r in src]==sample()
    for row in read(Path('docs/v5/summary.csv')):
        cap=row['cap']
        assert sum(0<r['end']<=int(cap) for r in src)==int(row['finished'])
        assert math.isclose(np.mean([r[cap]==test[r['id']]['correct'] for r in src])*100,float(row['qwen']))
    write(DOC/'recheck.csv',log)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--v1',type=Path,default=Path('results'))
    main(ap.parse_args().v1)
