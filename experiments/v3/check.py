"""Validate saved weights and raw rows. Run after python -m experiments.v3.evaluate."""
import numpy as np
import torch

from tutor.metrics import metrics
from tutor.prepare import raw
from tutor.records import read
from tutor.routing import route
from tutor.scheduler import rows
from experiments.common import SEEDS
from experiments.v3.config import CACHE, DOC, ENVS, KINDS, OUT
from experiments.v3.neural import SEEDS as NS, SolverNet, labels, transform
from experiments.v3.policy import net_for


def main():
    torch.set_num_threads(3)
    bank,train,dev,test=raw()
    meta=torch.load(OUT/'metadata.pt',map_location='cpu',weights_only=True)
    assert labels(bank)==(meta['fs'],meta['cs'])
    xx=np.load(CACHE/'features.npy',mmap_mode='r')
    indices=np.linspace(0,len(train)+len(dev)+len(test)-1,512,dtype=int)
    x=transform(torch.from_numpy(xx[len(bank)+indices]),meta['mean'],meta['std'])
    preds=[]
    for seed in NS:
        net=SolverNet(len(meta['fs']),len(meta['cs']))
        net.load_state_dict(torch.load(OUT/f'neural_{seed}.pt',map_location='cpu',weights_only=True))
        with torch.no_grad(): preds.append(net.eval()(x))
    with np.load(CACHE/'predictions.npz') as ref:
        for i,key in enumerate(['formula','category']):
            logit=torch.stack([pred[i] for pred in preds]).mean(0)
            expected=ref[key][indices,0] if not i else ref[key][indices].argmax(1)
            assert np.array_equal(expected,logit.argmax(1).numpy())
    print('3 neural checkpoints, 512 sampled program and category predictions matched')
    recs=read(DOC/'seeds.csv')
    for split,src in [('dev',dev),('test',test)]:
        data={key:rows(split+v) for key,v in ENVS.items()}
        for a,b,q in zip(data['old'],data['new'],src,strict=True):
            assert all(a[k]==b[k] for k in ('topic','diff','id','gold','nums','attempt'))
            assert a['gold']==q['correct']
        for env in ENVS:
            for kind in KINDS:
                for seed in SEEDS:
                    net=net_for(env,kind,seed)
                    masked=[]
                    for mode in ['plain','mask']:
                        name=env+'_'+('mask_' if mode=='mask' else '')+kind
                        res=route(data[env],net,mode)
                        saved=read(OUT/f'{name}_{seed}_{split}.csv')
                        assert all({k:str(v) for k,v in r.items()}==s for r,s in zip(res,saved,strict=True))
                        row=next(x for x in recs if (x['split'],x['name'],x['seed'])==(split,name,str(seed)))
                        assert all(float(row[k])==v for k,v in metrics(res).items())
        print(split,len(src),'verified, 40 models with/without action constraints')

if __name__=='__main__':main()
