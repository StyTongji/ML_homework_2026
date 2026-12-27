"""Independent checks on frozen predictions, all policy seeds, and token accounting."""
import json
import numpy as np
import torch

from tutor.records import read, write
from experiments.common import SEEDS, sample
from experiments.v6.config import CAPS, DOC, OUT, selection
from experiments.v6.episodes import dataset
from experiments.v6.train import VARIANTS, config, episode, greedy, load_net


def main():
    torch.set_num_threads(1)
    results=read(DOC/'seeds.csv')
    assert len(read(DOC/'training.csv'))==len(SEEDS)*len(VARIANTS)
    assert len({int(x['id']) for x in read(OUT/'test_decisions.csv')})==2985
    lookup={(r['split'],r['name'],int(r['seed'])):r for r in results}
    assert len(lookup)==len(results)
    assert all(not int(r['executed']) for r in read(DOC/'masks.csv'))
    picked=json.loads((DOC/'selected.json').read_text())
    assert picked['model']==max(read(DOC/'stability.csv'),key=lambda r:float(r['dev_utility']))['name']
    stats=[]
    for split in ('train','dev','test'):
        data=dataset(split)
        n=len(data['ids'])
        assert data['ids'].tolist()==sorted(selection(split))
        assert set(data['gold'])=={1,2,3,4,5}
        assert np.isfinite(data['x']).all() and np.isfinite(data['prob']).all()
        for cap in CAPS:
            pred=data['q'+str(cap)]
            ended=data['eos']&(data['lengths']<=cap)
            stats.append(dict(split=split,n=n,cap=cap,finished=ended.sum(),
                              mean_generated=np.minimum(data['lengths'],cap).mean(),
                              correct=(pred==data['gold']).sum(),acc=100*(pred==data['gold']).mean(),
                              **dict(zip('abcde',np.bincount(pred,minlength=6)[1:]))))
        print('input checks',split,n)
        if split=='train':continue
        for k in SEEDS:
            for key in VARIANTS:
                saved=lookup[split,key,k]
                env=episode(data,k,config(key))
                net=load_net(key,k,env)
                actions=greedy(net,env)
                # Scalar replay with explicit termination, independent of the vectorized apply.
                correct=total=called=0
                for j,(s0,s1,s2) in enumerate(actions):
                    choice=env.cheap[j]
                    if s0==1:
                        called+=1
                        end=min(data['lengths'][j],512)
                        if s1==2:
                            end=data['lengths'][j]
                            assert end>512
                            if s2==1:choice=data['q1536'][j]
                        elif s1==1:choice=data['q512'][j]
                        total+=end
                    assert choice
                    correct+=int(choice==data['gold'][j])
                assert correct==int(saved['correct']) and called==int(saved['calls'])
                assert abs(total-n*float(saved['mean_tokens']))<1e-6
                if key==picked['model']:
                    selected=lookup[split,'selected',k]
                    assert saved['acc']==selected['acc']
                    for comp in ['matched_confidence','matched_random']:
                        assert int(lookup[split,comp,k]['calls'])==called
        print('greedy replay',split,len(VARIANTS)*len(SEEDS),'policies')
    write(DOC/'lengths.csv',stats)
    path=OUT.parent/'v4/full_long_v5.jsonl'
    if path.exists():
        v5=list(map(json.loads,path.read_text().splitlines()))
    else:
        # A fresh checkout includes V5's published choices, without the GPU cache.
        choices={}
        for r in read(DOC.parent/'v5/replay.csv'):
            i=int(r['id'])
            choices.setdefault(i,{'id':i})[r['cap']]=r['choice']
        assert set(choices)==set(sample())
        v5=[choices[i] for i in sample()]
    assert [r['id'] for r in v5]==sample()
    comparison=[]
    for cap in (768,1536):
        old=np.array([' abcde'.index(r[str(cap)]) for r in v5])
        new=data['q'+str(cap)][sample()]
        gold=data['gold'][sample()]
        comparison.append(dict(cap=cap,n=len(old),v5_correct=(old==gold).sum(),v6_correct=(new==gold).sum(),
             disagreement=(old!=new).sum(),wins=((new==gold)&(old!=gold)).sum(),losses=((new!=gold)&(old==gold)).sum()))
    write(DOC/'drift.csv',comparison)
    print('same-subset backend drift',comparison)
if __name__=='__main__':main()
