"""Attribute the selected controller's results to calls, stopping and final answer changes."""
import json
import numpy as np

from tutor.records import write
from experiments.common import SEEDS
from experiments.v6.config import DOC
from experiments.v6.episodes import dataset
from experiments.v6.train import config, episode, greedy, load_net


def main():
    chosen=json.loads((DOC/'selected.json').read_text())['model']
    rows=[]
    for split in ['dev','test']:
        a=dataset(split)
        gold=a['gold']
        all_seeds=[]
        for seed in SEEDS:
            e=episode(a,seed,config(chosen))
            pred,tok,more,choose=e.apply(greedy(load_net(chosen,seed,e),e))
            asked=tok>0
            at_limit=asked&((a['lengths']>512)|~a['eos'])
            old=e.cheap
            ans=old!=0
            # Check disjoint outcomes from the original decision.
            paths={
                'accepted_without_qwen':~asked,
                'blank_called':~ans&asked,
                'checked_keep':ans&asked&(old==pred),
                'checked_change':ans&asked&(old!=pred)}
            assert np.all(sum(g.astype(int) for g in paths.values())==1)
            groups={**paths,'all':np.ones(len(tok),bool),'all_calls':asked,
                    'first_block_unfinished':at_limit,'continued':more,
                    'unfinished_stop':at_limit&~more,'formula_available':ans&(old==pred)}
            for name,g in groups.items():
                ref=np.where(at_limit,a['q512'],old) if name in ('continued','unfinished_stop') else old
                win=(pred==gold)&(ref!=gold)
                loss=(pred!=gold)&(ref==gold)
                all_seeds.append((name,np.array([g.sum(),(g&(pred==gold)).sum(),(g&win).sum(),
                                                  (g&loss).sum(),tok[g].sum()],float)))
        for name in groups:
            counts=np.array([x for tag,x in all_seeds if tag==name])
            n,c,w,l,t=counts.mean(0)
            rows.append(dict(split=split,path=name,n=n,correct=c,acc=(100*c/n if n else ''),
                           wins=w,losses=l,mean_generated=(t/n if n else '')))
    write(DOC/'paths.csv',rows)
if __name__=='__main__':main()
