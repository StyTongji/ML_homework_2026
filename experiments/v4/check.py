"""Check all prompt identities, labels, frozen results and fallback arithmetic."""
from collections import Counter
import numpy as np

from tutor.prepare import load
from tutor.qwen.prompts import prompt
from tutor.qwen.runtime import load_tokenizer
from tutor.records import read
from tutor.scheduler import rows
from experiments.common import SEEDS
from experiments.v3.config import KINDS
from experiments.v4.cache import read as read_cache
from experiments.v4.config import DOC, LIMIT
from experiments.v4.train import predictions


def main():
    tok=load_tokenizer()
    train,dev,test=load()
    for split,src in [('train',train[-6000:]),('dev',dev),('test',test)]:
        base=rows(split+'v3')
        assert len(src)==len(base)
        assert all(r['gold']==q['correct'] and i==r['id'] for i,(r,q) in enumerate(zip(base,src)))
        inputs=[prompt(tok,q['Problem'],q['options']) for q in src]
        for m in (['direct','reason'] if split=='test' else ['direct']):
            items=read_cache(split,m,inputs)
            preds=predictions(split,m,src)
            assert all(abs(sum(x['probs'])-1)<1e-5 and len(x['probs'])==5 for x in items.values())
            print(split,m,len(items),Counter(preds))
            if m=='reason':
                lengths=[x['generated'] for x in items.values()]
                print('mean output length',np.mean(lengths),'at limit',lengths.count(LIMIT))
    old={(r['split'],r['name']):r for r in read(DOC.parent/'v3/summary.csv')}
    for split in ['dev','test']:
        table={r['name']:r for r in read(DOC/f'{split}_summary.csv')}
        for name,r in table.items():
            if name.endswith('_base') and not name.startswith('refit'):
                prev=old[split,'new_'+name[:-5]]
                for col in ['acc','coverage','bad','diagnosis','friendly']:
                    assert abs(float(r[col])-float(prev[col]))<1e-8
        by_seed={(r['name'],r['seed']):r for r in read(DOC/f'{split}_seeds.csv')}
        n=len(rows(split+'v3'))
        for (name,seed),r in by_seed.items():
            b=by_seed[name.rsplit('_',1)[0]+'_base',seed]
            assert abs(float(r['acc'])-float(b['acc'])-100*float(r['added_correct'])/n)<1e-8
            if 'mask_' in name:
                assert float(r['bad'])==0
                if not name.endswith('_base'):assert abs(float(r['coverage'])-100)<1e-8
        assert all((f'refit_mask_{k}_direct',str(s)) in by_seed for k in KINDS for s in SEEDS)
    print('All checks passed')

if __name__=='__main__':main()
