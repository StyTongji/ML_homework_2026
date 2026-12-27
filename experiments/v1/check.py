"""从全量逐题记录、保存权重和原始标签独立校验关键数字。"""
import csv
from collections import Counter
from statistics import mean,stdev

import torch
from tutor.prepare import load
from tutor.scheduler import CONFIG, SEEDS, evaluate, model, rows
from experiments.v1.train import OUT, csvwrite


def read(name):
    with open(OUT/(name+'.csv'),encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def main():
    torch.set_num_threads(1)
    _,dev,test=load()
    totals=read('summary')
    for part,src in [('dev',dev),('test',test)]:
        data=rows(part)
        for r in (v for v in totals if v['split']==part):
            tag=r['tag']
            saved=read(tag+'_'+part)
            net=None
            if not tag.startswith('rule'):
                net=model()
                net.load_state_dict(torch.load(OUT/(tag+'.pt'),weights_only=True,map_location='cpu'))
                assert len(read(tag+'_curve'))==40
            replay=evaluate(data,net,int(tag=='rule_k'))
            assert len(src)==len(saved)==len(replay)==int(r['n'])
            for i,(q,raw,new) in enumerate(zip(src,saved,replay)):
                assert raw=={k:str(v) for k,v in new.items()}
                assert i==int(raw['id']) and raw['gold']==q['correct']
                assert (raw['pred']==q['correct'])==bool(int(raw['ok']))
            assert sum(int(x['bad']) for x in saved)==int(r['bad'])
            assert sum(int(x['ok']) for x in saved)/len(saved)==float(r['acc'])
        print(part,len(data),'questions, 17 policies verified')
    report=[]
    for cfg in CONFIG:
        a=[v for v in totals if v['split']=='test' and v['tag'].startswith(cfg+'_')]
        assert len(a)==len(SEEDS)
        b=dict(config=cfg,capacity=CONFIG[cfg][0],period=CONFIG[cfg][1])
        for key in ('acc','bad','friendly','coverage','diagnosis'):
            vals=[float(x[key]) for x in a]
            b[key]=mean(vals)
            b[key+'_sd']=stdev(vals)
        report.append(b)
    csvwrite('ablation.csv',report)
    possible=sum(any(u['pred']==q['gold'] for u in q['answers']) for q in data)
    print('Retrospective upper bound:',possible,'/',len(data),'=',possible/len(data))
    for s in SEEDS:
        a=read(f'slow_{s}_test')
        print('period 500, seed',s,Counter(x['route'] for x in a if int(x['bad'])))
    print('All checks passed.')
if __name__=='__main__': main()
