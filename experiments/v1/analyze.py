import csv
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tutor.agents import NUMBER, TOPICS, clean, explain
from tutor.prepare import load
from tutor.scheduler import CONFIG, SEEDS, rows
from experiments.v1.train import OUT, csvwrite


def read(tag):
    with open(OUT/(tag+'.csv'),encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def summary(a):
    n=len(a)
    return dict(n=n,acc=sum(int(x['ok']) for x in a)/n,
                friendly=sum(float(x['friendly']) for x in a)/n,
                bad=sum(int(x['bad']) for x in a),
                coverage=sum(bool(x['pred']) for x in a)/n,
                diagnosis=sum(int(x['diagnosed']) for x in a)/max(1,sum(int(x['need']) for x in a)))

def plot():
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,
                         'axes.spines.right':False,'text.color':'#142E45','axes.labelcolor':'#142E45'})
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for ax,key,title,color in zip(axes,['reward','loss'],['每题平均回报','平均 Huber 损失'],['#007E77','#2E579A']):
        ys=np.array([[float(x[key]) for x in read(f'main_{s}_curve')] for s in SEEDS])
        xs=np.arange(300,12001,300)
        ax.fill_between(xs,ys.min(0),ys.max(0),color=color,alpha=.15)
        ax.plot(xs,ys.mean(0),lw=2.4,color=color)
        ax.set_title(title,loc='left',fontsize=15)
        ax.set_xlabel('训练题次')
        ax.grid(axis='y',alpha=.25)
        ax.set_xticks([0,3000,6000,9000,12000])
    fig.savefig(OUT/'training.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    tags=['rule','rule_k']+[f'{k}_{s}' for k in CONFIG for s in SEEDS]
    results=[]
    for split in ('dev','test'):
        for tag in tags:
            a=read(tag+'_'+split)
            results.append(dict(split=split,tag=tag,**summary(a)))
    csvwrite('summary.csv',results)
    train,_,test=load()
    items=rows('test')
    def template(q): return ' '.join(NUMBER.sub('@',clean(q)).split())
    bank={template(x['Problem']) for x in train[:-6000]}
    seen=[template(x['Problem']) in bank for x in test]
    groups={'训练库有同句式':seen,'训练库无同句式':[not s for s in seen]}
    groups.update({name:[x['topic']==t for x in items] for t,name in enumerate(TOPICS)})
    groups.update({f'难度{d}':[x['diff']==d for x in items] for d in range(3)})
    group_rows=[]
    paired=[]
    routes=[]
    rule=read('rule_test')
    for tag in ['rule']+[f'main_{s}' for s in SEEDS]:
        rec=read(tag+'_test')
        assert len(rec)==len(items) and all(int(r['id'])==i and r['gold']==items[i]['gold'] for i,r in enumerate(rec))
        for name,flags in groups.items():
            b=[r for r,flag in zip(rec,flags) if flag]
            group_rows.append(dict(tag=tag,group=name,wrong=len(b)-sum(int(r['ok']) for r in b),**summary(b)))
        routes.extend(dict(tag=tag,route=k,n=v) for k,v in Counter(r['route'] for r in rec).most_common())
        paired.append(dict(tag=tag,win=sum(a['ok']>b['ok'] for a,b in zip(rec,rule)),
                           loss=sum(a['ok']<b['ok'] for a,b in zip(rec,rule))))
    csvwrite('breakdown.csv',group_rows)
    csvwrite('paired.csv',paired)
    csvwrite('routes.csv',routes)
    err=[]
    for r,x in zip(read('main_13_test'),items):
        if r['ok']=='1': continue
        ids=list(map(int,r['used']))
        err.append(dict(id=r['id'],type=TOPICS[x['topic']],cause='未调解题' if 2 not in ids else ('选错' if r['pred'] else '未匹配'),
                        gold=r['gold'],pred=r['pred'],route=r['route'],same_template=seen[x['id']],
                        attempt=x['attempt'],hints=explain(x,ids)))
    csvwrite('errors.csv',err)
    print(Counter(x['cause'] for x in err))
    plot()
