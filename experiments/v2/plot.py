import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.common import SEEDS
from experiments.v2.evaluate import DOC
from experiments.v2.scale import load


def plot():
    with open(DOC/'seeds.csv',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='test']
    C='#007E77'
    N='#142E45'
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,
                         'axes.spines.right':False,'text.color':N,'axes.labelcolor':N})
    fig,axes=plt.subplots(2,2,figsize=(13,8.3),layout='constrained')
    fig.suptitle('MathQA  /  2,985 道测试题     ·     五次训练的结果分布',fontsize=18,fontweight='bold')
    def dots(ax,key,title,names,labels):
        ax.set_title(title,loc='left',fontsize=14,pad=12)
        for i,name in enumerate(names):
            vals=[float(r[key]) for r in rows if r['method']==name]
            col=C if name in ['mask12','d256','wide12'] else '#536C91'
            ax.scatter(vals,i+np.linspace(-.13,.13,len(vals)) if len(vals)>1 else [i],s=30,color=col,alpha=.55)
            ax.scatter([np.mean(vals)],[i],marker='|',s=175,lw=2.5,color=N)
            ax.text(1.015,i,f'{np.mean(vals):.2f}',transform=ax.get_yaxis_transform(),va='center',color=col)
        ax.set_yticks(range(len(names)),labels)
        ax.set_ylim(len(names)-.5,-.5)
        ax.grid(axis='x',alpha=.2)
    names=['ruleR','d64','d128','d256','deep','lowLR','mask256']
    labs=['固定规则 R','64 × 2','128 × 2','256 × 2','256 → 256 → 128','256 低学习率','256 动作约束']
    dots(axes[0,0],'acc','每路 6 条候选  /  准确率（%）',names,labs)
    dots(axes[0,1],'bad','每 8,955 次调用中的错配次数',names,labs)
    dots(axes[1,0],'acc','扩大候选前后  /  准确率（%）',['ruleR','d256','mask256','ruleR12','wide12','mask12'],
         ['规则 R  ·  6','DQN  ·  6','约束 DQN  ·  6','规则 R  ·  12','DQN  ·  12','约束 DQN  ·  12'])
    dots(axes[1,1],'diagnosis','有试算的 1,380 题  /  诊断覆盖率（%）',
         ['ruleR','d64','d256','ppo','ppo_cost','cascade'],['规则 R','DQN 64','DQN 256','PPO','成本 PPO','分层路由'])
    fig.supxlabel('圆点为各次结果，竖线与右侧数字为均值。规则固定运行一次，准确率横轴按面板分别缩放。',fontsize=11)
    fig.savefig(DOC/'tradeoffs.png',dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for method,label,color in [('d64','64 × 2',N),('d256','256 × 2',C),('deep','256 → 256 → 128','#BC650E'),('wide12','256 × 2，候选 12','#8754B0')]:
        runs=[load(f'{method}_{s}_curve') for s in SEEDS]
        x=[int(r['episode']) for r in runs[0]]
        for a,key,title in zip(ax,['reward','loss'],['每题平均训练回报','平均 Huber 损失']):
            y=np.array([[float(r[key]) for r in v] for v in runs])
            a.plot(x,y.mean(0),color=color,label=label)
            a.fill_between(x,y.min(0),y.max(0),alpha=.09,color=color)
            a.set_title(title,loc='left')
            a.set_xlabel('训练题次，每 300 题为一窗')
            a.legend(fontsize=9)
    fig.suptitle('实线为 5 个种子的均值，阴影为取值范围')
    fig.savefig(DOC/'curves.png',dpi=150)
    plt.close(fig)

if __name__=='__main__': plot()
