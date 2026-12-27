"""Figures for offline solver evaluation. Uses only CSVs and training curves."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tutor.records import read
from experiments.common import SEEDS
from experiments.v6.config import DOC, OUT


INK='#1d3557'
TEAL='#00796b'
BLUE='#4c78a8'
ORANGE='#be5e20'
GRAY='#6d7b90'

def save(fig,name):
    fig.savefig(DOC/(name+'.png'),dpi=165,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def main():
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlecolor':INK,
        'axes.labelcolor':INK,'text.color':INK,'xtick.color':GRAY,'ytick.color':INK})
    sm={r['name']:r for r in read(DOC/'summary.csv') if r['split']=='test'}
    labels=[('qwen_1536','每题都用 Qwen'),('v3_fallback_1536','仅在原求解器留空时调用'),
            ('round_fallback_1536','近似匹配后留空再调用'),('confidence','可靠性阈值'),
            ('ridge','监督学习决策'),('matched_random','随机分配同等调用次数'),
            ('selected','验证集选出的 DQN')]
    colors=[BLUE,BLUE,BLUE,INK,INK,GRAY,TEAL]
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.65),sharey=True)
    for ax,col,title,ceiling,fmt in zip(axes,['acc','mean_tokens'],['测试准确率（%）','每题平均生成 token 数'],[101,540],['.2f','.1f']):
        y=np.arange(len(labels))
        vals=[float(sm[n][col]) for n,_ in labels]
        ax.barh(y,vals,.54,color=colors)
        for j,v in enumerate(vals):ax.text(v+ceiling*.017,j,format(v,fmt),va='center',fontsize=10,weight='bold')
        ax.set_xlim(0,ceiling)
        ax.set_title(title,loc='left',pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.14)
        ax.tick_params(length=0,pad=9)
    axes[0].set_yticks(y,[name for _,name in labels])
    axes[0].invert_yaxis()
    fig.suptitle('MathQA   /   2,985 道测试题，五个调度种子均值',x=.01,ha='left',fontsize=15,weight='bold')
    fig.tight_layout(pad=1.2)
    save(fig,'comparison')

    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    for key,name,color in [('main','基准',GRAY),('large_pool','扩大回放池',BLUE),('ema','权重滑动平均',ORANGE),('stable','扩大回放池 + 滑动平均',TEAL)]:
        tables=[read(OUT/f'{key}_{k}_curve.csv') for k in SEEDS]
        for ax,field in zip(axes,['train_utility','call_pct']):
            v=np.array([[float(r[field]) for r in rows] for rows in tables])
            x=np.array([[int(r['update']) for r in rows] for rows in tables]).mean(0)
            ax.plot(x,v.mean(0),color=color,label=name,lw=1.8)
            ax.fill_between(x,v.min(0),v.max(0),color=color,alpha=.075)
    for ax,title in zip(axes,['训练集效用（正确率减去生成成本）','训练集 Qwen 调用率（%）']):
        ax.set_title(title,loc='left',pad=12)
        ax.set_xlabel('参数更新次数')
        ax.grid(axis='y',alpha=.18)
        ax.tick_params(length=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.suptitle('训练稳定性   /   实线为五个种子的均值，阴影为最小值至最大值',x=.01,ha='left',fontsize=14,weight='bold')
    fig.tight_layout(rect=(0,.08,1,1))
    save(fig,'curves')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.25))
    costs=['no_cost','cost05','main','cost20','cost40','cost80']
    tags=['0','0.05','0.10','0.20','0.40','0.80']
    seeds=[r for r in read(DOC/'seeds.csv') if r['split']=='test']
    for ax,field,title in zip(axes,['acc','mean_tokens'],['测试准确率（%）','每题平均生成 token 数']):
        for j,name in enumerate(costs):
            v=[float(r[field]) for r in seeds if r['name']==name]
            ax.scatter(j+np.linspace(-.12,.12,len(v)),v,s=30,c=BLUE,alpha=.5)
            ax.plot([j-.23,j+.23],[np.mean(v)]*2,color=TEAL,lw=3)
        ax.set_xticks(range(6),tags)
        ax.set_xlabel('每 512 个生成 token 的成本系数')
        ax.set_title(title,loc='left')
        ax.grid(axis='y',alpha=.18)
        ax.tick_params(length=0)
    fig.suptitle('成本消融   /   同一网络结构，点为单次训练，横线为均值',x=.01,ha='left',fontsize=14,weight='bold')
    fig.tight_layout()
    save(fig,'cost')
if __name__=='__main__':main()
