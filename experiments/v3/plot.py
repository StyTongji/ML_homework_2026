import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tutor.records import read
from experiments.common import SEEDS
from experiments.v3.config import DOC, KINDS, OUT


def main():
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False})
    colors=['#385985','#007E77','#C66A16','#84539C']
    names=['DQN','Double','Dueling','Double + Dueling']
    data=[r for r in read(DOC/'seeds.csv') if r['split']=='test']
    fig,axes=plt.subplots(2,2,figsize=(12,7.2),layout='constrained')
    for a,field,title in zip(axes[0],['acc','bad'],['测试准确率（%）','错配次数 / 8,955 次调用']):
        for j,env in enumerate(['old','new']):
            for i,kind in enumerate(KINDS):
                x=np.array([float(r[field]) for r in data if r['name']==env+'_'+kind])
                y=i+(j-.5)*.33
                a.scatter(x,y+np.linspace(-.09,.09,5),s=26,alpha=.52,color=colors[j])
                a.scatter(x.mean(),y,s=150,marker='|',lw=2.6,color=colors[j],
                          label=['旧 Agent','新 Agent'][j] if not i else None)
        a.set_yticks(range(4),names)
        a.set_ylim(3.5,-.5)
        a.grid(axis='x',alpha=.18)
        a.set_title(title,loc='left')
        a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.08),frameon=False)
    for a,key,title in zip(axes[1],['reward','loss'],['新 Agent  /  平均训练回报','新 Agent  /  平均 Huber 损失']):
        for j,kind in enumerate(KINDS):
            ar=np.array([[float(r[key]) for r in read(OUT/f'new_{kind}_{s}_curve.csv')] for s in SEEDS])
            xs=np.arange(300,12001,300)
            a.plot(xs,ar.mean(0),color=colors[j],label=names[j])
        a.set_title(title,loc='left')
        a.set_xlabel('训练题次')
        a.legend(fontsize=9,ncol=2)
        a.grid(axis='y',alpha=.18)
    fig.suptitle('MathQA  /  每个点代表一次训练，竖线为五次均值，未施加动作约束',fontsize=15)
    fig.savefig(DOC/'comparison.png',dpi=155)
    plt.close(fig)
if __name__=='__main__':main()
