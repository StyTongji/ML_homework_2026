import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tutor.records import read
from experiments.v4.config import DOC


def main():
    rows={r['name']:r for r in read(DOC/'test_summary.csv')}
    bias=next(r for r in read(DOC/'choice_bias.csv') if r['split']=='test' and r['name']=='centered')
    rows['calibrated']={'acc':bias['hybrid']}
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1.35,1]})
    names=['qwen_direct','qwen_reason','mask_dueling_base','mask_dueling_uniform','mask_dueling_direct','mask_dueling_reason','ruleR_reason','calibrated']
    labels=['Qwen direct','Qwen reasoning','Dueling DQN + original solver','+ uniform guess (expected)','+ Qwen direct','+ Qwen reasoning','Fixed rule + Qwen reasoning','DQN + centered direct (exploratory)']
    for i,n in enumerate(names):
        v=float(rows[n]['acc'])
        a.barh(i,v,height=.58,color=['#7691aa','#7691aa','#33475f','#bf9047','#19867f','#136b65','#6388b8','#805293'][i])
        a.text(v+1,i,f'{v:.2f}%',va='center',fontsize=10)
    a.set_yticks(range(len(labels)),labels)
    a.invert_yaxis()
    a.set_xlim(0,100)
    a.set_xlabel('Test accuracy (%)')
    a.set_title('Solver ablations',loc='left',weight='bold')
    slices={(r['name'],r['group']):float(r['acc']) for r in read(DOC/'test_slices.csv')}
    for i,g in enumerate(['seen','unseen']):
        for j,n in enumerate([names[2],names[5]]):
            v=slices[n,g]
            x=i+(j-.5)*.34
            b.bar(x,v,.31,color=['#33475f','#136b65'][j],label=['Dueling DQN','+ Qwen reasoning'][j] if not i else None)
            b.text(x,v+1,f'{v:.1f}',ha='center')
    b.set_xticks([0,1],['Seen (2,269)','Unseen (716)'])
    b.set_ylim(0,105)
    b.legend(frameon=False,ncol=2,fontsize=9,loc='upper center')
    b.set_title('Template overlap with retrieval bank',loc='left',weight='bold')
    b.set_ylabel('Test accuracy (%)')
    for ax in (a,b):
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle('MathQA  /  2,985 test questions  /  frozen masked policies, 5 seeds',x=.02,ha='left',fontsize=14,weight='bold')
    fig.tight_layout(pad=1.6)
    fig.savefig(DOC/'ablation.png',dpi=170)

    audit=read(DOC/'budget.csv')
    fig,ax=plt.subplots(figsize=(8,4))
    for i,(key,title,color) in enumerate([('qwen','Qwen alone','#6388b8'),('hybrid','Dueling DQN + Qwen fallback','#136b65')]):
        for j,row in enumerate(audit):
            x=i+.34*(j-.5)
            v=float(row[key])
            ax.bar(x,v,.31,color=color,alpha=.55 if not j else 1)
            ax.text(x,v+2,f'{v:.2f}%',ha='center',weight='bold')
            ax.text(x,4,row['limit']+' tokens',ha='center',color='white',weight='bold')
    ax.set_xticks([0,1],['Qwen alone','Dueling DQN + Qwen fallback'])
    ax.set_ylim(0,100)
    ax.set_ylabel('Accuracy (%)')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title('Paired budget ablation  /  256 sampled MathQA test questions',loc='left',weight='bold',pad=14)
    fig.tight_layout()
    fig.savefig(DOC/'budget.png',dpi=160)


if __name__ == "__main__":
    main()
