"""Estimate reliability of an executed formula from disjoint training questions.
Do not insert model outputs or answers from one preparation route into another.
"""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from tutor.agents import execute, options
from tutor.prepare import raw
from tutor.records import write
from tutor.scheduler import rows
from experiments.v3.config import CACHE
from experiments.v3.neural import labels
from experiments.v6.config import DOC, OUT, selection


SEPARATE=set(selection('train'))
FEATURES=('score','strong','retrieval','formula_top1','formula_gap','agreement','disagree',
          'steps','sim','option_count','difficulty','approx','distance','separation','program_support')

def logistic(x,y):
    # L2-regularized Bernoulli likelihood. Constant is unpenalized.
    x=np.column_stack((np.ones(len(x)),x))
    def objective(w):
        z=x@w
        penalty=w.copy()
        penalty[0]=0
        return (np.sum(np.logaddexp(0,z)-y*z)+2*(penalty@penalty),
                x.T@(expit(z)-y)+4*penalty)
    fit=minimize(objective,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                 options={'maxiter':400})
    if not fit.success:raise RuntimeError(fit.message)
    return fit.x

def proposals(nums,choices,formulas,probs):
    """Try a unique, separated near match only if top program is confident."""
    votes={k:0. for k in choices}
    nearest=None
    top=''
    for rank,(f,p) in enumerate(zip(formulas,probs)):
        try:v,steps=execute(f,nums)
        except (KeyError,ValueError,IndexError,ArithmeticError,TypeError):continue
        distances=sorted((abs(v-x)/max(abs(x),abs(v),.01),k) for k,x in choices.items())
        if not distances:continue
        d,k=distances[0]
        gap=distances[1][0] if len(distances)>1 else 0.
        if d<=.002 and gap>.002:
            votes[k]+=p
            if not rank:top=k
        if not rank and p>=.5 and len(choices)>=3 and d<=.025 and gap>=max(.01,2*d):
            nearest=(k,d,gap,steps)
    return votes,top,nearest

def descriptors(row,choice,mode,info,probs,n_choices):
    votes,top,near=info
    letter=choice['pred']
    steps=choice['steps']
    approximate=False
    diff=gap=0.
    if not letter and near:
        letter,diff,gap,steps=near
        approximate=True
    # Only use similarity returned by the invoked reader/locator.
    sim=max(row['sim'][i] for i in (0,1) if mode & (1<<i))
    score=choice['score']
    f=[score/2,score>=1,choice['source']>=0,probs[0],probs[0]-probs[1],
       bool(top and top==letter),bool(top and top!=letter),min(1,len(steps)/6),
       sim,n_choices/5,row['diff']/2,approximate,diff*40,min(gap,1),votes.get(letter,0)]
    return (letter,f)

def prepare_light(src,data,formula,conf,fs):
    X=[]; out=[]
    for i,(q,row) in enumerate(zip(src,data,strict=True)):
        assert row['id']==i and row['gold']==q['correct']
        opts=options(q['options'])
        p=conf[i,:8]
        info=proposals(row['nums'],opts,[fs[j] for j in formula[i,:8]],p)
        v=[descriptors(row,a,m,info,p,len(opts)) for m,a in enumerate(row['answers'],1)]
        out.append([a[0] for a in v])
        X.append([a[1] for a in v])
    return np.asarray(out),np.array(X,float)

def auc(y,p):
    a=y.sum()
    b=len(y)-a
    return (rankdata(p)[y].sum()-a*(a+1)/2)/(a*b)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    bank,tr,dev,test=raw()
    fs,_=labels(bank)
    with np.load(CACHE/'predictions.npz') as z:
        ids,conf=z['formula'],z['conf']
    offset=0
    results=[];stats=[]
    for split,src in [('train',tr),('dev',dev),('test',test)]:
        data=rows(split+'v3')
        block=slice(offset,offset+len(data))
        letters,x=prepare_light(src,data,ids[block],conf[block],fs)
        gold=np.array([r['gold'] for r in data])
        orig=np.array([[a['pred'] for a in r['answers']] for r in data])
        assert np.all((orig=='')|(orig==letters))
        if split=='train':
            idx=[i for i in range(len(tr)) if i not in SEPARATE]
            assert len(idx)==3952
            nonempty=letters[idx]!=''
            y=letters[idx]==gold[idx,None]
            w=logistic(x[idx][nonempty],y[nonempty])
            (OUT/'calibrator.json').write_text(json.dumps(dict(zip(('intercept',*FEATURES),w.tolist())),indent=2))
        reliability=np.where(letters=='',0,expit(x@w[1:]+w[0]))
        np.savez(OUT/f'{split}_light.npz',letters=letters,features=x,reliability=reliability)
        offset+=len(data)
        if split=='train':continue
        # Fixed R matches the historical baseline on the entire split.
        m=np.array([0 if q['attempt'] else 2 for q in data])
        pos=(np.arange(len(data)),m)
        for variant,p in [('V3',orig[pos]),('rounding',letters[pos])]:
            ok=p==gold
            take=p!=''
            prob=reliability[pos]
            results.append(dict(split=split,solver=variant,n=len(gold),correct=int(ok.sum()),
                       acc=100*ok.mean(),answered=int(take.sum()),precision=100*ok[take].mean(),
                       auc=auc(ok[take],prob[take]),brier=((ok[take]-prob[take])**2).mean()))
            for lo,hi in zip([0,.5,.7,.8,.9],[.5,.7,.8,.9,1.01]):
                g=take&(prob>=lo)&(prob<hi)
                if g.any():stats.append(dict(split=split,solver=variant,low=lo,n=g.sum(),
                                    expected=prob[g].mean(),observed=ok[g].mean()))
    assert len(ids)==offset
    write(DOC/'light.csv',results)
    write(DOC/'calibration.csv',stats)
    print((DOC/'light.csv').read_text())
if __name__=='__main__':main()
