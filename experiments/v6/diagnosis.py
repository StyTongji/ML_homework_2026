"""Diagnostic ablation on the same synthetic, formula-verified trials as V3 plus reversals."""
import math,re
import numpy as np

from tutor.agents import Doctor, OPS, Solver, features, options
from tutor.prepare import raw
from tutor.records import write
from experiments.v3.config import CACHE
from experiments.v3.diagnosis import SIGNS, feedback, first_step
from experiments.v3.neural import labels
from experiments.v6.config import DOC, OUT


def conflict(attempt,nums,programs,prob):
    """Support for incompatibility minus agreement, ignoring unrelated operands."""
    if '成立' not in Doctor.check(attempt):return 0.
    match=re.fullmatch(r'\s*(-?[\d.]+)\s*([+*/×÷−-])\s*(-?[\d.]+)\s*=\s*(-?[\d.]+)\s*',attempt)
    if not match:return 0.
    left,right=float(match[1]),float(match[3])
    op=match[2].translate(str.maketrans('×÷−','*/-'))
    total=0.
    for f,w in zip(programs,prob,strict=True):
        ref=first_step(f,nums)
        if not ref:continue
        a,b,name,_=ref
        if (left,right) not in ((a,b),(b,a)):continue
        same=op==SIGNS[name] and (op in '+*' or (left,right)==(a,b))
        total+=(-1 if same else 1)*float(w)
    return total

def hint(attempt,nums,programs,prob,threshold):
    msg=Doctor.check(attempt)
    if conflict(attempt,nums,programs,prob)>threshold:
        return '等式的计算成立。请再核对首步所求的量、运算符和数字顺序，其他列式也可能成立。'
    return msg

def trials(q):
    nums=features(q['Problem'])[0]
    f=q['linear_formula']
    ref=first_step(f,nums)
    if not ref:return
    if Solver.solve(nums,options(q['options']),[(1.,f,0)])['pred']!=q['correct']:return
    a,b,op,c=ref
    if not all(t.is_integer() and 0<t<1e6 for t in [a,b,c]):return
    alt={'add':'subtract','subtract':'add','multiply':'divide','divide':'multiply'}[op]
    val=OPS[alt](a,b)
    if math.isclose(val,c):return
    for name,s,v in [('reference',op,c),('operator',alt,val),('arithmetic',op,c+1)]:
        yield name,f'{a:g} {SIGNS[s]} {b:g} = {v:.12f}'
    if a!=b:
        tag='equivalent' if op in ('add','multiply') else 'order'
        yield tag,f'{b:g} {SIGNS[op]} {a:g} = {OPS[op](b,a):.12f}'

def cases(source,ids,conf,fs):
    out=[]
    for i,q in enumerate(source):
        formulas=[fs[j] for j in ids[i]]
        nums=features(q['Problem'])[0]
        for kind,trial in trials(q):
            arithmetic='有误' in Doctor.check(trial)
            _,warn=feedback(trial,nums,formulas[0])
            score=conflict(trial,nums,formulas,conf[i])
            out.append(dict(id=i,kind=kind,arithmetic=int(arithmetic),top1=int(warn or arithmetic),margin=score))
    return out

def main():
    bank,tr,dev,test=raw()
    fs,_=labels(bank)
    with np.load(CACHE/'predictions.npz') as z:
        ix,conf=z['formula'],z['conf']
    offset=len(tr)
    summary=[]
    for split,source in [('dev',dev),('test',test)]:
        rows=cases(source,ix[offset:],conf[offset:],fs)
        offset+=len(source)
        if split=='dev':
            # Select for operator recall subject to <=1% false alarms on valid first steps.
            stats=[]
            for threshold in np.arange(0,1.01,.05):
                def rate(kind):
                    return np.mean([r['margin']>threshold for r in rows if r['kind']==kind])
                stats.append(dict(threshold=threshold,false_positive=rate('reference'),recall=rate('operator')))
            cut=max((x for x in stats if x['false_positive']<=.01),key=lambda x:x['recall'])['threshold']
            write(DOC/'diagnosis_grid.csv',stats)
        for r in rows:
            r['vote']=int(r['arithmetic'] or r['margin']>0)
            r['cautious']=int(r['arithmetic'] or r['margin']>cut)
        for kind in ['reference','equivalent','operator','order','arithmetic']:
            subset=[r for r in rows if r['kind']==kind]
            summary.append(dict(split=split,kind=kind,n=len(subset),threshold=cut,
                    **{method:sum(r[method] for r in subset) for method in ['arithmetic','top1','vote','cautious']}))
        write(OUT/f'{split}_diagnosis.csv',rows)
    write(DOC/'diagnosis.csv',summary)
    print((DOC/'diagnosis.csv').read_text())
if __name__=='__main__':main()
