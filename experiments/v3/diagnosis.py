"""Post-routing feedback. Candidate-based warnings are hints, not proof of errors."""
import math,re
import numpy as np

from tutor.agents import Doctor, OPS, Solver, features, options
from tutor.prepare import raw
from tutor.records import write
from experiments.v3.config import CACHE, DOC, OUT
from experiments.v3.neural import labels


SIGNS={'add':'+','subtract':'-','multiply':'*','divide':'/'}

def first_step(formula,nums):
    m=re.fullmatch(r'(add|subtract|multiply|divide)\(n(\d+),n(\d+)\)',formula.split('|')[0].strip())
    if not m:return None
    try:
        a,b=nums[int(m[2])],nums[int(m[3])]
        return a,b,m[1],OPS[m[1]](a,b)
    except (ArithmeticError,IndexError): return None

def feedback(attempt,nums,formula):
    msg=Doctor.check(attempt)
    if '成立' not in msg:return msg,False
    m=re.fullmatch(r'\s*(-?[\d.]+)\s*([+*/×÷−-])\s*(-?[\d.]+)\s*=\s*(-?[\d.]+)\s*',attempt)
    ref=first_step(formula,nums)
    if not m or not ref:return msg,False
    a,b,op,_=ref
    u,v=float(m[1]),float(m[3])
    sign=m[2].translate(str.maketrans('×÷−','*/-'))
    if (u,v) not in ((a,b),(b,a)):return msg,False
    if sign!=SIGNS[op] or (sign in '/-' and (u,v)!=(a,b)):
        return '算术成立，但与候选解法的首步不同。请核对所求量、运算符和先后顺序，也可能存在其他解法。',True
    return msg,False

def main():
    bank,tr,dev,test=raw()
    fs,_=labels(bank)
    pred=np.load(CACHE/'predictions.npz')['formula'][len(tr)+len(dev):,0]
    cases=[]
    for i,(r,ix) in enumerate(zip(test,pred,strict=True)):
        # Annotation only defines the offline challenge and its reference truth.
        nums=features(r['Problem'])[0]
        f=r['linear_formula']
        ref=first_step(f,nums)
        if not ref: continue
        solved=Solver.solve(nums,options(r['options']),[(1.,f,0)])
        if solved['pred']!=r['correct']:continue
        a,b,op,c=ref
        if not all(t.is_integer() and 0<t<1e6 for t in [a,b,c]):continue
        alt={'add':'subtract','subtract':'add','multiply':'divide','divide':'multiply'}[op]
        val=OPS[alt](a,b)
        if math.isclose(val,c):continue
        for label,sign,v in [('reference',op,c),('operator',alt,val),('arithmetic',op,c+1)]:
            trial=f'{a:g} {SIGNS[sign]} {b:g} = {v:.12f}'
            original=Doctor.check(trial)
            msg,warn=feedback(trial,nums,fs[ix])
            cases.append(dict(id=i,kind=label,old=int('有误' in original),new=int(warn or '有误' in msg)))
    write(OUT/'feedback_rows.csv',cases)
    summary=[]
    for label in ['reference','operator','arithmetic']:
        sub=[r for r in cases if r['kind']==label]
        summary.append(dict(kind=label,n=len(sub),old_flags=sum(r['old'] for r in sub),
                            new_flags=sum(r['new'] for r in sub)))
    write(DOC/'feedback.csv',summary)
    print(summary)
if __name__=='__main__': main()
