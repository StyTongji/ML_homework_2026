"""Out-of-domain numeric solving and controlled, synthetic one-step feedback checks."""
import hashlib,json,math,urllib.request
from pathlib import Path
from collections import Counter
from statistics import mean
from agents import Doctor,Reader,Locator,execute,features,NUMBER,clean
from prepare import load
from compare_v2 import write
from scale import save,OUT

URL='https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json'
SHA='5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e'

def numeric(nums,hits):
    """No options or reference equation. Return the first executable numeric result."""
    for _,formula,src in sorted(hits,key=lambda t:-t[0]):
        try: return execute(formula,nums)[0],src
        except (ArithmeticError,ValueError,IndexError,TypeError,KeyError): continue
    return None,-1

def external():
    bank=load()[0][:-6000]
    p=Path('data/SVAMP.json')
    if not p.exists(): urllib.request.urlretrieve(URL,p)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA: raise ValueError("SVAMP version mismatch")
    data=json.loads(p.read_bytes())
    assert len(data)==len({x['ID'] for x in data})==1000
    reader,locator=Reader(bank),Locator(bank)
    raw,summary=[],[]
    for field in ('full','body_numbers','body'):
        qs=[]
        for x in data:
            tail={'full':x['Question'],'body_numbers':' '.join(NUMBER.findall(clean(x['Question']))),'body':''}[field]
            qs.append((x['Body']+' '+tail).strip())
        for x,q,l,r in zip(data,qs,reader.lookup(qs),locator.lookup(qs),strict=True):
            nums=features(q)[0]
            for label,hits in [('read',l),('loc',r),('both',l+r)]:
                v,src=numeric(nums,hits)
                ok=v is not None and math.isclose(v,x['Answer'],rel_tol=1e-6,abs_tol=1e-6)
                raw.append(dict(id=x['ID'],kind=x['Type'],input=field,route=label,pred=v,source=src,ok=int(ok)))
    save('svamp_detail',raw)
    for field in ('full','body_numbers','body'):
        for label in ('read','loc','both'):
            b=[r for r in raw if r['input']==field and r['route']==label]
            ref=[r for r in raw if r['input']=='full' and r['route']==label]
            assert all(a['id']==z['id'] for a,z in zip(b,ref,strict=True))
            summary.append(dict(input=field,route=label,n=len(b),correct=sum(r['ok'] for r in b),
                                coverage_pct=100*mean(r['pred'] is not None for r in b),
                                accuracy_pct=100*mean(r['ok'] for r in b),
                                full_only=sum(a['ok']>z['ok'] for a,z in zip(ref,b)),
                                variant_only=sum(a['ok']<z['ok'] for a,z in zip(ref,b))))
    write('svamp',summary)

def feedback():
    # Each task explicitly asks for a single operation. Replace its operator while
    # keeping arithmetic internally valid to distinguish meaning from arithmetic.
    summary=[]
    ops={'+':lambda a,b:a+b,'-':lambda a,b:a-b,'*':lambda a,b:a*b,'/':lambda a,b:a/b}
    for op,other in zip(ops,['-','+','/','*']):
        counts=Counter()
        for u in range(3,13):
            for b in range(2,12):
                a=u*b
                c=ops[op](a,b)
                alt=ops[other](a,b)
                assert c!=alt
                counts['accepted_correct']+=int('成立' in Doctor.check(f'{a}{op}{b}={c}'))
                counts['flagged_arithmetic']+=int('有误' in Doctor.check(f'{a}{op}{b}={c+1}'))
                counts['flagged_wrong_operator']+=int('有误' in Doctor.check(f'{a}{other}{b}={alt}'))
        summary.append(dict(requested=op,substitute=other,n_each=100,**counts))
    write('feedback',summary)

def audit():
    """Post-hoc checks for low numeric transfer, no answer supplied to retrieval."""
    import re
    from agents import options
    train,_,test=load()
    bank=train[:-6000]
    sv=json.loads(Path('data/SVAMP.json').read_bytes())
    qs=[x['Body']+' '+x['Question'] for x in sv]
    cases=[('SVAMP',qs,[x['Answer'] for x in sv])]
    numeric_test=[(q['Problem'],options(q['options'])[q['correct']]) for q in test if q['correct'] in options(q['options'])]
    cases.append(('MathQA_numeric_subset',*zip(*numeric_test)))
    results=[]
    for restrict in (False,True):
        pool=[x for x in bank if re.fullmatch(r'(add|subtract|multiply|divide)\(n\d+,n\d+\)\|?',x['linear_formula'].strip())] if restrict else bank
        reader,locator=Reader(pool),Locator(pool)
        for dataset,questions,answers in cases:
            first=any_hit=diff=0
            for q,ans,l,r in zip(questions,answers,reader.lookup(questions),locator.lookup(questions),strict=True):
                nums=features(q)[0]
                vs=[numeric(nums,[hit])[0] for hit in sorted(l+r,key=lambda z:-z[0])]
                ok=[math.isclose(v,ans,rel_tol=1e-6,abs_tol=1e-6) for v in vs if v is not None]
                first+=bool(ok and ok[0])
                any_hit+=any(ok)
                diff+=len(nums)>=2 and math.isclose(abs(nums[0]-nums[1]),ans,rel_tol=1e-6,abs_tol=1e-6)
            results.append(dict(dataset=dataset,n=len(answers),bank=len(pool),first_correct=first,
                                oracle_any_correct=any_hit,abs_difference=diff))
    write('numeric_audit',results)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    feedback()
    external()
    audit()
