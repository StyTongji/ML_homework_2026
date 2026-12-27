"""索引只含训练题。预计算各动作的确定性结果，调度器只能看到已经调用的角色返回的信息。"""
from pathlib import Path
import hashlib,json,zipfile,urllib.request,random

from tutor.agents import Locator, Reader, features, prepare


DATA=Path('data/MathQA.zip')
SHA='7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a'
def load():
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        urllib.request.urlretrieve('https://math-qa.github.io/math-QA/data/MathQA.zip', DATA)
    if hashlib.sha256(DATA.read_bytes()).hexdigest()!=SHA:
        raise ValueError('请核对 MathQA.zip 数据版本')
    with zipfile.ZipFile(DATA) as z:
        return [json.loads(z.read(s+'.json')) for s in ('train','dev','test')]

def raw():
    train,dev,test=load()
    return train[:-6000],train[-6000:],dev,test


def simulate(q,rng):
    nums=features(q)[0]
    if len(nums)<2 or rng.random()>=.5: return ''
    a,b=nums[:2]
    op=rng.choice(['+','-','*'])
    c={'+':a+b,'-':a-b,'*':a*b}[op]
    if rng.random()<.75: c+=rng.choice([-1,1])
    return f'{a} {op} {b} = {c}'

if __name__=='__main__':
    train,dev,test=load()
    bank=train[:-6000]
    reader,locator=Reader(bank),Locator(bank)
    seen=set(' '.join(x['Problem'].lower().split()) for x in bank)
    for split,rows in [('train',train[-6000:]),('dev',dev),('test',test)]:
        qs=[r['Problem'] for r in rows]
        rng=random.Random(2026)
        with open('data/'+split+'.jsonl','w') as out:
            for i,(r,l,k) in enumerate(zip(rows,reader.lookup(qs),locator.lookup(qs))):
                q=qs[i]
                key=' '.join(q.lower().split())
                assert key not in seen
                seen.add(key)
                item=prepare(q,r['options'],simulate(q,rng),l,k)
                item.update(id=i,gold=r['correct'])
                print(json.dumps(item,ensure_ascii=False),file=out)
        print(split,len(rows),'done',flush=True)
