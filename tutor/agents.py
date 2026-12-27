"""四个可独立调用的教学角色。推理入口不接受标准答案或当前题的标注公式。"""
import math
import re
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix

NAMES = ('读题', '定位', '解题', '诊断')
TOPICS = ('百分比', '几何', '行程', '概率', '平均数', '一般运算')
KEYS = ('percent|profit|discount|interest|loss|%', 'circle|radius|area|volume|square|rectangle|triangle|perimeter',
        'speed|train|km|hour|distance|miles|mph', 'probability|random|chance|dice|ways', 'average|mean')
CUES = ('区分原来的量和变化后的量，先圈出百分比的基数。','画出图形，标出已知边长，区分长度、面积和体积。',
        '列出路程、时间和速度，先把时间单位统一。','先列出全部可能情况，再数满足条件的情况，注意是否放回。',
        '用总量和份数表示平均数，人数变化时两项都要更新。','标出所求量，再检查每个已知数对应的单位。')
NUMBER = re.compile(r'\d+(?:\.\d+)?')
def clean(s):
    return re.sub(r'(?<=\d),(?=\d{3}\b)', '', s.lower())

def features(q):
    s = clean(q)
    nums = list(map(float, NUMBER.findall(s)))
    topic = next((i for i,k in enumerate(KEYS) if re.search(r'\b('+k+r')\b',s) or (i==0 and '%' in s)),5)
    difficulty = int(len(nums)>=3) + int(len(s.split())>=35)
    return nums, topic, difficulty

def tokens(q, structural):
    words = re.findall(r'[a-z]+|@|[%/+=]',NUMBER.sub(' @ ',clean(q)))
    if structural:
        return [a+'_'+b for a,b in zip(['^']+words, words+['$'])]
    return [w for w in words if w not in 'a the in of to and is what how an that for if it at on from be are was by @'.split()]

class Index:
    """用训练题建 TF-IDF 索引，读题看相邻词及数位，定位看内容词。"""
    def __init__(self, bank, structural):
        self.structural = structural
        self.bank = bank
        docs = [tokens(x['Problem'],structural) for x in bank]
        df = Counter(t for d in docs for t in set(d))
        self.vocab = {w:(i,math.log((len(docs)+1)/(n+1))+1) for i,(w,n) in enumerate(df.items())}
        self.mat = self.matrix(docs).T.tocsr()

    def matrix(self, docs):
        data, col, ind = [], [], [0]
        for doc in docs:
            start = len(data)
            for w,n in Counter(doc).items():
                if w in self.vocab:
                    i,idf = self.vocab[w]
                    col.append(i)
                    data.append((1+math.log(n))*idf)
            norm = math.sqrt(sum(v*v for v in data[start:])) or 1.
            for j in range(start,len(data)):
                data[j] /= norm
            ind.append(len(data))
        return csr_matrix((data,col,ind),shape=(len(docs),len(self.vocab)),dtype=np.float32)

    def lookup(self, questions, k=6):
        for start in range(0,len(questions),96):
            mat = self.matrix([tokens(s,self.structural) for s in questions[start:start+96]])
            scores = (mat @ self.mat).toarray()
            for row in scores:
                idx = np.argpartition(-row,k-1)[:k]
                yield [(float(row[j]),self.bank[j]['linear_formula'],int(j)) for j in sorted(idx,key=lambda i:(-row[i],i)) if row[j]>0]

class Reader(Index):
    def __init__(self, bank):
        super().__init__(bank, True)

class Locator(Index):
    def __init__(self, bank):
        super().__init__(bank, False)

def integer(x):
    if x != int(x) or not 0<=x<=150:
        raise ValueError
    return int(x)

OPS = dict(add=lambda a,b:a+b, subtract=lambda a,b:a-b, multiply=lambda a,b:a*b,
           divide=lambda a,b:a/b, inverse=lambda a:1/a, power=math.pow,
           sqrt=math.sqrt, negate=lambda a:-a, floor=math.floor, reminder=lambda a,b:a%b,
           choose=lambda a,b:math.comb(integer(a),integer(b)), factorial=lambda a:math.factorial(integer(a)),
           lcm=lambda a,b:math.lcm(integer(a),integer(b)), gcd=lambda a,b:math.gcd(integer(a),integer(b)),
           speed=lambda a,b:a/b, square_area=lambda a:a*a, circle_area=lambda a:math.pi*a*a,
           rectangle_area=lambda a,b:a*b, rectangle_perimeter=lambda a,b:2*(a+b),
           triangle_area=lambda a,b:a*b/2, volume_cube=lambda a:a**3, square_perimeter=lambda a:4*a,
           circumface=lambda a:2*math.pi*a, volume_cylinder=lambda r,h:math.pi*r*r*h,
           volume_rectangular_prism=lambda a,b,c:a*b*c, max=max, min=min,
           negate_prob=lambda a:1-a)
SYMBOL = dict(add='+', subtract='−', multiply='×', divide='÷', power='^', reminder='mod')
LABEL = dict(sqrt='开平方',inverse='取倒数',choose='求组合数',factorial='求阶乘',speed='求速度',
             circle_area='求圆面积',rectangle_area='求矩形面积',square_area='求正方形面积',floor='向下取整',
             lcm='求最小公倍数',gcd='求最大公约数',negate='取相反数',circumface='求圆周长')
def execute(formula, nums):
    values,steps = [],[]
    def resolve(a):
        if re.fullmatch(r'n\d+',a): return nums[int(a[1:])]
        if re.fullmatch(r'#\d+',a): return values[int(a[1:])]
        if a=='const_pi': return math.pi
        if a.startswith('const_'): return float(a[6:].replace('_','.'))
        raise ValueError
    for term in formula.lower().strip('| ').split('|'):
        op,rest = term.strip().split('(')
        args = [resolve(x.strip()) for x in rest.rstrip(')').split(',')]
        val = float(OPS[op](*args))
        if not math.isfinite(val) or abs(val)>1e12: raise ValueError
        values.append(val)
        expr = (' '+SYMBOL[op]+' ').join(f'{x:.12g}' for x in args) if op in SYMBOL else LABEL.get(op,op)+'('+', '.join(f'{x:.12g}' for x in args)+')'
        steps.append(expr)
    return values[-1],steps

def options(s):
    # 外层选项必须按 a–e 排列。部分记录在外层之后又写了一次标签。
    labeled = re.findall(r'(?:^|,)\s*([a-e])\s*\)\s*(?:[a-e]\s*\)\s*)?(.+?)(?=,\s*[a-e]\s*\)|$)',clean(s).strip())
    if ''.join(k for k,_ in labeled) != 'abcde': return {}
    parts = [re.sub(r'^([+-])\s+', r'\1',p.strip()) for _,p in labeled]
    out = {}
    for letter,p in zip('abcde',parts):
        m=re.fullmatch(r'[^0-9+\-]*([+\-]?\d+(?:\.\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?[^0-9]*',p)
        if m and float(m[2] or 1):
            out[letter]=float(m[1])/float(m[2] or 1)
    return out

class Solver:
    @staticmethod
    def solve(nums, choices, candidates):
        # 两个索引命中相同公式时，只执行一次。若没有唯一匹配则继续或弃答。
        seen=set()
        for score,f,source in sorted(candidates,key=lambda x:-x[0]):
            if f in seen: continue
            seen.add(f)
            try: value,steps=execute(f,nums)
            except (ValueError,TypeError,ArithmeticError,KeyError,IndexError): continue
            hits=[k for k,v in choices.items() if math.isclose(v,value,rel_tol=0.002,abs_tol=0.0001)]
            if len(hits)==1:
                return dict(pred=hits[0],steps=steps,source=source,score=score)
        return dict(pred='',steps=[],source=-1,score=0.)

class Doctor:
    @staticmethod
    def check(attempt):
        if not attempt: return ''
        m=re.fullmatch(r'\s*(-?[\d.]+)\s*([+*/×÷−-])\s*(-?[\d.]+)\s*=\s*(-?[\d.]+)\s*',attempt)
        if not m: return '请把有疑问的一步写成 a 运算符 b = c。'
        op={'+':'add','-':'subtract','−':'subtract','*':'multiply','×':'multiply','/':'divide','÷':'divide'}[m[2]]
        try:
            a,b,c=map(float,(m[1],m[3],m[4]))
            ok=math.isclose(OPS[op](a,b),c,rel_tol=1e-6,abs_tol=1e-8)
        except ZeroDivisionError: return '除数为零，请检查分母的含义。'
        except ValueError: return '请检查数字格式。'
        if ok: return '这一步算术成立。请再核对列式所用的数量关系。'
        return '这一步的'+dict(add='加法有误，检查进位。',subtract='减法有误，检查借位和相减顺序。',multiply='乘法有误，检查部分积和小数点。',divide='除法有误，试用商乘除数验算。')[op]

def prepare(q,opts,attempt,left,right):
    nums,t,d=features(q)
    choices=options(opts)
    return dict(topic=t,diff=d,attempt=attempt,nums=nums,sim=[lst[0][0] if lst else 0 for lst in (left,right)],
                answers=[Solver.solve(nums,choices,c) for c in (left,right,left+right)],
                advice=Doctor.check(attempt))

def explain(item,route):
    lines=[]
    for action in route:
        if action==0:
            lines.append('读题｜按出现顺序整理数值：'+'、'.join(f'{x:.12g}' for x in item['nums'])+'。请给每个数标注单位和含义。')
        if action==1:
            lines.append('定位｜'+TOPICS[item['topic']]+'。'+CUES[item['topic']])
        if action==2:
            mask=int(0 in route)+2*int(1 in route)
            steps=item['answers'][mask-1]['steps']
            if steps:
                lines.append('分步提示｜以下是相似题给出的候选思路，请先核对条件。')
                for j,step in enumerate(steps):
                    expr = ('先算 ' if j==0 else '再算 ')+step
                    lines.append(f'  {j+1}. '+expr+('，自己完成运算并核对单位。' if j==len(steps)-1 else '，记下中间量。'))
            else: lines.append('分步提示｜没有找到可靠的选项匹配。先写出所求量与已知量的等式，再逐项代入。')
        if action==3: lines.append('诊断｜'+item['advice'])
    return '\n'.join(lines)
