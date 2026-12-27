"""Replay one cached MathQA decision as hints, without displaying the option or model draft."""
import argparse,copy,json
import numpy as np
import torch

from tutor.agents import explain, options
from tutor.prepare import raw
from tutor.records import read
from tutor.routing import route
from tutor.scheduler import rows
from experiments.common import SEEDS
from experiments.v3.config import CACHE
from experiments.v3.neural import labels
from experiments.v3.policy import net_for
from experiments.v6.config import DOC
from experiments.v6.diagnosis import hint
from experiments.v6.episodes import dataset
from experiments.v6.light import proposals
from experiments.v6.train import config, episode, greedy, load_net


def prepare_hints(row,used,opts,fs,program_ids,probs,final_letter,threshold):
    item=copy.deepcopy(row)
    m=(0 in used)+2*(1 in used)-1
    assert 0<=m<=2 and 2 in used
    answer=item['answers'][m]
    programs=[fs[k] for k in program_ids]
    addition=''
    if not answer['pred']:
        _,_,near=proposals(item['nums'],options(opts),programs[:8],probs[:8])
        if near and near[0]==final_letter:
            answer['steps']=near[3]
            addition='请检查题目要求的精度和单位。这个候选列式只能近似匹配一个选项。'
    elif answer['pred']!=final_letter:
        # Never keep a competing formula's steps after the solver switches its choice.
        answer['steps']=[]
        addition='两种解法的判断有分歧。建议先核对单位和每个数字对应的条件。'
    if 3 in used:
        item['advice']=hint(item['attempt'],item['nums'],programs,probs,threshold)
    return explain(item,used)+('\n'+addition if addition else '')

def demo(i,k):
    torch.set_num_threads(1)
    a=dataset('test')
    assert a['ids'][i]==i
    name=json.loads((DOC/'selected.json').read_text())['model']
    e=episode(a,k,config(name))
    p,tokens,more,choose=e.apply(greedy(load_net(name,k,e),e))
    data=rows('testv3')
    rec=route(data,net_for('new','dueling',k),'mask')[i]
    bank,tr,dev,test=raw()
    fs=labels(bank)[0]
    offset=len(tr)+len(dev)+i
    q=test[i]
    threshold=float(read(DOC/'diagnosis.csv')[0]['threshold'])
    with np.load(CACHE/'predictions.npz') as z:
        text=prepare_hints(data[i],list(map(int,rec['used'])),q['options'],fs,
                z['formula'][offset],z['conf'][offset],' abcde'[p[i]],threshold)
    print('MathQA 题号',i,' / 离线回放 /',rec['route'])
    print('轻量解法可靠性估计',round(e.rel[i],3) if e.has[i] else '未匹配')
    print('Qwen 生成 token 数',tokens[i],'  继续生成',bool(more[i]),'  采用 Qwen 判断',bool(choose[i]))
    print(q['Problem'])
    if data[i]['attempt']:print('模拟试算',data[i]['attempt'])
    print(text)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--id',type=int,default=0)
    ap.add_argument('--seed',type=int,choices=SEEDS,default=13)
    args=ap.parse_args()
    if not 0<=args.id<2985:ap.error('id should be in [0,2984]')
    demo(args.id,args.seed)
