"""交互演示。只输出提示，标准答案及内部选项仅用于离线评测。"""
import argparse

import torch
from tutor.agents import Locator, NAMES, Reader, explain, prepare
from tutor.prepare import load
from tutor.scheduler import Session, model


def tutor(item,net):
    s=Session(item)
    with torch.no_grad():
        for _ in range(3):
            s.act(int(net(torch.tensor(s.state())).argmax()))
    return '调用顺序：'+' → '.join(NAMES[i] for i in s.actions)+'\n'+explain(item,s.used)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--question',default='45 is what percent of 180 ?')
    p.add_argument('--options',default='a ) 15 % , b ) 20 % , c ) 25 % , d ) 30 % , e ) 40 %')
    p.add_argument('--attempt',default='45 / 180 = 0.4')
    args=p.parse_args()
    bank=load()[0][:-6000]
    q=args.question
    hits=[next(cls(bank).lookup([q])) for cls in (Reader,Locator)]
    item=prepare(q,args.options,args.attempt,*hits)
    net=model()
    net.load_state_dict(torch.load('results/main_13.pt',map_location='cpu',weights_only=True))
    print(q)
    if args.attempt: print('学生试算：',args.attempt)
    print(tutor(item,net))
