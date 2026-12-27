"""Inspect a specific strategy without showing gold answers."""
import argparse

from tutor.agents import Locator, Reader, explain, prepare
from tutor.prepare import load
from experiments.common import SEEDS
from experiments.v2.evaluate import ALL, k12, policy, predict
from experiments.v2.expand import nested


def tutor(name, seed, question, choices, attempt):
    net=policy(name,seed)
    bank=load()[0][:-6000]
    channels=[]
    for cls in (Reader,Locator):
        index=cls(bank)
        hits=next(index.lookup([question]))
        if k12(name):
            hits=nested(hits,next(index.lookup([question],12)))
        channels.append(hits)
    x=prepare(question,choices,attempt,*channels)
    # Session.record needs fields for offline metrics. No target is available here.
    x.update(id=0,gold=None)
    record=predict(name,[x],net)[0]
    return record['route'],explain(x,list(map(int,record['used'])))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=ALL,default='mask12')
    parser.add_argument('--seed',type=int,choices=SEEDS,default=13)
    parser.add_argument('--question',default='45 is what percent of 180 ?')
    parser.add_argument('--options',default='a ) 15 % , b ) 20 % , c ) 25 % , d ) 30 % , e ) 40 %')
    parser.add_argument('--attempt',default='45 / 180 = 0.4')
    args=parser.parse_args()
    print(args.question,args.attempt,sep='\n')
    print(*tutor(args.method,args.seed,args.question,args.options,args.attempt),sep='\n')
