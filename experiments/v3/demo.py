"""Use saved model heads for new text, with no reference program or label."""
import argparse
import numpy as np
import torch

from tutor.agents import Reader, explain
from tutor.prepare import raw
from tutor.routing import route
from experiments.v3.agents import make
from experiments.v3.config import CACHE, KINDS, OUT
from experiments.v3.diagnosis import feedback
from experiments.v3.encode import encode
from experiments.v3.neural import SEEDS, SolverNet, predictions, transform
from experiments.v3.policy import net_for


def infer(bank,texts,device):
    meta=torch.load(OUT/'metadata.pt',weights_only=True,map_location='cpu')
    fs,cs=meta['fs'],meta['cs']
    nets=[]
    for seed in SEEDS:
        net=SolverNet(len(fs),len(cs))
        net.load_state_dict(torch.load(OUT/f'neural_{seed}.pt',weights_only=True,map_location='cpu'))
        nets.append(net.to(device).eval())
    bankx=np.load(CACHE/'features.npy',mmap_mode='r')[:len(bank)]
    x=np.concatenate([bankx,encode(texts,device)])
    x=transform(torch.from_numpy(x),meta['mean'],meta['std'])
    p=predictions(bank,x.to(device),nets)
    return fs,cs,{k:v.cpu().numpy() for k,v in p.items()}

def tutor(q,opts,attempt,method,seed,masked):
    bank=raw()[0]
    fs,cs,p=infer(bank,[q],'cuda' if torch.cuda.is_available() else 'cpu')
    pred={k:v[0] for k,v in p.items()}
    lex=next(Reader(bank).lookup([q],48))
    item,cand=make(q,opts,attempt,bank,fs,cs,lex,pred)
    item.update(id=0,gold=None)
    record=route([item],net_for('new',method,seed),'mask' if masked else 'plain')[0]
    used=list(map(int,record['used']))
    if 3 in used:
        item['advice']=feedback(attempt,item['nums'],cand['neural'][0][1])[0]
    print(' → '.join(record['route'].split('→')))
    if 1 in used: print('参考题类｜'+item['category'])
    print(explain(item,used))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=KINDS,default='dueling')
    parser.add_argument('--seed',type=int,default=13)
    parser.add_argument('--raw',action='store_true')
    parser.add_argument('--question',default='45 is what percent of 180 ?')
    parser.add_argument('--options',default='a ) 15 % , b ) 20 % , c ) 25 % , d ) 30 % , e ) 40 %')
    parser.add_argument('--attempt',default='45 * 180 = 8100')
    args=parser.parse_args()
    torch.set_num_threads(4)
    print(args.question,args.attempt,sep='\n')
    tutor(args.question,args.options,args.attempt,args.method,args.seed,not args.raw)
