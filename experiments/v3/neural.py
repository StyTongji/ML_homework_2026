"""Learn text -> program and knowledge category. Labels only from the 23,837 bank."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tutor.prepare import raw
from experiments.v3.config import CACHE, OUT


SEEDS=(13,42,87)
class SolverNet(nn.Module):
    def __init__(self,n,c):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(768,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.15))
        self.program=nn.Linear(512,n)
        self.topic=nn.Linear(512,c)

    def forward(self,x):
        h=self.trunk(x)
        return self.program(h),self.topic(h)

def labels(bank):
    fs=list(dict.fromkeys(x['linear_formula'].strip('|') for x in bank))
    cs=sorted({x['category'] for x in bank})
    return fs,cs

def transform(x,mu,std):
    return ((x-mu)/std.clamp_min(1e-5)).clamp(-8,8)

@torch.no_grad()
def predictions(bank,x,models):
    n=len(bank)
    keys=F.normalize(x[:n])
    pp,cc,nnids,nnvals=[],[],[],[]
    for batch in x[n:].split(256):
        scores=F.normalize(batch)@keys.T
        vals,ids=scores.topk(48,dim=1)
        nnids.append(ids)
        nnvals.append(vals)
        logits=[m(batch) for m in models]
        pp.append(torch.stack([p for p,c in logits]).mean(0))
        cc.append(torch.stack([c for p,c in logits]).mean(0))
    probs=torch.cat(pp).softmax(1)
    vals,ids=probs.topk(24,dim=1)
    return dict(near=torch.cat(nnids),cos=torch.cat(nnvals),formula=ids,conf=vals,category=torch.cat(cc).softmax(1))

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    bank=raw()[0]
    fs,cs=labels(bank)
    n=len(bank)
    x=torch.from_numpy(np.load(CACHE/'features.npy')).to(device)
    std,mu=torch.std_mean(x[:n],dim=0)
    x=transform(x,mu,std)
    ix={f:i for i,f in enumerate(fs)}
    y=torch.tensor([ix[x['linear_formula'].strip('|')] for x in bank],device=device)
    z=torch.tensor([cs.index(x['category']) for x in bank],device=device)
    print(device,x.shape,len(fs),cs,flush=True)
    torch.save(dict(mean=mu.cpu(),std=std.cpu(),fs=fs,cs=cs),OUT/'metadata.pt')
    models=[]
    curves=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=SolverNet(len(fs),len(cs)).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
        anneal=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=18)
        for ep in range(18):
            sums=torch.zeros(3,device=device)
            for b in torch.randperm(n,device=device).split(256):
                p,c=net(x[b])
                loss=F.cross_entropy(p,y[b])+.3*F.cross_entropy(c,z[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sums+=torch.stack((loss.detach()*len(b),(p.argmax(1)==y[b]).sum(),(c.argmax(1)==z[b]).sum()))
            anneal.step()
            curves.append(dict(seed=seed,epoch=ep+1,**dict(zip(['loss','program_acc','category_acc'],(sums/n).tolist()))))
        print(curves[-1],flush=True)
        torch.save(net.state_dict(),OUT/f'neural_{seed}.pt')
        models.append(net.eval())
    (OUT/'fit.json').write_text(json.dumps(curves,indent=2))
    preds=predictions(bank,x,models)
    np.savez(CACHE/'predictions.npz',**{k:v.cpu().numpy() for k,v in preds.items()})

if __name__=='__main__':main()
