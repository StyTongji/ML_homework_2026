"""Apply action constraints or a cascade to the three-step tutor environment."""
import torch

from tutor.scheduler import Session, evaluate


def plans(need):
    return [[0,1,2],[0,2,3],[1,2,3]] if need else [[0,1,2]]


def route(data,net,mode):
    if mode=='cascade':
        ss=[Session(r) for r in data]
        logits=net(torch.tensor([s.state() for s in ss]))
        for s,(diag,reader) in zip(ss,logits.tolist()):
            idx=0 if not s.x['attempt'] or diag<=0 else (1 if reader>0 else 2)
            for a in plans(bool(s.x['attempt']))[idx]: s.act(a)
        return [s.record() for s in ss]
    if mode=='mask':
        # Restrict to prefixes that can still finish a three-call, valid plan with a solve.
        from itertools import permutations
        allowed={}
        for need in [False,True]:
            for seq in permutations(range(4),3):
                if 2 not in seq or (3 in seq and not need): continue
                if any(a<2 for a in seq[seq.index(2)+1:]): continue
                for i in range(3):
                    allowed.setdefault((need,seq[:i]),set()).add(seq[i])
        ss=[Session(r) for r in data]
        for _ in range(3):
            q=net(torch.tensor([s.state() for s in ss])).tolist()
            for s,values in zip(ss,q):
                choices=allowed[bool(s.x['attempt']),tuple(s.actions)]
                s.act(max(sorted(choices),key=values.__getitem__))
        return [s.record() for s in ss]
    return evaluate(data,net)
