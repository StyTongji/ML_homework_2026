"""Local mechanism controls, not the published LLM systems."""
import os,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from scheduler import Session,rows,model,evaluate
from scale import SEEDS,OUT,save

def ppo(data,seed,cost):
    """Clipped PPO with 3-step Monte Carlo returns, same 15 inputs and four actions as DQN."""
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    actor,critic=model(),model(outputs=1)
    params=list(actor.parameters())+list(critic.parameters())
    opt=torch.optim.Adam(params,lr=.001)
    logs=[]
    order=np.concatenate([rng.permutation(len(data)) for _ in range(2)])
    for step,batch in enumerate(order.reshape(-1,100)):
        sessions=[Session(data[i]) for i in batch]
        obs,actions,oldp,rewards=[],[],[],[]
        with torch.no_grad():
            for _ in range(3):
                x=torch.tensor([s.state() for s in sessions])
                dist=Categorical(logits=actor(x))
                a=dist.sample()
                obs.append(x)
                actions.append(a)
                oldp.append(dist.log_prob(a))
                rewards.append(torch.tensor([s.act(u,train=True)[0]-cost*(u<2)
                                             for s,u in zip(sessions,a.tolist())]))
            returns=[]
            g=0
            for reward in reversed(rewards):
                g=reward+.95*g
                returns.insert(0,g)
            x,a,prev,y=map(torch.cat,(obs,actions,oldp,returns))
            adv=y-critic(x).flatten()
            adv=(adv-adv.mean())/(adv.std()+1e-8)
        for _ in range(4):
            for ids in torch.randperm(len(x)).split(75):
                dist=Categorical(logits=actor(x[ids]))
                ratio=(dist.log_prob(a[ids])-prev[ids]).exp()
                pg=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                loss=pg+.5*((critic(x[ids]).flatten()-y[ids])**2).mean()-.01*dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params,.5)
                opt.step()
        logs.append(dict(episode=(step+1)*100,reward=sum(rewards).mean().item(),
                         accuracy=np.mean([s.pred==s.x['gold'] for s in sessions])))
    return actor,logs

def plans(need):
    return [[0,1,2],[0,2,3],[1,2,3]] if need else [[0,1,2]]

def cascade(data,seed):
    """Select collaboration mode then role. Full training feedback for all feasible plans."""
    torch.manual_seed(seed)
    net=model(outputs=2)
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    examples=[]
    for row in data:
        if not row['attempt']: continue
        utilities=[]
        for plan in plans(True):
            s=Session(row)
            utilities.append(sum(s.act(a,train=True)[0] for a in plan))
        examples.append((Session(row).state(),utilities))
    x,y=map(torch.tensor,zip(*examples))
    logs=[]
    for epoch in range(20):
        for ids in torch.randperm(len(x)).split(128):
            diag,reader=net(x[ids]).sigmoid().unbind(1)
            prob=torch.stack([1-diag,diag*reader,diag*(1-reader)],1)
            loss=-(prob*y[ids]).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        logs.append(dict(epoch=epoch+1,last_batch_loss=loss.item()))
    return net,logs

@torch.no_grad()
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

def fit(job):
    torch.set_num_threads(1)
    mode,seed=job
    tag=f'{mode}_{seed}'
    data=rows('train')
    start=time.perf_counter()
    if mode=='cascade': net,logs=cascade(data,seed)
    else: net,logs=ppo(data,seed,.1 if mode=='ppo_cost' else 0)
    elapsed=time.perf_counter()-start
    save(tag+'_curve',logs)
    torch.save(net.state_dict(),OUT/(tag+'.pt'))
    for part in ('dev','test'):
        save(tag+'_'+part,route(rows(part),net,mode))
    print(tag,round(elapsed,2),flush=True)
    return dict(method=mode,seed=seed,train_seconds=elapsed)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    jobs=[(m,s) for m in ['ppo','ppo_cost','cascade'] for s in SEEDS]
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS',5))) as pool:
        save('router_runs',list(pool.map(fit,jobs)))
