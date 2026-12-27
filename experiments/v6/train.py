"""Train a small, masked solver controller from cached legal transitions (CPU)."""
import os,time,copy
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import torch
from torch import nn

from tutor.records import write
from tutor.scheduler import DuelingQ
from experiments.common import SEEDS
from experiments.v6.config import DOC, OUT
from experiments.v6.episodes import SolverEpisode, dataset


# One factor at a time against Double + Dueling. Prespecified, no test selection.
BASE=dict(double=True,dueling=True,cost=.10,capacity=2048,period=100,width=64,
          blind=False,original=False,extend=True,lr=.001,ema=0.)
VARIANTS={
    'main':{},'dqn':dict(double=False,dueling=False),'double':dict(dueling=False),
    'dueling':dict(double=False),'small_pool':dict(capacity=256),'large_pool':dict(capacity=8192),
    'fast_sync':dict(period=20),'slow_sync':dict(period=500),'wide':dict(width=128),
    'no_cost':dict(cost=0.),'cost05':dict(cost=.05),'cost20':dict(cost=.20),
    'cost40':dict(cost=.40),'cost80':dict(cost=.80),
    'blind':dict(blind=True),'no_round':dict(original=True),'short':dict(extend=False),
    # Additional stability checks after high call-rate variation in training.
    'low_lr':dict(lr=.0003),'ema':dict(ema=.995),'stable':dict(ema=.995,capacity=8192),
    'stable_low':dict(ema=.995,capacity=8192,lr=.0003)}
EPOCHS=2
def config(name):
    return {**BASE,**VARIANTS[name]}

def episode(data,seed,cfg):
    return SolverEpisode(data,seed,original=cfg['original'],blind=cfg['blind'],extend=cfg['extend'])

def controller(dim,cfg):
    width=cfg['width']
    torso=nn.Sequential(nn.Linear(dim,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU())
    if cfg['dueling']:return DuelingQ(torso,width,3)
    return nn.Sequential(torso,nn.Linear(width,3))

@torch.no_grad()
def greedy(net,env):
    obs=torch.from_numpy(env.observations)
    legal=torch.from_numpy(env.valid)
    return net(obs).masked_fill(~legal,-torch.inf).argmax(-1).numpy()

def replay(env,cfg,seed):
    """Shuffle feasible transitions into a FIFO buffer, one update per four transitions."""
    rng=np.random.default_rng(seed)
    draw=np.random.default_rng(seed+1000)
    torch.manual_seed(seed)
    dim=env.observations.shape[-1]
    net,target=controller(dim,cfg),controller(dim,cfg)
    target.load_state_dict(net.state_dict())
    averaged=copy.deepcopy(net).requires_grad_(False) if cfg['ema'] else net
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'])
    obs=torch.from_numpy(env.observations.reshape(-1,dim))
    legal=torch.from_numpy(env.valid.reshape(-1,3))
    state,action,reward,terminal,future=map(torch.as_tensor,env.transitions(cfg['cost']))
    reward=reward.float()
    horizon=len(state)
    pool=np.empty(cfg['capacity'],dtype=np.int64)
    trace=[]
    loss_sum=steps=0
    order=np.concatenate([rng.permutation(horizon) for _ in range(EPOCHS)])
    for end in range(4,len(order)+1,4):
        pos=(end-4)%len(pool)
        pool[pos:pos+4]=order[end-4:end]
        if end<256:continue
        ix=torch.from_numpy(pool[draw.integers(min(end,len(pool)),size=64)])
        s=state[ix]
        t=future[ix]
        q=net(obs[s]).gather(1,action[ix,None]).squeeze(1)
        with torch.no_grad():
            qt=target(obs[t]).masked_fill(~legal[t],-torch.inf)
            if cfg['double']:
                best=net(obs[t]).masked_fill(~legal[t],-torch.inf).argmax(1,keepdim=True)
                value=qt.gather(1,best).squeeze(1)
            else:value=qt.amax(1)
            # Episodic, at most three decisions, no preference for early action except cost.
            y=reward[ix]+(~terminal[ix])*value
        loss=nn.functional.smooth_l1_loss(q,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        if cfg['ema']:
            with torch.no_grad():
                for avg,w in zip(averaged.parameters(),net.parameters()):
                    avg.lerp_(w,1-cfg['ema'])
        loss_sum+=loss.item()
        steps+=1
        if steps%cfg['period']==0:target.load_state_dict(net.state_dict())
        if steps%200==0 or end+4>len(order):
            pred,tok,_,_=env.apply(greedy(averaged,env))
            ok=(pred==env.data['gold']).mean()
            count=steps-(trace[-1]['update'] if trace else 0)
            trace.append(dict(update=steps,loss=loss_sum/count,train_acc=ok*100,token_mean=tok.mean(),
                              call_pct=100*(tok>0).mean(),train_utility=ok-cfg['cost']*tok.mean()/512))
            loss_sum=0.
    return averaged.eval(),trace

@lru_cache(maxsize=1)
def training():
    return dataset('train')

def fit(job):
    torch.set_num_threads(1)
    name,seed=job
    cfg=config(name)
    start=time.monotonic()
    env=episode(training(),seed,cfg)
    model,trace=replay(env,cfg,seed)
    tag=f'{name}_{seed}'
    torch.save(model.state_dict(),OUT/(tag+'.pt'))
    write(OUT/(tag+'_curve.csv'),trace)
    print(tag,len(trace),round(time.monotonic()-start,2),flush=True)
    return dict(model=name,seed=seed,**cfg,parameters=sum(p.numel() for p in model.parameters()),
                transitions=len(env.transitions(cfg['cost'])[0]),updates=trace[-1]['update'],seconds=time.monotonic()-start)

def load_net(name,seed,env):
    net=controller(env.observations.shape[-1],config(name))
    net.load_state_dict(torch.load(OUT/f'{name}_{seed}.pt',weights_only=True,map_location='cpu'))
    return net.eval()

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS',5))) as pool:
        jobs=[(k,s) for k in VARIANTS for s in SEEDS]
        write(DOC/'training.csv',list(pool.map(fit,jobs)))
