"""三次调用预算下的有限时域环境及 PyTorch DQN。"""
import json
import numpy as np
import torch
from torch import nn

from tutor.agents import NAMES


CONFIG={'main':(2048,100),'small':(256,100),'large':(8192,100),'fast':(2048,20),'slow':(2048,500)}
SEEDS=(13,42,87)
def rows(split):
    with open('data/'+split+'.jsonl') as f:
        return [json.loads(line) for line in f]

class Session:
    def __init__(self,x):
        self.x=x
        self.used=[]
        self.actions=[]
        self.bad=0
        self.pred=''
        self.steps=[]
        self.initial=[float(x['topic']==i) for i in range(6)]+[x['diff']/2,float(bool(x['attempt']))]

    def state(self):
        return self.initial+[float(i in self.used) for i in range(4)]+[
            self.x['sim'][i] if i in self.used else 0. for i in (0,1)]+[len(self.actions)/3]

    def friendly(self):
        # 结构完整度：准备提示、分步内容及按需诊断。不能衡量真实教学效果。
        has_steps=float(bool(self.steps))
        prep=(.2*(0 in self.used)+.3*(1 in self.used))
        if self.x['attempt']:
            return .2*int(0 in self.used or 1 in self.used) + .3*has_steps + .5*(3 in self.used)
        return prep+.5*has_steps

    def act(self,a,train=False):
        x=self.x
        self.actions.append(a)
        prep=int(0 in self.used)+2*int(1 in self.used)
        invalid=(a in self.used or (a in (0,1) and 2 in self.used)
                 or (a==2 and not prep) or (a==3 and not x['attempt']))
        if invalid:
            self.bad+=1
        else:
            self.used.append(a)
            if a==2:
                answer=x['answers'][prep-1]
                self.pred=answer['pred']
                self.steps=answer['steps']
        done=len(self.actions)==3
        reward=-.3*int(invalid)
        if done and train:
            reward+=float(self.pred==x['gold'])+.6*self.friendly()
        return reward,done

    def record(self):
        return dict(id=self.x['id'],pred=self.pred,gold=self.x['gold'],ok=int(self.pred==self.x['gold']),
                    friendly=round(self.friendly(),4),bad=self.bad,need=int(bool(self.x['attempt'])),
                    diagnosed=int(3 in self.used),route='→'.join(NAMES[i] for i in self.actions),
                    used=''.join(map(str,self.used)),topic=self.x['topic'],diff=self.x['diff'])

class DuelingQ(nn.Module):
    """Shared trunk, separate state-value and centered advantage heads."""
    def __init__(self, trunk, width, outputs):
        super().__init__()
        self.trunk=trunk
        self.value=nn.Linear(width,1)
        self.advantage=nn.Linear(width,outputs)

    def forward(self,x):
        z=self.trunk(x)
        a=self.advantage(z)
        return self.value(z)+a-a.mean(dim=-1,keepdim=True)


@torch.no_grad()
def bootstrap(net,tgt,states,double):
    values=tgt(states)
    if double:
        action=net(states).argmax(1,keepdim=True)
        return values.gather(1,action).squeeze(1)
    return values.amax(1)


def model(hidden=(64,64), outputs=4, dueling=False):
    layers = []
    size = 15
    for width in hidden:
        layers.extend([nn.Linear(size,width),nn.ReLU()])
        size = width
    if dueling: return DuelingQ(nn.Sequential(*layers),size,outputs)
    return nn.Sequential(*layers,nn.Linear(size,outputs))

def train(data,seed,capacity,period,hidden=(64,64),lr=.001,*,double=False,dueling=False):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    draw=np.random.default_rng(seed+1000)
    net,tgt=model(hidden,dueling=dueling),model(hidden,dueling=dueling)
    tgt.load_state_dict(net.state_dict())
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    memory=np.empty((capacity,33),np.float32)
    logs=[]
    n=updates=0
    total=acc=loss_sum=0.
    for j,idx in enumerate(np.concatenate([rng.permutation(len(data)) for _ in range(2)]),1):
        s=Session(data[idx])
        eps=max(.05,1-.95*j/9000)
        for _ in range(3):
            obs=s.state()
            random_a=int(rng.integers(4))
            if rng.random()<eps: a=random_a
            else:
                with torch.no_grad(): a=int(net(torch.tensor(obs)).argmax())
            reward,done=s.act(a,train=True)
            total+=reward
            memory[n%capacity]=obs+[a,reward,float(done)]+s.state()
            n+=1
            if n>=256 and n%4==0:
                batch=torch.from_numpy(memory[draw.integers(min(n,capacity),size=64)])
                q=net(batch[:,:15]).gather(1,batch[:,15:16].long()).squeeze(1)
                with torch.no_grad():
                    y=batch[:,16]+.95*(1-batch[:,17])*bootstrap(net,tgt,batch[:,18:],double)
                loss=nn.functional.smooth_l1_loss(q,y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),5.)
                opt.step()
                updates+=1
                loss_sum+=loss.item()
                if updates%period==0: tgt.load_state_dict(net.state_dict())
        acc+=s.pred==s.x['gold']
        if j%300==0:
            logs.append(dict(episode=j,reward=total/300,accuracy=acc/300,loss=loss_sum/(162 if j==300 else 225),epsilon=eps))
            total=acc=loss_sum=0.
    return net,logs

@torch.no_grad()
def evaluate(data,net=None,first=0):
    sessions=[Session(x) for x in data]
    for t in range(3):
        if net is None:
            actions=[([first,2,3] if s.x['attempt'] else [0,1,2])[t] for s in sessions]
        else:
            actions=net(torch.tensor([s.state() for s in sessions])).argmax(1).tolist()
        for s,a in zip(sessions,actions): s.act(a)
    return [s.record() for s in sessions]
