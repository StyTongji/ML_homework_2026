"""Join by prompt fingerprint and ID. Prepare observed information for each legal solver stage."""
import argparse
import numpy as np
import torch

from tutor.prepare import raw
from tutor.qwen.prompts import prompt
from tutor.qwen.runtime import load_tokenizer
from tutor.routing import route
from tutor.scheduler import evaluate, rows
from experiments.common import SEEDS
from experiments.v3.policy import net_for
from experiments.v6.cache import read
from experiments.v6.config import CAPS, OUT, selection


LETTERS=np.array(list('-abcde'))
def codes(values):
    return np.array([' abcde'.index(v or ' ') for v in values],dtype=np.int64)

def build(split,src,tok):
    idx=sorted(selection(split))
    ps={i:prompt(tok,src[i]['Problem'],src[i]['options']) for i in idx}
    gen=read(split,ps)
    assert set(gen)==set(idx), (split,len(gen),len(idx))
    data=rows(split+'v3')
    assert len(src)==len(data)
    selected=[data[i] for i in idx]
    assert all(x['id']==i and x['gold']==src[i]['correct'] for i,x in zip(idx,selected))
    a=dict(ids=np.array(idx),gold=codes([x['gold'] for x in selected]),
           lengths=np.array([gen[i]['length'] for i in idx]),eos=np.array([gen[i]['eos'] for i in idx]),
           prompt_len=np.array([len(ps[i]) for i in idx]),diff=np.array([x['diff'] for x in selected]),
           topic=np.array([x['topic'] for x in selected]),need=np.array([bool(x['attempt']) for x in selected]))
    assert (a['lengths']>0).all() and (a['lengths']<=max(CAPS)).all()
    assert (a['eos']|(a['lengths']==max(CAPS))).all()
    for cap in CAPS:
        p=np.array([gen[i][str(cap)]['p'] for i in idx])
        q=codes([gen[i][str(cap)]['pred'] for i in idx])
        assert np.array_equal(q,1+p.argmax(1)) and np.allclose(p.sum(1),1) and (p>=0).all()
        ended=a['eos'] & (a['lengths']<=cap)
        assert all(gen[i][str(cap)]==gen[i][str(max(CAPS))] for i in np.array(idx)[ended])
        a['q'+str(cap)]=q
        a['p'+str(cap)]=p
    with np.load(OUT/f'{split}_light.npz') as f:
        a['light']=np.stack([codes(r) for r in f['letters'][idx]])
        a['x']=f['features'][idx]
        a['prob']=f['reliability'][idx]
    a['old']=np.stack([codes([v['pred'] for v in x['answers']]) for x in selected])
    assert ((a['old']==0)|(a['old']==a['light'])).all()
    for key in ['R','K',*SEEDS]:
        if isinstance(key,str):
            rec=evaluate(selected,None,int(key=='K'))
        else:
            rec=route(selected,net_for('new','dueling',key),'mask')
        assert all(not r['bad'] and '2' in r['used'] for r in rec)
        ch=np.array([int('0' in r['used'])+2*int('1' in r['used'])-1 for r in rec])
        assert np.array_equal(codes([r['pred'] for r in rec]),a['old'][np.arange(len(ch)),ch])
        a['route_'+str(key)]=ch
        a['diagnosed_'+str(key)]=np.array([r['diagnosed'] for r in rec])
        a['invalid_'+str(key)]=np.array([r['bad'] for r in rec])
        a['friendly_'+str(key)]=np.array([r['friendly'] for r in rec])
    np.savez(OUT/f'episodes_{split}.npz',**a)
    print(split,len(idx),'verified and joined',flush=True)

def dataset(split):
    with np.load(OUT/f'episodes_{split}.npz') as f:return dict(f)

class SolverEpisode:
    """State zero: solved cheaply. One: after <=512 tokens. Two: after <=1536 tokens.
    Actions 0 = cheap, 1 = start (stage zero) or return Qwen, 2 = continue.
    The legal mask prevents choosing an absent cheap answer. Gold is not an observation.
    """
    def __init__(self,a,route_id,*,original=False,blind=False,extend=True):
        self.data=a
        self.key=str(route_id)
        self.n=len(a['ids'])
        ix=(np.arange(self.n),a['route_'+self.key])
        self.cheap=a['old' if original else 'light'][ix]
        self.has=self.cheap!=0
        self.rel=a['prob'][ix]*self.has
        self.f=a['x'][ix].copy()
        if original:self.f[~self.has,11:]=0
        self.observations,self.valid=self.states(blind,extend)

    def states(self,blind,extend):
        a=self.data
        # No route not already used is observed. In particular, no Qwen feature at stage 0.
        common=np.column_stack((self.has,self.rel,self.f[:,[0,3,5,6,7,8,11]],a['diff']/2,
                                np.minimum(1,a['prompt_len']/200),np.eye(6)[a['topic']]))
        if blind:common[:,1:9]=0
        obs=[];masks=[]
        for stage,cap in enumerate([0,512,1536]):
            x=np.zeros((self.n,7))
            mask=np.column_stack((self.has,np.ones(self.n,bool),np.zeros(self.n,bool)))
            if stage:
                p=a['p'+str(cap)]
                top=np.sort(p,axis=1)
                finished=a['eos']&(a['lengths']<=cap)
                x=np.column_stack((finished,np.minimum(a['lengths'],cap)/cap,
                    top[:,-1],top[:,-1]-top[:,-2],p[np.arange(self.n),np.maximum(self.cheap-1,0)]*self.has,
                    self.cheap==a['q'+str(cap)],-(p*np.log(p+1e-12)).sum(1)/np.log(5)))
                if stage==1 and extend:mask[:,2]=~finished
            obs.append(np.column_stack((common,np.tile(np.eye(3)[stage],(self.n,1)),x)))
            masks.append(mask)
        return np.stack(obs,axis=1).astype(np.float32),np.stack(masks,axis=1)

    def transitions(self,cost):
        """Enumerate feasible one-step transitions from training outcomes, no gold at inference."""
        a=self.data
        reachable=self.valid.copy()
        reachable[:,2]&=self.valid[:,1,2,None]
        i,s,u=np.nonzero(reachable)
        start=(s==0)&(u==1)
        more=(s==1)&(u==2)
        done=~(start|more)
        tokens=np.where(start,np.minimum(512,a['lengths'][i]),
                        np.where(more,a['lengths'][i]-512,0))
        guess=np.where(u==0,self.cheap[i],np.where(s==1,a['q512'][i],a['q1536'][i]))
        r=(done&(guess==a['gold'][i])).astype(float)-cost*tokens/512
        state=i*3+s
        return state,u,r,done,state+(~done).astype(int)

    def apply(self,actions):
        """Return final answers and generated token accounting for the executed path only."""
        assert actions.shape==(self.n,3)
        assert self.valid[np.arange(self.n)[:,None],np.arange(3),actions].all()
        ask=actions[:,0]==1
        more=ask&(actions[:,1]==2)
        choose=ask&np.where(more,actions[:,2]==1,actions[:,1]==1)
        pred=np.where(choose,np.where(more,self.data['q1536'],self.data['q512']),self.cheap)
        assert pred.min()>0
        used=np.minimum(np.where(more,1536,np.where(ask,512,0)),self.data['lengths'])
        return pred,used,more,choose

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('splits',nargs='*',default=['train','dev','test'])
    args=ap.parse_args()
    torch.set_num_threads(1)
    tok=load_tokenizer()
    for split,source in zip(['train','dev','test'],raw()[1:]):
        if split in args.splits:build(split,source,tok)
