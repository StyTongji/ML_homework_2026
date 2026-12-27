import unittest
import numpy as np

from experiments.v6.config import selection
from experiments.v6.demo import prepare_hints
from experiments.v6.diagnosis import conflict, hint
from experiments.v6.episodes import SolverEpisode
from experiments.v6.infer import truncate
from experiments.v6.light import proposals
from experiments.v6.train import config, controller, greedy, replay
from experiments.v6.transfer import numeric


def small():
    n=4
    a=dict(ids=np.arange(n),lengths=np.array([240,560,768,1536]),eos=np.array([True,True,True,False]),
           route_R=np.zeros(n,int),diff=np.zeros(n),topic=np.zeros(n,int),prompt_len=np.full(n,105),
           light=np.array([[0],[1],[2],[0]]),prob=np.array([[0],[.92],[.6],[0]]),
           x=np.zeros((n,1,15)),gold=np.array([2,1,3,2]),q512=np.array([2,3,2,1]),q1536=np.array([2,2,3,2]))
    for k in (512,1536):a['p'+str(k)]=np.eye(5)[a['q'+str(k)]-1]
    return a

class V6(unittest.TestCase):
    def test_masks_and_cost(self):
        e=SolverEpisode(small(),'R')
        self.assertEqual(e.valid[0].tolist(),[[False,True,False],[False,True,False],[False,True,False]])
        a=np.array([[1,1,1],[0,1,0],[1,2,1],[1,1,1]])
        p,t,more,use=e.apply(a)
        self.assertEqual(t.tolist(),[240,0,768,512])
        self.assertEqual(p.tolist(),[2,1,3,1])
        self.assertEqual(more.tolist(),[False,False,True,False])
        a[0,0]=0
        with self.assertRaises(AssertionError):e.apply(a)

    def test_no_future_or_label(self):
        a=small()
        e=SolverEpisode(a,'R')
        a['gold'][:]=5
        a['q1536'][:]=5
        a['p1536'][:]=.2
        a['lengths'][1:]=1100
        r=SolverEpisode(a,'R')
        np.testing.assert_array_equal(e.observations[:,:2],r.observations[:,:2])
        np.testing.assert_array_equal(e.valid[:,:2],r.valid[:,:2])
        a['q512'][:]=5
        a['p512'][:]=.2
        a['lengths'][:]=5
        np.testing.assert_array_equal(e.observations[:,0],SolverEpisode(a,'R').observations[:,0])

    def test_transitions(self):
        e=SolverEpisode(small(),'R')
        s,u,r,done,t=e.transitions(.1)
        for k,(i,act) in enumerate(zip(s,u)):
            self.assertTrue(e.valid.reshape(-1,3)[i,act])
            if not done[k]:self.assertEqual(t[k],i+1)
        self.assertFalse((s==2).any())
        self.assertAlmostEqual(r[(s==7)&(u==2)].item(),-.1*256/512)
        self.assertEqual(r[(s==8)&(u==1)].item(),1)
        for k in ('main','dqn','double','dueling'):
            net=controller(e.observations.shape[-1],config(k))
            e.apply(greedy(net,e))

    def test_approx(self):
        def propose(choices,p=.9):return proposals([100,1],choices,['add(n0,n1)'],[p])[-1]
        self.assertEqual(propose(dict(a=100,b=80,c=120))[0],'a')
        self.assertIsNone(propose(dict(a=100,b=102,c=120)))
        self.assertIsNone(propose(dict(a=100,b=80,c=120),.3))

    def test_sampling_and_eos(self):
        self.assertEqual(sorted(selection('test')),list(range(2985)))
        self.assertEqual(len(set(selection('train'))),2048)
        self.assertEqual(truncate([1,2,7,5],{7}),([1,2,7],True))
        self.assertEqual(truncate([1]*1536+[7],{7}),([1]*1536,False))

class FeedbackAndScoring(unittest.TestCase):
    def test_warning_evidence(self):
        fs=['add(n0,n1)','subtract(n0,n1)']
        self.assertAlmostEqual(conflict('3 * 4 = 12',[3.,4.],fs,[.7,.1]),.8)
        self.assertLess(conflict('4 + 3 = 7',[3.,4.],fs,[.7,.1]),0)
        self.assertIn('有误',hint('3 + 4 = 9',[3.,4.],fs,[.7,.1],.4))
        self.assertAlmostEqual(conflict('5 + 6 = 11',[3.,4.],fs,[.7,.1]),0)

    def test_no_conflicting_hints(self):
        row=dict(topic=0,nums=[7.,2.],answers=[dict(pred='a',steps=['7 + 2'])])
        msg=prepare_hints(row,[0,2],{},['add(n0,n1)'],[0],[1.],'b',.4)
        self.assertNotIn('7 + 2',msg)
        self.assertIn('分歧',msg)
        self.assertEqual(row['answers'][0]['steps'],['7 + 2'])

    def test_numeric_extraction(self):
        self.assertIsNone(numeric('5 times 8 is 40.'))
        self.assertIsNone(numeric(r'\boxed{6+4}'))
        self.assertEqual(numeric(r'\boxed{1,020.25}'),1020.25)
        self.assertEqual(numeric('Answer: -20.'),-20)

    def test_mask_terminal_and_cost(self):
        import torch
        torch.set_num_threads(1)
        a={k:np.tile(v,(32,)+(1,)*(v.ndim-1)) for k,v in small().items()}
        e=SolverEpisode(a,'R')
        model,curve=replay(e,config('stable'),13)
        self.assertTrue(np.isfinite(curve[-1]['loss']))
        pred,used,_,_=e.apply(greedy(model,e))
        self.assertAlmostEqual((pred==a['gold']).mean()-.1*used.mean()/512,curve[-1]['train_utility'])
