import unittest
import torch

from tutor.scheduler import bootstrap, model
from experiments.v3.agents import fuse, unique
from experiments.v3.diagnosis import feedback
from experiments.v3.encode import normalize


class TestsV3(unittest.TestCase):
    def test_double(self):
        online=lambda x:torch.tensor([[0.,3.,1.,0.]])
        target=lambda x:torch.tensor([[5.,1.,2.,3.]])
        self.assertEqual(bootstrap(online,target,None,True).item(),1)
        self.assertEqual(bootstrap(online,target,None,False).item(),5)

    def test_dueling(self):
        net=model(dueling=True)
        x=torch.randn(9,15)
        self.assertTrue(torch.allclose(net(x).mean(1),net.value(net.trunk(x)).flatten(),atol=1e-6))
        self.assertTrue(torch.allclose(net(x)[0],net(x[0]),atol=1e-6))

    def test_numbers(self):
        self.assertEqual(normalize('15 and 25'),normalize('500 and 600'))
        self.assertNotEqual(normalize('15 and 25'),normalize('15'))

    def test_ranking(self):
        a=unique([(1,'abc|',0),(.2,'abc',2)])
        self.assertEqual(len(a),1)
        out=fuse(a,[(.9,str(i),-2-i) for i in range(20)])
        self.assertEqual(len(out),12)
        self.assertEqual(out[0][1],'abc')

    def test_operator(self):
        f='divide(n0,n1)|multiply(#0,const_100)'
        self.assertTrue(feedback('45*180=8100',[45,180],f)[1])
        self.assertFalse(feedback('45/180=0.25',[45,180],f)[1])
        self.assertFalse(feedback('3*4=12',[45,180],f)[1])
        self.assertIn('有误',feedback('45/180=0.4',[45,180],f)[0])
