import unittest
import torch

from tutor.agents import prepare
from tutor.routing import route
from tutor.scheduler import model
from experiments.v2.expand import nested
from tutor.svamp import numeric


class ExperimentTests(unittest.TestCase):
    def test_dims(self):
        for widths,params in [((64,64),5444),((256,256),70916),((256,256,128),103300)]:
            net=model(widths)
            self.assertEqual(sum(p.numel() for p in net.parameters()),params)
            self.assertEqual(net(torch.zeros((3,15))).shape,(3,4))

    def test_prefix(self):
        cand=[(1.,str(i),i) for i in range(20)]
        six=cand[:6]
        combined=nested(six,cand[3:15])
        self.assertEqual(combined[:6],six)
        self.assertEqual(len(set(combined)),12)
        self.assertEqual(len(combined),12)

    def test_mask_and_blind_prediction(self):
        item=prepare('2 plus 3','a ) 1, b ) 2, c ) 3, d ) 4, e ) 5','',
                     [(1.,'add(n0,n1)',0)],[(1.,'add(n0,n1)',0)])
        net=model()
        for p in net.parameters(): p.data.zero_()
        for trial in ('','2+3=7'):
            for a in range(4):
                with torch.no_grad():
                    net[-1].bias.zero_()
                    net[-1].bias[a]=1.
                ds=[dict(item,attempt=trial,id=0,gold=x) for x in ['a','e']]
                one,two=route(ds,net,'mask')
                self.assertEqual(one['bad'],0)
                self.assertEqual(one['route'],two['route'])
                self.assertEqual(one['pred'],'e')
                self.assertEqual(two['pred'],'e')

    def test_numeric(self):
        v,i=numeric([1.,0.],[(.8,'add(n0,n1)',2),(.9,'divide(n0,n1)',1)])
        self.assertEqual((v,i),(1.,2))
