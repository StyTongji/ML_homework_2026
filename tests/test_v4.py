import unittest

from tutor.scheduler import Session
from experiments.v4.train import attach


class TestFallback(unittest.TestCase):
    def setUp(self):
        self.x=dict(id=0,topic=0,diff=1,sim=[.8,.9],attempt='x',gold='c',
                    answers=[dict(pred='a',steps=['x']),dict(pred='',steps=[]),dict(pred='',steps=[])])
        self.y=attach([self.x],['c'])[0]

    def test_preserve(self):
        self.assertEqual(self.x['answers'][0],self.y['answers'][0])
        self.assertEqual(self.x['answers'][1]['pred'],'')
        self.assertEqual(self.y['answers'][1]['pred'],'c')

    def test_state(self):
        for actions in [[0,2,3],[1,2,3],[0,1,2],[2,3,1]]:
            a,b=Session(self.x),Session(self.y)
            for action in actions:
                a.act(action)
                b.act(action)
                self.assertEqual(a.state(),b.state())
                self.assertEqual(a.friendly(),b.friendly())
            self.assertEqual(b.pred,a.pred or ('c' if 2 in a.used else ''))

    def test_alignment(self):
        with self.assertRaises(AssertionError):
            attach([self.x],[])
        with self.assertRaises(AssertionError):
            attach([self.x],['z'])
