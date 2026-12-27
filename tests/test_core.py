import unittest

from tutor.agents import Doctor, execute, explain, options, prepare
from tutor.scheduler import Session


class Tests(unittest.TestCase):
    def setUp(self):
        self.item=prepare('45 is what percent of 180 ?', 'a ) 15 , b ) 20 , c ) 25 , d ) 30 , e ) 40','45 / 180 = 0.4',
                          [(.9,'divide(n0,n1)|multiply(#0,const_100)|',0)],[])
    def test_labels(self):
        self.assertEqual(options('a ) a ) 2 , b ) b ) 5 , c ) c ) 7 , d ) d ) 5 , e ) e ) 8'),
                         dict(a=2,b=5,c=7,d=5,e=8))
        self.assertEqual(options('a ) - 2, b ) 1 / 4 , c ) . , d ) 2,000 , e ) none'),dict(a=-2,b=.25,d=2000))
    def test_safe_execution(self):
        with self.assertRaises(KeyError): execute('untrusted(n0)',[4])
        self.assertEqual(execute('multiply(n0,n1)|divide(#0,n2)',[10,4,5])[0],8)
    def test_no_gold(self):
        s=Session(self.item)
        self.assertEqual(s.state()[12:14],[0.,0.])
        for a in [3,0,2]: s.act(a)
        self.assertEqual(s.pred,'c')
        self.assertNotIn('答案',explain(self.item,s.used))
        self.assertNotIn('25 %',explain(self.item,s.used))
        self.assertEqual(s.bad,0)
    def test_invalid(self):
        s=Session(self.item)
        for a in [2,0,0]: s.act(a)
        self.assertEqual(s.bad,2)
        self.assertFalse(s.pred)
    def test_diagnostic(self):
        self.assertIn('除数为零', Doctor.check('3/0=0'))
        self.assertIn('成立', Doctor.check('2*3=6'))
        self.assertIn('减法有误', Doctor.check('7-2=4'))
        self.assertIn('除法有误', self.item['advice'])
    def test_reward(self):
        s=Session(dict(self.item,gold='c'))
        for a in [0,2,3]: r,done=s.act(a,train=True)
        self.assertTrue(done)
        self.assertEqual(r,1.6)
if __name__=='__main__': unittest.main()
