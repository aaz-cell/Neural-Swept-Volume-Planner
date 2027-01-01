from unittest import TestCase,main
from unittest.mock import patch
import serial13 as s
from inputs13 import batches,load
import numpy as np

class Clock(TestCase):
    def replay(self,reason='stalled',a=0.014,b=0.015):
        g=object()
        task=('rect',np.ones((4,3)),np.ones(3),None)
        clock=[0.25]
        calls=[]
        def fake(grid,sc,arm,end,provider):
            self.assertIs(grid,g)
            self.assertIs(sc,task)
            calls.append((arm,end-clock[0]))
            clock[0]+=a if arm=='B3' else b
            why=reason if arm=='B3' else 'ok'
            return dict(reason=why,success=int(why=='ok'),audit_ms=0.),object() if why=='ok' else None
        real=s.serial
        with patch.object(s,'now',side_effect=lambda:clock[0]),patch.object(s,'serial',side_effect=lambda *x:real(*x,runner=fake)),patch.object(s,'control'):
            r,p=s.run('C1',g,task,35)
        self.assertEqual(p is not None,bool(r['success']))
        return calls,r
    def test_direct(self):
        c,r=self.replay('ok')
        self.assertEqual((len(c),r['success']),(1,1))
    def test_endpoint(self):
        c,r=self.replay('endpoint')
        self.assertEqual((len(c),r['success']),(1,0))
    def test_remainder(self):
        c,r=self.replay()
        self.assertAlmostEqual(c[1][1],.021)
        self.assertEqual(r['success'],1)
    def test_no_budget(self):
        c,r=self.replay(a=.036)
        self.assertEqual((len(c),r['reason']),(1,'timeout'))
    def test_late(self):
        c,r=self.replay(b=.024)
        self.assertEqual((len(c),r['reason'],r['success']),(2,'timeout',0))
        self.assertAlmostEqual(r['over'],3.)
    def test_late_first(self):
        c,r=self.replay('ok',.036)
        self.assertEqual((len(c),r['success']),(1,0))
    def test_real(self):
        for rec in batches('pilot')[::5]:
            g,[(m,sc)]=load('pilot',rec)
            saved=[v.copy() for v in sc[1:]]
            out={}
            for arm in ['B2','B3','B4','C1']:
                r,p=s.run(arm,g,sc,500)
                out[arm]=p
                for v,u in zip(saved,sc[1:]):np.testing.assert_array_equal(v,u)
                if p:
                    self.assertEqual((r['integer_code'],r['veto_code'],r['extra_why']),(1,'ok','ok'))
                    self.assertFalse(p.coefficients.flags.writeable)
            expect=out['B3'] or out['B4']
            if expect is not None:np.testing.assert_array_equal(expect.coefficients,out['C1'].coefficients)
            else:self.assertIsNone(out['C1'])

if __name__=='__main__':main()
