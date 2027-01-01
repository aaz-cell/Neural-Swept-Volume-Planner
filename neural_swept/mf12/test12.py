import unittest
from tasks12 import *
from backend12 import trial,ARMS
from bridge12 import probes,ENGINES,query,optimizer
from replay12 import baseline
from protocol import read
from solid11 import control,response

class Tests(unittest.TestCase):
    def test_units(self):
        probes()
        for row in read(ROOT/"smoke/analytic.csv"):
            if row['case'] in ('straight','return'):
                self.assertAlmostEqual(float(row['abs_err']),0.,places=5)
            if abs(float(row["reference"]))>.001:
                self.assertGreater(float(row["reference"])*float(row["d"]),0)
        for row in read(ROOT/"smoke/derivative.csv"):
            if row["central"]:
                self.assertLess(abs(float(row["derivative"])-float(row["central"])),5e-4)
    def test_frame(self):
        for k in (0,10,20,30,40):
            g,[(m,sc)]=load("pilot",batches("pilot")[k])
            b=partition(sc[0])[0]
            c=coeff(*sc[1:3])
            s=Solid(b,g)
            # Both ends safe but trajectory interior unsafe.
            self.assertGreater(min(s.query(sc[1][[0,-1]],.5)[:,0]),.09)
            self.assertEqual(s.check(c,sc[2])[0],0)
            self.assertLess(np.max(abs(g.local(g.world(g.ij))-(g.ij[:,::-1]+.5)*g.r)),1e-9)
            self.assertEqual(m["reference_ok"],1)
    def test_support(self):
        g,[(m,sc)]=load("pilot",batches("pilot")[0])
        t=sc[2];c=coeff(sc[1],t)
        delta=control(t)@np.random.default_rng(12).normal(size=(len(t)-1,3))
        u,v=joints(delta,t)
        self.assertLess(max(abs(v[0]).max(),abs(u[-1]).max(),abs(u[:-1]-v[1:]).max()),1e-7)
        for a in ARMS:
            response.cache_clear()
            r,p=trial(a,g,sc,500.)
            if a in ("B0","B1","B5","B6"):self.assertGreater(r["sv_points"],0)
            if p is not None:
                self.assertEqual(r["integer_code"],1)
                self.assertEqual(r["extra_why"],"ok")
        r,p=trial("B2",g,sc,1.e-6)
        self.assertIsNone(p)
        self.assertEqual(r["reason"],"timeout")
        for a,k in [("B2","base"),("B4","gate"),("H0","base")]:
            _,p=trial(a,g,sc,500.)
            _,v=baseline(g,sc,500.,k)
            np.testing.assert_array_equal(p.coefficients,v.coefficients)
if __name__=="__main__":unittest.main()
