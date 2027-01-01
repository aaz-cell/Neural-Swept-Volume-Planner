"""Additional contract tests. There is no second pass in the production study."""
import unittest
from unittest.mock import patch
from time import perf_counter
import numpy as np
import serial13
from schedule13 import Policy
from protocol import Grid
from guard13 import try_alternative
from integer11 import Plan
from veto11 import validate

class Contracts(unittest.TestCase):
    def test_switch_keeps_late_subclock_solution(self):
        # Simulate a native return at 5 ms, verification completed at 17 ms.
        g=Grid(np.zeros((10,10),bool),1.).setup()
        sc=('rect',np.array([[2.,3.,0.],[4.,3.,0.],[6.,3.,0.]]),np.full(2,5.),None)
        start=0.
        state=[start]
        o=object()
        def trial(g,sc,arm,end,provider):
            self.assertEqual(arm,'B3')
            state[0]+=.017
            return dict(success=1,reason='ok'),o
        with patch.object(serial13,'now',side_effect=lambda:state[0]):
            r,p,info,_,prior,entry=serial13.serial(g,sc,start+.035,start,Policy(soft=6),trial)
        self.assertAlmostEqual(info['sub_ms'],6.)
        self.assertTrue(p is o and prior is None and entry==0.)
    def test_failed_alternative_cannot_corrupt_certified_input(self):
        # An independently rerun stricter branch fails; only retain immutable
        # evidence if it still precedes the shared deadline. No re-optimisation
        # after acceptance in any registered arm.
        g=Grid(np.zeros((10,10),bool),1.).setup()
        sc=('rect',np.array([[2.,3.,0.],[4.,3.,0.],[6.,3.,0.]]),np.full(2,5.),None)
        end=perf_counter()+3.
        _,initial=serial13.attempt(g,sc,'B3',end)
        orig=initial.coefficients.copy()
        bad=Plan(orig.copy(),initial.durations.copy())
        bad.coefficients[0,0,0]+=1.
        self.assertFalse(initial.coefficients.flags.writeable)
        self.assertNotEqual(validate(g,sc,'rect',bad.coefficients,bad.durations,'joint')[0],'ok')
        # A real proposal whose PVA does not match the original cannot inherit
        # the old certificate. common11 rejects it before comparing quality.
        def proposal(grid,scene,conf):
            return dict(ms=.1,success=1,wrong=0,audit_ms=0.,reason='ok'),bad.coefficients
        def forbidden(*args):self.fail("quality called before veto")
        self.assertIs(try_alternative(g,sc,initial,end,proposal,forbidden),initial)
        ticks=iter([end-.02,end+.003])
        self.assertIsNone(try_alternative(g,sc,initial,end,proposal,forbidden,clock=lambda:next(ticks)))
        np.testing.assert_array_equal(initial.coefficients,orig)
        self.assertEqual(validate(g,sc,'rect',initial.coefficients,initial.durations,'joint')[0],'ok')

if __name__=='__main__':unittest.main()
