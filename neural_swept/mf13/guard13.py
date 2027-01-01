"""Offline contract probe only. No online arm schedules a second pass.

The incumbent must be the read-only, joint-certified Plan returned by attempt.
A speculative caller cannot pass a score or reuse an old certificate. Re-run
the full joint chain on a new proposal, even on a one-bit change. The supplied
quality predicate can only veto a checked plan. This path costs extra time and
is deliberately not included in any performance claim.
"""
from time import perf_counter
from serial13 import attempt

def try_alternative(g,sc,incumbent,deadline,proposal,prefer,clock=perf_counter):
    if incumbent.coefficients.flags.writeable or incumbent.durations.flags.writeable:
        raise ValueError('missing frozen incumbent')
    if clock()>=deadline:return None
    record,candidate=attempt(g,sc,'B3',deadline,provider=proposal)
    if clock()>=deadline:return None
    choice=incumbent
    if candidate is not None and record['success'] and prefer(candidate,incumbent):
        choice=candidate
    return choice if clock()<deadline else None
