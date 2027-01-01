"""Post-study timing ablation. Never used to choose or rescue an online plan.

Replay full B4 vs exactly the observed C1 residual window. Selection on a
measured loss makes this a conditional diagnostic, not an unbiased effect size.
"""
from collections import defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

from inputs13 import batches, load, manifest
from protocol import atomic, sha
from serial13 import run


HERE = Path(__file__).resolve().parent
STORE = Path('results/mf13/clock')
DEFAULT = Path('results/mf13/runs/primary/bf17c3d24b41237d')
CPU = 5
REPEATS = 3
BUDGET = 35
SEED = 131971


def check(ok, context):
    if not ok:
        raise ValueError(context)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def protect(file, raw):
    if file.exists():
        check(file.read_bytes() == raw, ("different diagnostic already exists", file))
    else:
        atomic(file, raw)


def table(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, sorted(set().union(*(r.keys() for r in rows))))
    writer.writeheader()
    writer.writerows(rows)
    protect(path, buf.getvalue().encode())


def collect(root):
    source = root / 'protocol.json'
    cfg = json.loads(source.read_bytes())
    check(sha(source) == (root / 'protocol.sha256').read_text().split()[0]
          and sha(source)[:16] == root.name, source)
    check(CPU not in cfg['cpus'] and BUDGET in cfg['cap_ms']
          and {'B3', 'B4', 'C1'} <= set(cfg['methods']), cfg['methods'])
    check(sha(STORE.parent / 'freeze/assets.json') == cfg['freeze'], 'freeze')
    for file in ('env.sh', 'serial13.py', 'inputs13.py'):
        check(sha(HERE / file) == cfg['sources'][file], file)
    groups = {}
    for split, sig in cfg['inputs'].items():
        check(sha(manifest(split)) == sig, split)
        if split == 'pilot':
            continue
        folder = root / split / str(BUDGET) / '0'
        groups[split] = recs = batches(split)
        expected = {f"{rec['key']}_{i}" for rec in recs for i in range(0, len(rec['tasks']), 5)}
        for suffix in ('json', 'npz'):
            actual = {f.stem for f in folder.glob('*.' + suffix)}
            check(actual == expected, ("first round not complete", split, suffix,
                                       len(actual), "expected", len(expected)))
    # Require every first-round shard in every group before running any trials.
    losses = []
    totals = {}
    records = []
    for split, recs in groups.items():
        s = totals[split] = dict(split=split, n=0, shards=0, b4_pass=0, c1_pass=0,
                                 c1_timeout=0, b4_only=0, c1_only=0, loss_timeout=0,
                                 loss_no_timeout=0, b4_skipped=0, b3_exhausted=0)
        for rec in recs:
            for i in range(0, len(rec['tasks']), 5):
                log = root / split / str(BUDGET) / '0' / f"{rec['key']}_{i}.json"
                data = log.read_bytes()
                records.append((str(log.relative_to(root)), digest(data)))
                s['shards'] += 1
                todo = {(m["slot"], a) for m in rec["tasks"][i:i+5] for a in cfg["methods"]}
                by = defaultdict(dict)
                for r in json.loads(data):
                    slot, arm = r['slot'], r['method']
                    todo.remove((slot, arm))
                    m = rec['tasks'][slot]
                    check(r['uid'] == m["uid"] and r['split'] == split
                          and r['initial_sha'] == m['curve_sha'] and r['body_sha'] == m['body_sha']
                          and r['budget'] == BUDGET and r['repeat'] == 0
                          and not r['wrong'] and r['success'] == r['online_ok'], log)
                    if r['success']:
                        check(r['ms'] <= BUDGET and r['replay_code'] == r['extra_why'] == "ok", log)
                    by[slot][arm] = r
                check(not todo, (log, todo))
                for slot, row in sorted(by.items()):
                    b, c = row['B4'], row['C1']
                    s['n'] += 1
                    s['b4_pass'] += b['success']
                    s['c1_pass'] += c['success']
                    s['c1_timeout'] += c['reason'] == 'timeout'
                    s['c1_only'] += c['success'] and not b['success']
                    if not b['success'] or c['success']:
                        continue
                    s['b4_only'] += 1
                    if c['reason'] != "timeout":
                        s['loss_no_timeout'] += 1
                        continue
                    s['loss_timeout'] += 1
                    s['b4_skipped'] += not c['b4_enter']
                    s['b3_exhausted'] += not c['b4_enter'] and c['b3_ms'] >= BUDGET
                    left = c['b4_left_ms']
                    check((left is None and not c['b4_enter']) or
                          (c['b4_enter'] and 0 < left <= BUDGET
                           and abs(left + c['b3_ms'] + c['switched_ms'] - BUDGET) < 1.e-5), c)
                    base = {k: c[k] for k in (
                        'split', 'uid', 'dataset', 'map', 'shape', 'batch', 'slot',
                        'initial_sha', 'body_sha', 'b3_ms', 'b3_reason', 'b3_steps',
                        'b4_enter', 'b4_left_ms', 'b4_ms', 'b4_request', 'b4_steps',
                        'switched_ms', 'reconstructed', 'before_deadline', 'order', 'cpu')}
                    base.update(c1_ms=c['ms'], c1_over_ms=c['over'], matched_b4_ms=b['ms'],
                                matched_b4_sha=b["coef_sha"], matched_b3_ms=row['B3']['ms'],
                                matched_b3_ok=row['B3']['success'],
                                left_minus_original_ms=None if left is None else left - b['ms'],
                                b3_exhausted=int(not c['b4_enter'] and c['b3_ms'] >= BUDGET),
                                source=str(log.relative_to(root)))
                    losses.append((rec, base))
    check(all(s['n'] == sum(len(rec['tasks']) for rec in groups[split])
              for split, s in totals.items()), totals)
    lock = dict(source=sha(source), source_round0_sha=digest(encode(records)),
                script=sha(__file__), cpu=CPU, warmups=2, repetitions=REPEATS,
                seed=SEED, order="sha256 UID phase then alternate",
                include="B4 pass C1 reason=timeout, 35 ms round 0",
                full="35 ms", left="measured b4_left_ms, no imputation when B4 skipped")
    return losses, totals, lock


def attempt(g, sc, budget, base):
    r, p = run('B4', g, sc, budget)
    check(not r['wrong'] and r['success'] == r['online_ok'] == int(p is not None),
          ("post-review disagreement", base['uid'], r))
    if p is not None:
        check(r['ms'] <= budget and r['replay_code'] == r['extra_why'] == 'ok'
              and r['integer_code'] == 1 and r['veto_code'] == 'ok', r)
    h = digest(p.coefficients.tobytes() + p.durations.tobytes()) if p is not None else None
    return dict(budget=budget, ms=r['ms'], ok=r['success'], reason=r['reason'],
                timeout=int(r['reason'] == 'timeout'), over_ms=r['over'], sha=h,
                same_curve=int(h == base['matched_b4_sha']), audit_ms=r['audit_ms'],
                veto=r.get("veto_code"), replay=r.get("replay_code"), extra=r.get("extra_why"),
                steps=r['b4_steps'], reconstructed=r['reconstructed'])


def replay(g, sc, base):
    phase = int(digest(base['uid'].encode())[:8], 16) + SEED
    out = []
    for k in range(REPEATS):
        both = dict(full=BUDGET)
        if base['b4_enter']:
            both["left"] = base["b4_left_ms"]
        order = list(both)
        if (phase + k) % 2:
            order.reverse()
        rec = dict(split=base['split'], uid=base['uid'], pair=k, first=order[0])
        for arm in order:
            r = attempt(g, sc, both[arm], base)
            rec.update({arm + "_" + key: value for key, value in r.items()})
        out.append(rec)
    return out


def per_uid(base, records):
    summary = dict(base)
    for arm in ('full', 'left'):
        if arm + "_ok" not in records[0]:
            continue
        for name in ('ok', 'timeout', 'same_curve'):
            tag = arm + '_' + name
            summary[tag] = sum(r[tag] for r in records)
        summary[arm + '_median_ms'] = float(np.median([r[arm + '_ms'] for r in records]))
    if base['b4_enter']:
        for name, pred in (
                ('full_only', lambda r: r['full_ok'] and not r['left_ok']),
                ('full_left_timeout', lambda r: r['full_ok'] and r['left_timeout']),
                ('left_only', lambda r: r['left_ok'] and not r['full_ok']),
                ('both_ok', lambda r: r['left_ok'] and r['full_ok']),
                ('both_fail', lambda r: not r['left_ok'] and not r['full_ok'])):
            summary[name] = sum(pred(r) for r in records)
    return summary


def aggregate(s, results):
    all_cases = [r for r in results if r['split'] == s['split']]
    entered = [r for r in all_cases if r['b4_enter']]
    check(len(all_cases) == s['loss_timeout'], s)
    s.update(entered=len(entered),
             b4_ms_gt_left=sum(r['left_minus_original_ms'] < 0 for r in entered),
             full_confirmed=sum(r['full_ok'] == REPEATS for r in all_cases),
             skipped_full_confirmed=sum(not r['b4_enter'] and r['full_ok'] == REPEATS
                                        for r in all_cases))
    for name in ('full_only', 'full_left_timeout', 'left_only', 'both_ok', 'both_fail'):
        for k in range(REPEATS + 1):
            s[f"{name}_{k}"] = sum(r[name] == k for r in entered)
    if entered:
        for name in ('b3_ms', 'b4_left_ms', 'matched_b4_ms', 'left_minus_original_ms',
                     'full_median_ms', 'left_median_ms', 'c1_over_ms'):
            values = [r[name] for r in entered]
            for pct in (5, 50, 95):
                s[f"{name}_p{pct}"] = float(np.percentile(values, pct))
    return s


def main(root):
    os.sched_setaffinity(0, [CPU])
    check(all(os.environ[k] == "1" for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                              'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')),
          "single-threaded environment required")
    jobs, totals, lock = collect(root)
    out = STORE / root.name
    protect(out / 'protocol.json', encode(lock))
    g, [(_, sc)] = load('pilot', batches('pilot')[0])
    for _ in range(2):
        run("B4", g, sc, BUDGET)
    print(root, len(jobs), 'paired losses selected, CPU', CPU, flush=True)
    pairs, results = [], []
    for rec, base in jobs:
        key = digest(encode(base))
        path = out / 'checkpoints' / (key + '.json')
        if not path.exists():
            grid, items = load(base['split'], rec)
            meta, scene = items[base['slot']]
            check(meta['uid'] == base['uid'], path)
            data = replay(grid, scene, base)
            atomic(path, encode(dict(rows=data, sha=digest(encode([key, data])))))
        batch = json.loads(path.read_bytes())
        data = batch['rows']
        check(batch['sha'] == digest(encode([key, data])) and len(data) == REPEATS, path)
        pairs.extend(data)
        results.append(per_uid(base, data))
    table(out / 'per_uid.csv', results)
    table(out / 'pairs.csv', pairs)
    table(out / 'summary.csv', [aggregate(s, results) for s in totals.values()])
    protect(out / 'lock.json', encode({name: sha(out / name) for name in
                                      ['protocol.json', 'summary.csv', 'pairs.csv', 'per_uid.csv']}))
    for s in totals.values():
        print(s['split'], s['n'], s['loss_timeout'], 'entered', s['entered'],
              'full wins by repetition count', [s['full_only_' + str(i)] for i in range(4)])


if __name__ == '__main__':
    for path in (sys.argv[1:] or [DEFAULT]):
        main(Path(path))
