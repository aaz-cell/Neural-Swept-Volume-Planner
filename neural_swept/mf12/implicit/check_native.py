"""Offline evidence audit. Never derive a safety pass from a native return code."""
import csv
import hashlib
import json
import re
from pathlib import Path

out = Path(__file__).resolve().parents[3]/'results/mf12/implicit'


def parse(file):
    folder = file.parent
    raw = json.loads(file.read_bytes())
    text = (folder/'planner.log').read_text(errors='replace') if (folder/'planner.log').exists() else ''
    mid = re.search(r'mid_ret:(\d+)', text)
    errors = [int(code) for code in re.findall(r'Optimization Failed:.*?code = (-?\d+)',text)]
    counter = folder/'invocations.csv'
    fields = {}
    if counter.exists():
        with counter.open() as stream:
            fields = {k:int(v) for k,v in next(csv.DictReader(stream)).items()}
        if (fields['true_sdf_calls'] != fields['cost_calls'] * raw['points'] or
                fields['true_sdf_calls'] != fields['inside'] + fields['outside'] or
                fields['early_exit_calls'] != raw['iterations']):
            raise ValueError(f'inconsistent counters {folder}')
    mid_ok = bool(mid and int(mid[1]))
    code = fields.get('status', errors[-1] if mid_ok and errors else None)
    report = 'Trajectory optimization is successful!' in text
    final = dict(run=folder.relative_to(out).as_posix(),phase=raw['status'],
                 raw_manager_success=report,mid_return=int(mid[1]) if mid else None,
                 errors=errors,backend_code=code,manager_disagreement=bool(report and code is not None and code<0),
                 strict_certificate=False,verified=False,counters=fields,log_sha256=hashlib.sha256(text.encode()).hexdigest())
    if mid and not mid_ok and fields:
        raise ValueError(f'late backend data after mid-end rejection {folder}')
    return final


if __name__=='__main__':
    summaries = [parse(file) for file in sorted(out.glob('*/*/run.json'))]
    if not summaries:
        raise ValueError('No offline native trials.')
    (out/'native_audit.json').write_text(json.dumps(summaries,indent=2)+'\n')
    for row in summaries:
        print(row['run'],row['errors'],row['backend_code'],row['manager_disagreement'])
