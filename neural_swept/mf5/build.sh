#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${MF5_OUT:-results/mf5}
mkdir -p "$out"
# Keep MF4 untouched. Reuse the whole-body scan and refine only undecided halves.
python3 - "$out" <<'PY'
from pathlib import Path
import sys
s=Path('neural_swept/mf4/events.cpp').read_text()
i=s.index('extern "C" void gate4')
s='#include "search.h"\nnamespace four {\n'+s[i:].replace('gate4(', 'gate5(').replace('double *out)', 'double *out, double delta, int cap)')
a=s.index('        if (hit.d >')
b=s.index('        if (hit.d < d)',a)
s=s[:a]+'''        for(int N=128; N<cap; ){
          double lower=hit.d-err-1e-9;
          bool unresolved=delta==0 ? hit.d>0 && lower<=0 : hit.d>=delta && lower<delta;
          if(!unresolved) break;
          N*=2;
          auto next=query(N);
          if(next.d<hit.d) hit=next;
          err=p.speed(s.radius)*(h-l)/(2*N);
        }
'''+s[b:]
Path(sys.argv[1],'gate5.cpp').write_text(s)
PY
g++ -std=c++17 -O3 -fPIC -shared -Wl,-Bsymbolic -Ineural_swept/mf4 -I/usr/include/eigen3 -I/opt/ros/noetic/include -Iisweep_planner/include "$out/gate5.cpp" isweep_planner/src/env/polygon_sdf.cpp -o "$out/gate5.so"
