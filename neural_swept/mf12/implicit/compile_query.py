"""Prepare a headless-only include overlay. The native planner does not see it."""
from pathlib import Path
import json, subprocess, shlex, difflib
here=Path(__file__).resolve().parent
out=here.parents[2]/'results/mf12/implicit'
ws=out/'ws'
overlay=out/'headless'
(overlay/'utils').mkdir(parents=True,exist_ok=True)
shape=Path('utils/Shape.hpp')
base=(ws/'src/utils/include'/shape).read_text()
# Only remove the BasicShape ctor's display-mesh loading, Polygon ctor's unused
# A* byte map generation, destructor logging. Value-initialize the dormant map.
a=base.index('            string input = ros::package::getPath',base.index('BasicShape(const Config &conf)'))
b=base.index('\n        }',base.index('igl::fast_winding_number(V, F, 2, fwn_bvh);',a))
s=base[:a]+base[b:]
i=s.index('Polygon(const Config &conf, const Eigen::MatrixX2d &vertexes)')
s=s[:i]+s[i:].replace('initShape(8, 8, conf.occupancy_resolution);','',1)
s=s.replace('NumSDFGridCell *num_sdf_map;','NumSDFGridCell *num_sdf_map = nullptr;')
s=s.replace('std::cout << "==========delete BasicShape=========" << std::endl;','')
# The mesh-only code path must fail closed. No mesh query is used in either mode.
a=s.index('{', s.index('virtual inline double getonlySDF_igl('))
b=s.index('\n        }',a)
s=s[:a+1]+' throw std::logic_error("3D mesh disabled in polygon-only wrapper");'+s[b:]
(overlay/shape).write_text(s)
(out/'headless.diff').write_text(''.join(difflib.unified_diff(base.splitlines(True),s.splitlines(True),'a/'+str(shape),'b/'+str(shape))))
cdb=json.loads((ws/'build/compile_commands.json').read_text())
cmd=shlex.split(next(j['command'] for j in cdb if j['file'].endswith('sw_calculate.cpp')))
cmd=cmd[:cmd.index('-o')]
cmd[1:1]=['-I'+str(overlay)]
symbols=out/'exports.map'
symbols.write_text('{ global: mf12_query; local: *; };\n')
cmd+=['-fvisibility=hidden','-fvisibility-inlines-hidden','-fno-gnu-unique','-shared',
      str(here/'adapter.cpp'),'-Wl,-z,defs','-Wl,--version-script='+str(symbols),
      '-L/opt/ros/noetic/lib','-Wl,-rpath,/opt/ros/noetic/lib','-lroscpp','-lrosconsole',
      '-o',str(out/'libmf12_implicit.so')]
print(shlex.join(cmd),flush=True)
subprocess.run(cmd,check=True)
