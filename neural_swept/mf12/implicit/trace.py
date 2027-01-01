"""Compile separate trace binaries. Never overwrite the timing libraries."""
import difflib, json, shlex, subprocess
from pathlib import Path

src=Path(__file__).resolve().parent
out=src.parents[2]/'results/mf12/implicit'
ws=out/'ws'
dst=out/'trace'
dst.mkdir(exist_ok=True)
cdb=json.loads((ws/'build/compile_commands.json').read_text())
def flags(file):
    line=next(row['command'] for row in cdb if row['file'].endswith('/'+file))
    cmd=shlex.split(line)
    return cmd[:cmd.index('-o')]
def patch(path, target, edits):
    before=after=path.read_text()
    for token, replacement in edits:
        assert after.count(token)==1,token
        after=after.replace(token,replacement)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(after)
    (dst/(target.name+'.diff')).write_text(''.join(difflib.unified_diff(
          before.splitlines(True),after.splitlines(True),str(path),str(target))))
def run(cmd,**kwargs):
    print(shlex.join(cmd),flush=True)
    subprocess.run(cmd,check=True,**kwargs)
backend=ws/'src/planner_algorithm'
header=Path('planner_algorithm/back_end_optimizer.hpp')
query='double sdf_value      = obj.sv_manager -> getTrueSDFofSweptVolume<true>(pos_eva, time_star, gradp_rel, false);'
begin='static inline double costFunctionLmbmParallel'
patch(backend/'include'/header,dst/header,[
    ('class TrajOptimizer\n', '''#include <fstream>
#include <atomic>
static std::atomic<unsigned long> calls{0}, points{0}, inside{0}, outside{0};
static void record_point(int j,double d,double t,const Eigen::Vector3d &p,const Eigen::Vector3d &g){
    ++points;
    if ((d<0 ? ++inside : ++outside)==1) {
        #pragma omp critical(mf12_sample)
        {
            std::ofstream log("sample.csv",std::ios_base::app);
            log.precision(17);
            log << calls << "," << j << "," << d << "," << t << "," << p.x() << "," << p.y() << "," << g.x() << "," << g.y() << std::endl;
        }
    }
}
class TrajOptimizer
'''.replace('points{','count_points{').replace('++points;','++count_points;')),
    ('TrajOptimizer &obj = *(TrajOptimizer *)ptr;\n        const int dimTau',
     '++calls; TrajOptimizer &obj = *(TrajOptimizer *)ptr;\n        const int dimTau'),
    (query,query+'\n            record_point(pointindex,sdf_value,time_star,pos_eva,gradp_rel);')])
patch(backend/'src/back_end_optimizer.cpp',dst/'back_end_optimizer.cpp',[
    ('&param);', '''&param);
  std::ofstream logfile("invocations.csv");
  logfile << "cost_calls,true_sdf_calls,inside,outside,early_exit_calls,status" << std::endl;
  logfile << calls << "," << count_points << "," << inside << "," << outside << "," << iter << "," << ret << std::endl;''')])
cmd=flags('back_end_optimizer.cpp')
cmd[1:1]=['-I'+str(dst)]
obj=dst/'back_end_optimizer.cpp.o'
run(cmd+['-c',str(dst/'back_end_optimizer.cpp'),'-o',str(obj)])
work=ws/'build/planner_algorithm'
link=shlex.split((work/'CMakeFiles/planner_algorithm_lib.dir/link.txt').read_text())
link[link.index('-o')+1]=str(dst/'libplanner_algorithm_lib.so')
link[next(i for i,s in enumerate(link) if s.endswith('/back_end_optimizer.cpp.o'))]=str(obj)
run(link,cwd=work)
# Reuse exactly the executable adapter's buffer conversion. Sample both sides of every knot.
mark='        manager.updateTraj(trajectory);'
patch(src/'adapter.cpp',dst/'pva.cpp',[
    ('int mf12_query(','int mf12_pva('),
    ('4L*m','10L*m'),
    (mark,mark+'''
        for(int j=0;j<m;++j){
            double a=points_xy[2*j];
            auto *v=out+10*j;
            v[0]=trajectory.getTotalDuration();
            Eigen::Map<Eigen::Matrix<double,3,3>> pva(v+1);
            pva.col(0)=trajectory.getPos(a);
            pva.col(1)=trajectory.getVel(a);
            pva.col(2)=trajectory.getAcc(a);
        }
        return 0;''')])
cmd=flags('sw_calculate.cpp')
cmd[1:1]=['-I'+str(out/'headless')]
run(cmd+['-shared','-fvisibility=hidden','-fvisibility-inlines-hidden','-Wl,-z,defs',
         str(dst/'pva.cpp'),'-o',str(dst/'libpva.so')])
