"""Native offline smoke test. No robot, command, RViz or simulation nodes."""
from pathlib import Path
import argparse, os, subprocess, socket, signal, xmlrpc.client, time, json, re, hashlib
import yaml
root=Path(__file__).resolve().parents[3]
out=root/'results/mf12/implicit'
ws=out/'ws'
p=argparse.ArgumentParser()
p.add_argument('--scene',default='sdTunnel')
p.add_argument('--timeout',type=float,default=150.)
p.add_argument('--tag',default='native')
p.add_argument('--trace',action='store_true')
p.add_argument('--official-threads',action='store_true')
args=p.parse_args()
if args.official_threads:
    os.environ.pop('OMP_THREAD_LIMIT',None)
    os.environ.pop('OMP_NUM_THREADS',None)
if not all(re.fullmatch('[A-Za-z0-9_]+', value) for value in [args.scene,args.tag]):
    p.error('Invalid scene or tag')
folder=out/args.tag/args.scene
folder.mkdir(parents=True,exist_ok=False)
conf=ws/'src/plan_manager/config'/f'{args.scene}.yaml'
cfg=yaml.safe_load(conf.read_text())
if cfg['loadStartEnd'] is not True:
    raise ValueError('Require native recorded start and goal')
files=[conf,ws/'src/plan_manager'/cfg['inputdata'],
       ws/'src/plan_manager/pcds'/f'trajectory_{args.scene}.txt',
       ws/'src/plan_manager/pcds'/f'map_{args.scene}.pcd']
result={'scene':args.scene, 'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        'traced':args.trace,'threads_limit':os.environ.get('OMP_THREAD_LIMIT'),'config_threads_num':cfg['threads_num'],
        'command_nodes':False,'verified':False,'status':'setup'}
procs=[]
def launch(label,*cmd):
    with (folder/(label+'.log')).open('wb') as f:
        env=os.environ.copy()
        if label=='planner' and args.trace:
            if not (out/'trace/libplanner_algorithm_lib.so').is_file():
                raise FileNotFoundError('Build trace.py before using --trace')
            env['LD_LIBRARY_PATH']=str(out/'trace')+':'+env.get('LD_LIBRARY_PATH','')
        proc=subprocess.Popen(cmd,cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT)
    procs.append(proc)
    return proc

def await_condition(fn,seconds=20):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        if fn():return
        if any(p.poll() is not None for p in procs):
            raise RuntimeError('upstream node exited')
        time.sleep(.03)
    raise TimeoutError('upstream event not observed')

try:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    os.environ['ROS_MASTER_URI']=f'http://127.0.0.1:{port}'
    master=launch('master','rosmaster','--core','-p',str(port))
    rpc=xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI'])
    def owned():
        try:
            return rpc.getPid('/mf12_test')[2]==master.pid
        except OSError:
            return False
    await_condition(owned)
    for key,val in cfg.items():
        if rpc.setParam('/mf12_test','/plaan_manager/'+key,val)[0]!=1:
            raise RuntimeError('setParam failed: '+key)
    import rospy
    from geometry_msgs.msg import PoseStamped
    rospy.init_node('mf12_offline_test',disable_signals=True,disable_rosout=True)
    # Use a new private topic, never the user's /goal. Pose values are ignored
    # when loadStartEnd is true. Native code reads the bundled trajectory file.
    topic='/mf12_test/trigger_'+str(master.pid)
    pub=rospy.Publisher(topic, PoseStamped,queue_size=1)
    launch('planner',ws/'devel/lib/plan_manager/plan_manager','__name:=plaan_manager','/goal:='+topic)
    await_condition(lambda:pub.get_num_connections()==1)
    launch('map',ws/'devel/lib/map_manager/globalmap_gene_node','__name:=globalmap_gaene_node',
           '_cloud_resolution:=0.6','_map_id:=5','_noiseScale:=0.75','_noiseThreshold:=0.50',
           '_read_from_pcd:=true','_pcd_file_name:='+files[-1].name,'~globalmap:=/globalmap')
    def log():
        return (folder/'planner.log').read_text(errors='replace')
    await_condition(lambda:'init map A*' in log())
    msg=PoseStamped()
    msg.pose.orientation.w=1.
    if not owned():
        raise RuntimeError('Unexpected ROS master')
    pub.publish(msg)
    await_condition(lambda:'Get start position!' in log())
    result['status']='triggered'
    if not owned():
        raise RuntimeError('Unexpected ROS master')
    t0=time.perf_counter()
    pub.publish(msg)
    await_condition(lambda:' tmax for traj:' in log() or 'Trajectory optimization is failed!' in log(),args.timeout)
    result['trigger_to_observed_ms']=round((time.perf_counter()-t0)*1000,4)
    result['status']='raw_completed'
finally:
    if 'rospy' in globals(): rospy.signal_shutdown('offline test complete')
    for proc in reversed(procs):
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:proc.wait(3.)
            except subprocess.TimeoutExpired:proc.kill(); proc.wait()
    if (folder/'planner.log').exists():
        txt=(folder/'planner.log').read_text(errors='replace')
        bad=re.findall(r'Optimization Failed:.*?code = (-?\d+)',txt)
        result['error_codes']=[int(code) for code in bad]
        result['reported_by_manager']='Trajectory optimization is successful!' in txt
        for key,pattern in dict(points=r'parallel_points_num:.*?m(\d+)',iterations=r'^iter = (\d+)',
                                cost=r'Final value:\s+([\d.eE+\-]+)',duration=r'tmax for traj:\s+([\d.eE+\-]+)',
                                ret=r'mid_ret:.*?ret:=+\s+(-?\d+)').items():
            values=re.findall(pattern,txt,re.M)
            if values:result[key]=float(values[-1])
    (folder/'run.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
