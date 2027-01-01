"""Isolated local simulation of the official run_sim.launch, omitting only RViz."""
import os
import sys
import socket
import math
import signal
import subprocess
import time
import json
import xml.etree.ElementTree as ET
from pathlib import Path

R = Path(os.environ['R'])
# Always choose an unused local port. Never join an existing ROS core.
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
os.environ['ROS_MASTER_URI'] = f'http://127.0.0.1:{port}'
os.environ['ROS_IP'] = os.environ['ROS_HOSTNAME'] = '127.0.0.1'
import rospy
import rosgraph
from robotstatemsgs.msg import robotTrajectory, robotState
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2
from sensor_msgs.point_cloud2 import read_points

base = R / 'demos' / str(time.time_ns())
base.mkdir(parents=True)
print(base, flush=True)
launch = ET.parse(R / 'native/src/plan_manager/launch/run_sim.launch')
tree=launch.getroot()
tree.remove(tree.find('node[@name="rviz"]'))
assert {node.attrib['type'] for node in tree.iter('node')} == {
    'simulator','global_map_node','controller_node','laser_sim_node','global_planning'}
p=base/'offline.launch'
launch.write(p)
system = None
rows,plans=[],[]
t0=None
def pose(msg):
    if t0:
        rows.append((time.monotonic()-t0,msg.x,msg.y,msg.yaw,msg.vx,msg.vy,msg.omega))
def plan(msg):
    if t0:
        plans.append(dict(wall_s=time.monotonic()-t0,
                          publication_s=msg.Header.stamp.to_sec(),
                          start_s=msg.traj_start_time.to_sec(),
                          ctrl=[[v.x,v.y,v.z] for v in msg.control_points],
                          knots=list(msg.u)))
try:
    with (base/'native.log').open('w') as log:
        system = subprocess.Popen(['/opt/ros/noetic/bin/roslaunch','--port',str(port),str(p)],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(120):
        if rosgraph.is_master_online(): break
        if system.poll() is not None: raise RuntimeError('roslaunch exited')
        time.sleep(.1)
    else: raise RuntimeError('no isolated master')
    rospy.init_node('mf12_recorder',disable_signals=True)
    subs = (rospy.Subscriber('/simulation/pose',robotState,pose,queue_size=500),
            rospy.Subscriber('/planner/trajectory',robotTrajectory,plan,queue_size=200))
    pub = rospy.Publisher('/move_base_simple/goal',PoseStamped,queue_size=1)
    rospy.wait_for_message('/simulation/pose',robotState,timeout=8.)
    cloud = rospy.wait_for_message('/global_map/gridmap',PointCloud2,timeout=8.)
    (base/'map.json').write_text(json.dumps(list(read_points(cloud,field_names=['x','y'],skip_nans=True))))
    rospy.wait_for_message('/laser_simulator/local_pointcloud',PointCloud2,timeout=8.)
    for _ in range(100):
        if pub.get_num_connections(): break
        time.sleep(.05)
    else: raise RuntimeError('no simulated planner subscriber')
    time.sleep(.5)
    msg=PoseStamped()
    msg.header.stamp=rospy.Time.now()
    msg.header.frame_id='world'
    msg.pose.position.x,msg.pose.position.y=-2.26,7.76
    msg.pose.orientation.w=1.
    t0=time.monotonic()
    pub.publish(msg)
    while time.monotonic()-t0 < 25 and system.poll() is None:
        if rows and math.hypot(rows[-1][1]+2.26,rows[-1][2]-7.76)<.1: break
        time.sleep(.01)
    if not plans: raise RuntimeError('no trajectory from native planner')
finally:
    if rospy.core.is_initialized(): rospy.signal_shutdown('end private simulation')
    if system and system.poll() is None:
        system.send_signal(signal.SIGINT)
        try: system.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(system.pid,signal.SIGTERM)
            system.wait(timeout=6)
    (base/'plans.json').write_text(json.dumps(plans))
    (base/'poses.json').write_text(json.dumps(rows))
    report = dict(master=os.environ['ROS_MASTER_URI'], plans=len(plans),
                  poses=len(rows),first_plan_ms=1000*plans[0]['wall_s'] if plans else None,
                  elapsed_s=rows[-1][0] if rows else None,
                  final_pose=rows[-1][1:4] if rows else None,
                  final_error_m=math.hypot(rows[-1][1]+2.26,rows[-1][2]-7.76) if rows else None)
    print(report)
    (base/'report.json').write_text(json.dumps(report,indent=2))
