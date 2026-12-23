"""在独立演示 master 上模拟 RViz 两个工具，验证目标变化、回放和无控制输出。"""

import rospy, time
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from visualization_msgs.msg import MarkerArray
from nav_msgs.msg import Path
from math import sin, cos, hypot

rospy.init_node("check_swept_interaction", anonymous=True)
p = rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=1)
q = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1)


def path():
    return rospy.wait_for_message("/isweep_planner/trajectory", Path, timeout=25)


def pose(msg, x, y, t):
    msg.header.frame_id = "map"
    msg.header.stamp = rospy.Time.now()
    a = msg.pose if isinstance(msg, PoseStamped) else msg.pose.pose
    a.position.x = x
    a.position.y = y
    a.orientation.z = sin(t / 2)
    a.orientation.w = cos(t / 2)
    return msg


first = path()
assert first.poses


def update(pub, msg, x, y, t):
    global first
    while not pub.get_num_connections():
        time.sleep(0.05)
    pub.publish(pose(msg, x, y, t))
    start = time.monotonic()
    while time.monotonic() - start < 30:
        tr = path()
        if tr.header.stamp != first.header.stamp:
            first = tr
            if tr.poses:
                point = tr.poses[0 if pub == p else -1].pose.position
                print(
                    "requested",
                    x,
                    y,
                    "actual",
                    point.x,
                    point.y,
                    "samples",
                    len(tr.poses),
                )
                assert hypot(point.x - x, point.y - y) < 0.005
                return
            raise RuntimeError("empty result")
        time.sleep(0.1)
    raise RuntimeError("no new trajectory")


update(q, PoseStamped(), 8.0, 6.0, 0.65)
update(p, PoseWithCovarianceStamped(), 1.4, 1.6, 0.65)
update(p, PoseWithCovarianceStamped(), 1.5, 1.5, 0.65)
update(q, PoseStamped(), 8.5, 6.5, 0.65)


def read():
    markers = rospy.wait_for_message(
        "/isweep_planner/swept", MarkerArray, timeout=4
    ).markers
    print(len(markers), markers[-1].text)
    return markers[-2].points[0]


time.sleep(0.3)
a = read()
time.sleep(0.45)
b = read()
assert hypot(a.x - b.x, a.y - b.y) > 0.001
assert not any(
    name in ["/cmd_vel", "/isweep_planner/local_cmd"]
    for name, _ in rospy.get_published_topics()
)
print("PASS")
