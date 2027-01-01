"""Standalone RViz 1 viewer for read-only MF13 replay. No TF or motion commands."""
import argparse
import json
from math import cos, sin, pi
from pathlib import Path
import signal
import time

from PyQt5 import QtCore as C, QtWidgets as W
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker as M, MarkerArray
import rospy
from rviz import bindings as rviz

RED, TEAL, GOLD = 'ff7969', '3ce3c0', 'ffca64'
STATIC, MOTION = '/mf13/scene', '/mf13/motion'


def color(code, a=1.):
    return ColorRGBA(*(int(code[i:i+2], 16)/255. for i in (0, 2, 4)), a)


def transform(xy, pose):
    x, y, a = pose
    c, s = cos(a), sin(a)
    return [(x + c*i - s*j, y + s*i + c*j) for i, j in xy]


class Layer:
    def __init__(self, clear=False):
        self.msg = MarkerArray()
        if clear:
            self.add(M.LINE_LIST, 'ffffff').action = M.DELETEALL

    def add(self, kind, rgb, xy=(), z=0., alpha=1., width=1.):
        m = M()
        m.header.frame_id = "mf13_view"
        m.ns = "replay"
        m.id = len(self.msg.markers)
        m.type = kind
        m.pose.orientation.w = 1
        m.scale.x = m.scale.y = m.scale.z = width
        m.color = color(rgb, alpha)
        m.points = [Point(x, y, z) for x, y in xy]
        self.msg.markers.append(m)
        return m


class Player(W.QWidget):
    def __init__(self, cases, index):
        super().__init__()
        self.setWindowTitle("MF13   •   RViz   |   连续扫掠体轨迹修复   ·   离线回放")
        self.cases = cases
        self.map_pub = rospy.Publisher(STATIC, MarkerArray, queue_size=1, latch=True)
        self.pose_pub = rospy.Publisher(MOTION, MarkerArray, queue_size=1, latch=True)
        box = W.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.setObjectName("player")
        self.setStyleSheet("""
            QWidget#player {background: #101a29;}
            QFrame#strip {background:#19273b;}
            QFrame#strip QLabel, QComboBox, QPushButton, QCheckBox {
              font: 15px "Noto Sans CJK SC"; color:#ebf4ff;}
            QComboBox, QPushButton {background:#293e58; border:1px solid #426181;
              border-radius:5px; padding:5px 11px;}
            QComboBox QAbstractItemView {background:#233953; color:#fff; selection-background-color:#127c78;}
            QPushButton:hover {background:#345475;}
            QPushButton#play {background:#147466; border:1px solid #2b9789;}
            QSlider::groove:horizontal {height:5px; background:#415873;}
            QSlider::sub-page:horizontal {background:#3ce3c0;}
            QSlider::handle:horizontal {background:#e0fff8; width:14px; margin:-5px 0; border-radius:7px;}
        """)
        def strip():
            panel = W.QFrame()
            panel.setObjectName("strip")
            line = W.QHBoxLayout(panel)
            line.setContentsMargins(18, 9, 18, 9)
            line.setSpacing(14)
            box.addWidget(panel)
            return line

        top = strip()
        top.addWidget(W.QLabel('<b style="color:#58e1cd">MF13</b>　轨迹修复'))
        self.select = W.QComboBox()
        self.select.addItems([f"{n+1:02d}   {s['title']}" for n, s in enumerate(cases)])
        self.select.setCurrentIndex(index)
        self.select.setMinimumWidth(315)
        top.addWidget(self.select)
        self.method = W.QComboBox()
        top.addWidget(self.method)
        top.addStretch()
        self.info = W.QLabel()
        top.addWidget(self.info)
        self.frame = rviz.VisualizationFrame()
        self.frame.setSplashPath("")
        self.frame.initialize()
        cfg = rviz.Config()
        rviz.YamlConfigReader().readFile(cfg, str(Path(__file__).with_name('preview.rviz')))
        self.frame.load(cfg)
        self.frame.setMenuBar(None)
        self.frame.setStatusBar(None)
        self.frame.setHideButtonVisibility(False)
        for bar in self.frame.findChildren(W.QToolBar):
            bar.hide()
        box.addWidget(self.frame, 1)
        legend = strip()
        self.original, self.repaired = W.QLabel(), W.QLabel()
        legend.addWidget(self.original, 1)
        legend.addWidget(self.repaired, 1)
        self.dual = W.QCheckBox('左右对照')
        self.sweep = W.QCheckBox('扫掠轮廓')
        self.sweep.setChecked(True)
        legend.addWidget(self.dual)
        legend.addWidget(self.sweep)
        fit = W.QPushButton('视角复位')
        legend.addWidget(fit)
        controls = strip()
        self.play = W.QPushButton()
        self.play.setObjectName("play")
        self.play.setFixedWidth(85)
        controls.addWidget(self.play)
        jump = W.QPushButton("定位冲突")
        controls.addWidget(jump)
        self.slider = W.QSlider(C.Qt.Horizontal)
        controls.addWidget(self.slider, 1)
        self.clock = W.QLabel()
        self.clock.setMinimumWidth(152)
        controls.addWidget(self.clock)
        self.speed = W.QComboBox()
        self.speed.addItems(["0.5 ×", "1 ×", "2 ×", "3 ×", "4 ×"])
        self.speed.setCurrentIndex(3)
        controls.addWidget(self.speed)
        self.auto = W.QCheckBox("自动换例")
        self.auto.setChecked(True)
        controls.addWidget(self.auto)
        self.select.activated.connect(lambda: self.auto.setChecked(False))
        self.select.activated.connect(self.choose)
        self.method.activated.connect(lambda: self.auto.setChecked(False))
        self.method.activated.connect(self.use_method)
        fit.clicked.connect(self.fit)
        self.dual.clicked.connect(self.redraw)
        self.sweep.clicked.connect(self.redraw)
        self.play.clicked.connect(self.toggle)
        self.slider.sliderPressed.connect(lambda: self.set_play(False))
        self.slider.valueChanged.connect(self.seek)
        jump.clicked.connect(self.jump)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.choose(index)
        self.timer.start(33)
        C.QTimer.singleShot(300, self.fit)

    def choose(self, i):
        self.select.setCurrentIndex(i)
        self.data = self.cases[i]
        self.duration = self.data['seconds']
        self.method.clear()
        self.method.addItems([x for x in self.data['paths'] if x != 'Input'])
        self.method.setCurrentIndex(self.method.count() - 1)
        self.dual.setChecked(self.data['span'][0] / self.data['span'][1] < 1.6)
        self.t = 0.
        self.slider.setRange(0, round(self.duration * 1000))
        self.set_play(True)
        self.use_method()

    def use_method(self):
        key = self.method.currentText()
        entry = self.data['paths'][key]
        solver = ("B3 → B4" if entry['fallback'] else "B3 直接通过") if key == 'C1' else key
        self.info.setText(f"{self.data['uid']}　 ·　 {solver}　{entry['ms']:.2f} ms　 ·　"
                          f"<b style='color:#{TEAL}'>已证 {'110' if entry['p110'] else '90'} mm</b>")
        self.redraw()

    def fit(self):
        view = self.frame.getManager().getViewManager().getCurrent()
        w, h = self.extent
        s = min(self.frame.width()/w, self.frame.height()/h)*.95
        for k,v in (('Scale',s), ('Angle',0.), ('X',0.), ('Y',0.)):
            view.subProp(k).setValue(v)

    def redraw(self):
        d = self.data
        w, h = d['span']
        side = self.dual.isChecked()
        self.extent = (2*w + .4 if side else w, h)
        r = d['cell']
        draw = Layer(clear=True)
        # Show two exact copies, shifted only for display. Clip map cells to each panel.
        self.tracks = []
        for i, (name, rgb) in enumerate((('Input', RED), (self.method.currentText(), TEAL))):
            dx = (i-.5)*(w+.4) if side else 0.
            ox, oy = dx-d['mid'][0], -d['mid'][1]
            left, bottom = max(ox, dx-w/2), max(oy, -h/2)
            right, top = min(ox+d['size'][0], dx+w/2), min(oy+d['size'][1], h/2)
            if side or not i:
                grid = []
                for a,b in d['cells']:
                    x,y = a+ox,b+oy
                    if x+r/2<left or x-r/2>right or y+r/2<bottom or y-r/2>top:
                        continue
                    if d['discs']:
                        ring = [(x+r/2*cos(k*pi/12), y+r/2*sin(k*pi/12)) for k in range(25)]
                        for p,q in zip(ring, ring[1:]):
                            grid.extend([(x,y),p,q])
                    else:
                        a1,b1 = max(left,x-r/2),max(bottom,y-r/2)
                        a2,b2 = min(right,x+r/2),min(top,y+r/2)
                        grid.extend([(a1,b1),(a2,b1),(a2,b2),(a2,b2),(a1,b2),(a1,b1)])
                if grid:
                    draw.add(M.TRIANGLE_LIST,'536981',grid)
                for x in (ox,ox+d['size'][0]):
                    if left <= x <= right:
                        draw.add(M.LINE_STRIP, 'adbfce', [(x,bottom),(x,top)], .01, width=.018)
                for y in (oy,oy+d['size'][1]):
                    if bottom <= y <= top:
                        draw.add(M.LINE_STRIP, 'adbfce', [(left,y),(right,y)], .01, width=.018)
            src = d['paths'][name]
            poses = [(x+ox,y+oy,a) for x,y,a in src['pose']]
            self.tracks.append((poses, src['gap'], rgb))
            path = [(x,y) for x,y,a in poses]
            if self.sweep.isChecked():
                ghosts = []
                for p in poses[::max(1,len(poses)//42)]:
                    body = transform(d['body'], p)
                    ghosts.extend(q for ab in zip(body,body[1:]+body[:1]) for q in ab)
                draw.add(M.LINE_LIST, rgb, ghosts, .025, .24, .012)
            # Omit duplicate zero-length links during in-place turns.
            keep = [path[0]]
            for p in path[1:-1]:
                if (p[0]-keep[-1][0])**2 + (p[1]-keep[-1][1])**2 > .012**2:
                    keep.append(p)
            if path[-1] != keep[-1]:
                keep.append(path[-1])
            draw.add(M.LINE_STRIP, rgb, keep, .04+.005*i, width=.03)
            draw.add(M.SPHERE_LIST, 'd0e4ff', path[:1], .055, width=.105)
            draw.add(M.SPHERE_LIST, GOLD, path[-1:], .055, width=.125)
        if side:
            draw.add(M.LINE_LIST, '334962', [(0,-h/2),(0,h/2)], .02, width=.012)
        self.map_pub.publish(draw.msg)
        self.fit()
        self.paint_pose()

    def paint_pose(self):
        motion = Layer()
        for i,(poses, gaps, rgb) in enumerate(self.tracks):
            k = min(len(poses)-1, round((len(poses)-1)*self.t/self.duration))
            pose = poses[k]
            body = transform(self.data['body'],pose)
            z = .075 + .04*i
            motion.add(M.TRIANGLE_LIST,rgb,transform(self.data['fill'],pose),z,.60)
            motion.add(M.LINE_STRIP,rgb,body+body[:1],z+.008,width=.023)
            motion.add(M.LINE_STRIP,rgb,transform(self.data['halo'],pose),z+.012,.8,.009)
            arrow = [(.157,0),(-.083,.084),(-.083,-.084)]
            motion.add(M.TRIANGLE_LIST,'ffffff',transform(arrow,pose),z+.019)
            label = self.repaired if i else self.original
            title = '修复后  ' + self.method.currentText() if i else '原轨迹'
            label.setText(f'<b style="color:#{rgb}">●　{title}</b>　当前帧间距 {gaps[k]*1000:.0f} mm')
        self.pose_pub.publish(motion.msg)
        self.clock.setText(f"{self.t:.2f}  /  {self.duration:.2f} s")

    def jump(self):
        gaps = self.tracks[0][1]
        idx = min(range(len(gaps)),key=gaps.__getitem__)
        self.set_play(False)
        self.slider.setValue(round(self.duration * 1000 * idx/(len(gaps)-1)))

    def toggle(self):
        self.set_play(not self.playing)

    def set_play(self, on):
        self.playing = on
        self.last = time.monotonic()
        self.play.setText('暂停' if on else '播放')

    def seek(self, ms):
        self.t = min(ms/1000., self.duration)
        self.paint_pose()

    def tick(self):
        if rospy.is_shutdown():
            self.close()
            return
        now = time.monotonic()
        if self.playing:
            self.t += min(.2, now-self.last)*float(self.speed.currentText().split()[0])
            if self.t > self.duration + 1.2:
                if self.auto.isChecked():
                    self.choose((self.select.currentIndex()+1)%len(self.cases))
                else:
                    self.t = 0.
            self.slider.blockSignals(True)
            self.slider.setValue(round(self.t*1000))
            self.slider.blockSignals(False)
            if self.t <= self.duration + .25:
                raw = self.t
                self.t = min(self.t,self.duration)
                self.paint_pose()
                self.t = raw
        self.last = now


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--case',type=int,choices=range(1,7),default=1)
    parser.add_argument('--test',action='store_true')
    args = parser.parse_args()
    app = W.QApplication([])
    rospy.init_node('mf13_playback',anonymous=True,disable_signals=True)
    player = Player(json.loads(args.archive.read_text()), args.case-1)
    player.resize(1380,870)
    player.move(110,60)
    player.show()
    signal.signal(signal.SIGINT, lambda *_: player.close())
    if args.test:
        def preview(i):
            if not (player.map_pub.get_num_connections() and player.pose_pub.get_num_connections()):
                raise RuntimeError("No RViz marker subscriber")
            png = args.archive.with_name(f"case-{i+1}.png")
            if not app.primaryScreen().grabWindow(int(player.winId())).save(str(png)):
                raise RuntimeError("Window capture failed")
            print("RViz", player.data["uid"], png)
            if i < len(player.cases) - 1:
                player.choose(i+1)
                player.jump()
                C.QTimer.singleShot(650, lambda: preview(i+1))
            else:
                player.close()
        C.QTimer.singleShot(1200, player.jump)
        C.QTimer.singleShot(2050, lambda: preview(args.case-1))
    app.exec_()
    rospy.signal_shutdown('closed')
