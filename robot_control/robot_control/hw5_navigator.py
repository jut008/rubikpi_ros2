#!/usr/bin/env python3
"""
CSE 276A HW5: run the coverage behaviors (hw5_coverage.py) on the robot.

The motors, camera, tag detection and EKF update are inherited from the HW4
navigator. Only the decision making is new.

Needs (in other terminals):
    ros2 launch robot_vision_camera robot_vision_camera.launch.py
    ros2 run robot_control motor_control
Then:
    ros2 run robot_control hw5_navigator --ros-args \\
        --params-file ~/ros2_ws/src/rubikpi_ros2/robot_control/config/hw5_params.yaml

Ctrl+C stops the robot and still saves the logs to log_dir/hw5_<strategy>_<time>/.
Plot them with plot_hw5.py.
"""
import os
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import Float32MultiArray

from robot_control.hw4_navigator import DEFAULTS, OBS_HEADER, Hw4Navigator
from robot_control.hw5_coverage import (CoverageController, make_known_map_ekf, make_world,
                                        run_mission, save_run)
from robot_control.slam_logs import write_csv
from robot_control.tag_localization import TagDetector

MAX_MISSED_FRAMES = 3       # looks in a row without a camera frame before stopping


class Hw5Navigator(Hw4Navigator):
    def __init__(self):
        # Hw4Navigator.__init__ plans a path to a goal, which HW5 doesn't have.
        Node.__init__(self, 'hw5_navigator', allow_undeclared_parameters=True,
                      automatically_declare_parameters_from_overrides=True)
        given = {n: prm.value for n, prm in self.get_parameters_by_prefix('').items()
                 if n != 'use_sim_time'}
        self.p = {**DEFAULTS, 'log_dir': '~/hw5_logs', **given}
        for k in ('arena_size', 'start', 'tag_ids', 'lane_spacing', 'hard_margin'):
            if k not in self.p:
                raise RuntimeError(f'parameter "{k}" missing: run with --params-file hw5_params.yaml')
        self.setup()
        self.motor_pub = self.create_publisher(Float32MultiArray, 'motor_commands', 10)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(CompressedImage, self.p['image_topic'], self._img_cb, qos)
        self.create_subscription(CameraInfo, self.p['camera_info_topic'], self._info_cb, 10)
        self._frame = None
        self.K = self.D = None
        self.detector = TagDetector(float(self.p['tag_size']), self.p['tag_family'])

    def setup(self):
        p = self.p
        self.world = make_world(p)
        self.ctrl = CoverageController(self.world, p)
        self.ekf = make_known_map_ekf(p, self.world)
        self.cam_offset = (float(p['camera_offset_x']), float(p['camera_offset_y']))
        self.out = os.path.join(os.path.expanduser(p['log_dir']),
                                time.strftime(f'hw5_{p["strategy"]}_%Y%m%d_%H%M%S'))
        # used by the inherited turn / drive / look
        self.t0 = time.time()
        self.wp_index = 0
        self.dist_traveled = self.angle_turned = 0.0
        self.min_clearance = float('inf')
        self.events, self.traj, self.sightings = [], [], []
        self.missed_frames = 0

    # ---------------- what run_mission needs ----------------
    def now(self):
        return self.t()

    def ok(self):
        return rclpy.ok()

    def do_turn(self, angle):
        self.turn(angle)

    def do_drive(self, d):
        self.drive(abs(d) / self.p['drive_speed'], backward=d < 0)

    def detect_tags(self):
        dets = super().detect_tags()
        self.missed_frames = self.missed_frames + 1 if dets is None else 0
        if self.missed_frames >= MAX_MISSED_FRAMES:
            raise RuntimeError('camera stopped sending frames')    # blind = no boundary
        return dets

    def sense(self):
        n = len(self.sightings)
        used = self.look()
        return used, sum(s[8] == 'rejected' for s in self.sightings[n:])

    def run(self):
        self.wait_for_inputs()
        self.t0 = time.time()
        rows, reason = run_mission(self, self.ctrl, self.log)
        for line in save_run(self.out, self.p, self.ctrl, rows, reason):
            print(line)
        write_csv(self.out, 'observations.csv', OBS_HEADER, self.sightings)
        write_csv(self.out, 'events.csv', ['t', 'kind', 'a', 'b', 'c', 'd', 'e'], self.events)
        print(f'Saved logs to {self.out}')


def main(args=None):
    rclpy.init(args=args)
    node = Hw5Navigator()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        node.get_logger().error(f'Stopped: {e}')
    finally:
        try:
            node.stop()
        except Exception:
            pass
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
