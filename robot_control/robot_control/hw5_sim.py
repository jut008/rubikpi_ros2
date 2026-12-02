#!/usr/bin/env python3
"""
CSE 276A HW5: run the coverage behaviors on a simulated robot (no ROS).

    cd robot_control
    python3 -m robot_control.hw5_sim --out ../hw5_runs/sim_sweep
    python3 -m robot_control.hw5_sim --strategy random --out ../hw5_runs/sim_random
    python3 -m robot_control.hw5_sim --trials 20        # statistics only

The behaviors, EKF and parameters are the ones the robot uses. Simulated:
- motion: per-run calibration errors (distance, turn rate, curve) plus noise
  on every step, and the 20 Hz motor loop rounding the length of every turn;
- camera: range/FOV/view-angle limits, missed detections, range and bearing
  noise, and 1 cm (1-sigma) errors in the tape-measured tag positions.
The noise sizes are assumptions, not fits to logged data.
"""
import argparse
import math
import os

import numpy as np

from robot_control.ekf_slam import detection_to_range_bearing, wrap
from robot_control.hw4_planning import load_params
from robot_control.hw5_coverage import (CoverageController, CoverageGrid, make_known_map_ekf,
                                        make_world, run_mission, save_run)
from robot_control.slam_logs import write_csv

CONFIG = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                                       'config', 'hw5_params.yaml'))
MIN_TAG_DIST = 0.35         # m, closest detection in the HW3 logs was 0.39


class SimRobot:
    def __init__(self, p, world, seed):
        self.p, self.world = p, world
        self.rng = rng = np.random.default_rng(seed)
        self.ekf = make_known_map_ekf(p, world)
        self.true = np.array(world.start) + rng.normal(0, [0.02, 0.02, 0.03])
        self.scale_s = 1 + rng.normal(0, 0.04)
        self.scale_t = 1 + rng.normal(0, 0.05)
        self.curve = math.radians(p['drive_curve_deg_per_m'] + rng.normal(0, 4.0))
        true_tags = {t: (x + rng.normal(0, 0.01), y + rng.normal(0, 0.01), a)
                     for t, (x, y, a) in world.tags.items()}
        self.real_world = make_world(p)
        self.real_world.tags = true_tags
        self.grid = CoverageGrid(world, p)
        self.grid.mark(self.true[:2], self.true[:2])
        self.t = 0.0
        self.truth = []

    def now(self):
        return self.t

    def ok(self):
        return True

    def _move(self, ds, dth):
        a = self.true[:2].copy()
        thm = self.true[2] + dth / 2
        self.true += [ds * math.cos(thm), ds * math.sin(thm), dth]
        self.true[2] = wrap(self.true[2])
        if ds:
            self.grid.mark(a, self.true[:2])

    def do_turn(self, angle):
        rate = self.p['turn_rate_left' if angle > 0 else 'turn_rate_right']
        real = angle * self.scale_t * (1 + self.rng.normal(0, 0.05)) \
            + rate * self.rng.uniform(-0.025, 0.025)        # 20 Hz command loop
        self._move(0.0, real)
        self.ekf.predict(0.0, angle)
        self.t += abs(angle) / rate + self.p['settle_time'] + 0.15

    def do_drive(self, d):
        real = d * self.scale_s * (1 + self.rng.normal(0, 0.05))
        self._move(real, self.curve * real + self.rng.normal(0, 0.01))
        self.ekf.predict(d, math.radians(self.p['drive_curve_deg_per_m']) * d)
        self.t += abs(d) / self.p['drive_speed'] + self.p['settle_time'] + 0.15

    def sense(self):
        rng, (x, y, th) = self.rng, self.true
        used = rejected = 0
        for tid in self.real_world.visible_tags(x, y, th):
            tx, ty, _ = self.real_world.tags[tid]
            dx, dy = tx - x, ty - y
            fx = math.cos(th) * dx + math.sin(th) * dy
            ly = -math.sin(th) * dx + math.cos(th) * dy
            r, b = detection_to_range_bearing(fx, ly)
            if r < MIN_TAG_DIST or rng.random() < 0.10:
                continue
            res, _ = self.ekf.observe(tid, r + rng.normal(0, 0.01 + 0.02 * r),
                                      b + rng.normal(0, math.radians(1.5)))
            used += res == 'updated'
            rejected += res == 'rejected'
        self.t += 0.2                                      # wait for a frame + detection
        self.truth.append([self.t, *self.true, self.grid.fraction])
        return used, rejected

    def stats(self, rows):
        tr = np.array(self.truth)
        est = np.array([r[1:3] for r in rows], float)
        err = np.linalg.norm(tr[:, 1:3] - est, axis=1)
        edge = np.minimum(np.minimum(tr[:, 1], self.world.W - tr[:, 1]),
                          np.minimum(tr[:, 2], self.world.H - tr[:, 2])).min()
        return {'reachable': self.grid.fraction, 'arena': self.grid.fraction_arena,
                'time': self.t, 'err_mean': err.mean(), 'err_max': err.max(),
                'edge': edge - self.world.robot_radius}


def simulate(p, seed, log=lambda m: None, kidnap=None):
    """kidnap = (step, dx, dy, dtheta): shove the true robot at that step (for tests)."""
    world = make_world(p)
    robot, ctrl = SimRobot(p, world, seed), CoverageController(world, p)
    if kidnap:
        sense = robot.sense

        def shoved():
            if len(robot.truth) == kidnap[0]:
                robot.true += kidnap[1:]
            return sense()
        robot.sense = shoved
    rows, reason = run_mission(robot, ctrl, log)
    return robot, ctrl, rows, reason


def main():
    ap = argparse.ArgumentParser(description='HW5 coverage simulation')
    ap.add_argument('--config', default=CONFIG)
    ap.add_argument('--strategy', choices=['sweep', 'random'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-time', type=float)
    ap.add_argument('--out', default='hw5_sim_run')
    ap.add_argument('--trials', type=int, help='run this many seeds and print statistics')
    a = ap.parse_args()
    p = load_params(a.config)
    if a.strategy:
        p['strategy'] = a.strategy
    if a.max_time:
        p['max_time'] = a.max_time
    if a.trials:
        res = []
        print('seed  reachable%  arena%  time_s  pose_err_mean/max_cm  edge_gap_cm  ended')
        for s in range(a.trials):
            p['seed'] = s
            robot, ctrl, rows, reason = simulate(p, s)
            m = robot.stats(rows)
            res.append(list(m.values()))
            print(f'{s:4d}  {100 * m["reachable"]:9.1f}  {100 * m["arena"]:6.1f}  {m["time"]:6.0f}'
                  f'  {100 * m["err_mean"]:8.1f} / {100 * m["err_max"]:.1f}'
                  f'  {100 * m["edge"]:14.1f}  {reason}')
        r = np.array(res)
        print(f'mean true coverage {100 * r[:, 0].mean():.1f}% of reachable (worst '
              f'{100 * r[:, 0].min():.1f}%), {100 * r[:, 1].mean():.1f}% of arena, '
              f'{r[:, 2].mean():.0f} s; pose error mean {100 * r[:, 3].mean():.1f} cm, worst '
              f'{100 * r[:, 4].max():.1f} cm; smallest gap to the edge {100 * r[:, 5].min():.1f} cm')
        return
    p['seed'] = a.seed
    robot, ctrl, rows, reason = simulate(p, a.seed, log=print)
    m = robot.stats(rows)
    lines = save_run(a.out, p, ctrl, rows, reason, extra=[
        'SIMULATED run; compared with the true simulated pose:',
        f'true coverage: {100 * m["reachable"]:.1f}% of the reachable area, '
        f'{100 * m["arena"]:.1f}% of the whole area',
        f'pose error: mean {100 * m["err_mean"]:.1f} cm, max {100 * m["err_max"]:.1f} cm',
        f'closest the robot edge came to the arena edge: {100 * m["edge"]:.1f} cm'])
    write_csv(a.out, 'truth.csv', ['t', 'x', 'y', 'theta', 'coverage'], robot.truth)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
