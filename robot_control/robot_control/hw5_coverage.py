#!/usr/bin/env python3
"""
CSE 276A HW5: coverage ("roomba") behaviors with a subsumption arbiter.

Every step the robot looks at its pose estimate and each behavior, from the
highest priority down, either proposes ONE motion or passes. The first
proposal wins and suppresses everything below it:

    4 FINISH      covered enough, out of time, or hopelessly lost -> stop
    3 RELOCALIZE  pose too uncertain -> turn toward where tags should be
    2 AVOID       outside the virtual boundary -> get back inside
    1 SPOT        lanes done, missed spots left -> drive to the best one
    0 SWEEP       drive back-and-forth lanes   (strategy "sweep")
      WANDER      drive straight, bounce off the boundary (strategy "random")

A boundary guard sits on the output: it inhibits any forward drive from
SPOT/SWEEP/WANDER that would END outside the hard boundary and turns the
robot toward the center instead.

The robot cannot sense walls. The boundary only exists in the map, so it is
only as good as the pose estimate. That is why RELOCALIZE outranks AVOID.

No ROS in here: hw5_navigator.py (robot) and hw5_sim.py (laptop) both run
this code through run_mission().
"""
import json
import math
import os
from collections import namedtuple

import numpy as np

from robot_control.ekf_slam import make_ekf, wrap
from robot_control.hw4_planning import World, point_segment_distance
from robot_control.slam_logs import write_csv

# kind: 'drive' (value = m, negative = backward), 'turn' (value = rad, + = left),
# 'stop' (value unused)
Action = namedtuple('Action', 'behavior kind value why')

TRAJ_HEADER = ['t', 'x', 'y', 'theta', 'sd_x', 'sd_y', 'sd_theta', 'behavior',
               'action', 'value', 'tags_used', 'tags_rejected', 'coverage']


def make_world(p):
    """HW4's World with no obstacles and no goal (HW5 has neither)."""
    return World(dict(p, obstacles=[], goal=list(p['start'])[:2]))


def make_known_map_ekf(p, world):
    """HW3 EKF started at the measured pose, with every tag at its measured position
    (small uncertainty), so sightings mostly correct the robot. Same idea as HW4."""
    ekf = make_ekf(p)
    ids = sorted(world.tags)
    n = 3 + 2 * len(ids)
    ekf.s = np.zeros(n)
    ekf.s[:3] = world.start
    var = np.full(n, float(p['tag_sigma']) ** 2)
    var[:3] = np.square([float(v) for v in p['start_sigma']])
    ekf.Sigma = np.diag(var)
    for k, tid in enumerate(ids):
        ekf.s[3 + 2 * k:5 + 2 * k] = world.tags[tid][:2]
    ekf.ids = ids
    return ekf


def pose_sd(ekf):
    return np.sqrt(np.maximum(np.diag(ekf.Sigma)[:3], 0.0))


class CoverageGrid:
    """Which floor cells the robot's footprint has passed over."""

    def __init__(self, world, p):
        self.res = float(p['cover_res'])
        self.r = float(p['cover_radius'])
        self.nx = int(round(world.W / self.res))
        self.ny = int(round(world.H / self.res))
        xs = (np.arange(self.nx) + 0.5) * world.W / self.nx
        ys = (np.arange(self.ny) + 0.5) * world.H / self.ny
        X, Y = np.meshgrid(xs, ys)
        self.cells = np.column_stack([X.ravel(), Y.ravel()])
        self.visits = np.zeros(len(self.cells), int)     # drives that covered the cell
        # reachable = the footprint can touch it while the center stays in the soft box
        m = world.r_inf
        near = np.column_stack([np.clip(self.cells[:, 0], m, world.W - m),
                                np.clip(self.cells[:, 1], m, world.H - m)])
        self.reachable = np.linalg.norm(self.cells - near, axis=1) <= self.r

    def mark(self, a, b):
        self.visits[point_segment_distance(self.cells, a, b) <= self.r] += 1

    def mark_drive(self, a, b, d):
        """Mark a drive of d meters from estimate a to estimate b. A much bigger jump is a
        localization correction, not floor the robot drove over: mark only the end."""
        self.mark(b if math.dist(a, b) > abs(d) + 0.10 else a, b)

    @property
    def fraction(self):
        """Covered share of the reachable cells."""
        return float((self.visits[self.reachable] > 0).mean())

    @property
    def fraction_arena(self):
        """Covered share of the whole area, including the strip by the edges."""
        return float((self.visits > 0).mean())

    def missed(self):
        return self.cells[self.reachable & (self.visits == 0)]


def sweep_waypoints(world, spacing):
    """North-south lanes from the corner nearest the start, working across the area."""
    m = world.r_inf
    n = int(math.ceil((world.W - 2 * m) / spacing - 1e-9)) + 1
    xs = np.linspace(m, world.W - m, n)
    y0, y1 = m, world.H - m
    if world.start[0] > world.W / 2:
        xs = xs[::-1]
    if world.start[1] > world.H / 2:
        y0, y1 = y1, y0
    out = []
    for x in xs:
        out += [(float(x), y0), (float(x), y1)]
        y0, y1 = y1, y0
    return out


class CoverageController:
    """The behaviors. decide() is called once per step and returns one Action."""

    def __init__(self, world, p):
        self.w, self.p = world, p
        self.grid = CoverageGrid(world, p)
        self.soft = world.r_inf
        self.hard = world.robot_radius + float(p['hard_margin'])
        if self.hard >= self.soft:
            raise ValueError('hard_margin must be smaller than safety_margin')
        self.step = float(p['drive_speed']) * float(p['step_time'])
        self.min_step = float(p['drive_speed']) * float(p['min_step_time'])
        self.rng = np.random.default_rng(int(p['seed']))
        self.sweep = p['strategy'] == 'sweep'
        if p['strategy'] not in ('sweep', 'random'):
            raise ValueError('strategy must be "sweep" or "random"')
        self.lanes = sweep_waypoints(world, float(p['lane_spacing'])) if self.sweep else []
        self.k = 0                        # next lane waypoint
        self.leg_start = tuple(world.start[:2])
        self.spot = None
        self.spot_from = None
        self.spot_steps = 0
        self.given_up = []                # spots that could not be reached
        self.blind = 0                    # looks since the last accepted tag
        self.rejects = 0                  # looks in a row with only rejected tags
        self.reloc_turns = 0
        self.reloc_moves = self.reloc_circles = 0
        self.reloc_dir = 0.0
        self.cooldown = 0

    # ---------------- bookkeeping from the sensors ----------------
    def sensed(self, used, rejected):
        self.blind = 0 if used else self.blind + 1
        if used:
            self.rejects = 0
        elif rejected:
            self.rejects += 1

    # ---------------- the arbiter ----------------
    def decide(self, pose, sd, t, n_steps):
        for behavior in (self.finish, self.relocalize, self.avoid, self.spot_fill,
                         self.sweep_lanes, self.wander):
            a = behavior(pose, sd, t, n_steps)
            if a is not None:
                return self.guard(pose, a)
        return Action('FINISH', 'stop', 0.0, 'nothing left to cover')

    def guard(self, pose, a):
        """Inhibit a drive that would end outside the hard boundary."""
        if a.kind != 'drive' or a.behavior == 'AVOID':
            return a
        if self.inside(self.ahead(pose, a.value), self.hard):
            return a
        to_center = wrap(math.atan2(self.w.H / 2 - pose[1], self.w.W / 2 - pose[0]) - pose[2])
        return self.turn('AVOID', to_center, f'{a.behavior} would cross the boundary')

    # ---------------- behaviors, highest priority first ----------------
    def finish(self, pose, sd, t, n_steps):
        p = self.p
        if self.grid.fraction >= p['target_coverage']:
            return Action('FINISH', 'stop', 0.0, 'target coverage reached')
        if t > p['max_time'] or n_steps >= p['max_steps']:
            return Action('FINISH', 'stop', 0.0, 'time or step limit')
        return None

    def relocalize(self, pose, sd, t, n_steps):
        p = self.p
        self.cooldown = max(0, self.cooldown - 1)
        blind = self.blind >= p['max_blind_steps']
        unsure = max(sd[0], sd[1]) > p['max_sd_pos']
        # once started, keep looking until a tag is accepted
        active = blind or (unsure and not self.cooldown) or (self.reloc_turns and self.blind)
        if not active:
            self.reloc_turns = self.reloc_moves = self.reloc_circles = 0
            return None
        if self.reloc_turns >= p['max_reloc_turns']:
            if not self.blind:
                self.reloc_turns, self.cooldown = 0, 10     # tags seen, just not precise: go on
                return None
            # a full circle without a tag: a blind spot. Move toward the center, look again.
            if self.reloc_moves < p['max_reloc_moves']:
                to_center = wrap(math.atan2(self.w.H / 2 - pose[1], self.w.W / 2 - pose[0])
                                 - pose[2])
                if abs(to_center) > 0.3:
                    return self.turn('RELOCALIZE', to_center, 'blind spot: face the center')
                self.reloc_moves += 1
                return Action('RELOCALIZE', 'drive', self.step, 'blind spot: move inward')
            if self.reloc_circles >= 1:
                return Action('FINISH', 'stop', 0.0, 'lost: no usable tag all the way around')
            self.reloc_circles, self.reloc_turns = 1, 1     # second and last circle
            return Action('RELOCALIZE', 'turn', self.reloc_dir, 'look around again')
        if self.reloc_turns == 0:
            # shorter way around to a view that should have tags in it
            def tags_after(k):
                return len(self.w.visible_tags(pose[0], pose[1],
                                               wrap(pose[2] + k * math.pi / 4)))
            best = min((k for k in (1, -1, 2, -2, 3, -3, 4)),
                       key=lambda k: (tags_after(k) == 0, abs(k), -tags_after(k)))
            self.reloc_dir = math.copysign(math.pi / 4, best)
        self.reloc_turns += 1
        why = 'no tag for a while' if self.blind else 'position uncertain'
        return Action('RELOCALIZE', 'turn', self.reloc_dir, why)

    def avoid(self, pose, sd, t, n_steps):
        if self.inside(pose, self.hard):
            return None
        x, y, th = pose
        ix, iy = self.clamp(x, y)
        err = wrap(math.atan2(iy - y, ix - x) - th)
        d = min(self.step, max(self.min_step, math.hypot(ix - x, iy - y)))
        if abs(err) < math.radians(50):
            return Action('AVOID', 'drive', d, 'outside the boundary')
        if abs(err) > math.radians(130):
            return Action('AVOID', 'drive', -d, 'outside the boundary, backing up')
        # sideways to the edge: turn whichever way ends up pointing straight in
        return self.turn('AVOID', err, 'outside the boundary')

    def spot_fill(self, pose, sd, t, n_steps):
        if not self.sweep or self.k < len(self.lanes):
            return None
        if self.spot is not None:
            self.spot_steps += 1
            if self.spot_steps > self.p['max_spot_steps']:
                self.given_up.append(self.spot)
                self.spot = None
            else:
                a = self.follow('SPOT', pose, self.spot_from, self.spot)
                if a is not None:
                    return a
                self.given_up.append(self.spot)        # visited: never pick it again
                self.spot = None
        self.spot = self.pick_spot(pose)
        if self.spot is None:
            return None
        self.spot_from, self.spot_steps = pose[:2], 0
        return self.follow('SPOT', pose, self.spot_from, self.spot)

    def pick_spot(self, pose):
        """Center position that covers the most missed cells per meter of driving."""
        missed = self.grid.missed()
        if len(missed) == 0:
            return None
        cands = np.unique(np.round(np.column_stack(self.clamp(missed[:, 0], missed[:, 1])), 4),
                          axis=0)
        gain = (np.linalg.norm(cands[:, None] - missed[None], axis=2) <= self.grid.r).sum(axis=1)
        dist = np.linalg.norm(cands - np.asarray(pose[:2]), axis=1)
        ok = (gain >= self.p['min_spot_cells']) & (dist > 0.06)
        for g in self.given_up:
            ok &= np.linalg.norm(cands - np.asarray(g), axis=1) > 0.04
        if not ok.any():
            return None
        score = np.where(ok, gain / (dist + 0.5), -1.0)
        return tuple(float(v) for v in cands[int(np.argmax(score))])

    def sweep_lanes(self, pose, sd, t, n_steps):
        while self.k < len(self.lanes):
            a = self.follow('SWEEP', pose, self.leg_start, self.lanes[self.k])
            if a is not None:
                return a
            self.leg_start = self.lanes[self.k]
            self.k += 1
        return None

    def wander(self, pose, sd, t, n_steps):
        if self.sweep:
            return None
        if self.inside(self.ahead(pose, self.step), self.soft) \
                or self.moving_inward(pose):
            return Action('WANDER', 'drive', self.step, 'straight ahead')
        to_center = math.atan2(self.w.H / 2 - pose[1], self.w.W / 2 - pose[0])
        goal = to_center + self.rng.uniform(-math.pi / 3, math.pi / 3)
        return self.turn('WANDER', wrap(goal - pose[2]), 'bounce off the boundary')

    # ---------------- motion helpers ----------------
    def turn(self, behavior, err, why):
        cap = math.radians(self.p['max_turn_step_deg'])
        return Action(behavior, 'turn', max(-cap, min(cap, err)), why)

    def follow(self, behavior, pose, a, b):
        """One motion along the line a -> b, aiming `lookahead` ahead on the line.
        None when b is reached (or passed)."""
        x, y, th = pose
        L = math.dist(a, b)
        near = math.hypot(b[0] - x, b[1] - y)
        if near < 0.05 or L < 1e-6:
            return None
        ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        s = (x - a[0]) * ux + (y - a[1]) * uy              # progress along the line
        if L - s < 0.04 and near < 0.15:
            return None
        s_aim = min(L, max(0.0, s) + self.p['lookahead'])
        gx, gy = a[0] + s_aim * ux, a[1] + s_aim * uy
        err = wrap(math.atan2(gy - y, gx - x) - th)
        if abs(err) > self.p['heading_tol']:
            return self.turn(behavior, err, f'face ({b[0]:.2f}, {b[1]:.2f})')
        d = min(self.step, max(self.min_step, near))
        return Action(behavior, 'drive', d, f'to ({b[0]:.2f}, {b[1]:.2f})')

    def ahead(self, pose, d):
        x, y, th = pose
        thm = th + 0.5 * math.radians(self.p['drive_curve_deg_per_m']) * d
        return x + d * math.cos(thm), y + d * math.sin(thm)

    def clamp(self, x, y):
        m = self.soft
        return np.clip(x, m, self.w.W - m), np.clip(y, m, self.w.H - m)

    def inside(self, pose, m):
        return m <= pose[0] <= self.w.W - m and m <= pose[1] <= self.w.H - m

    def moving_inward(self, pose):
        """Outside the soft box, but the next step brings the robot closer to it."""
        def out(q):
            cx, cy = self.clamp(q[0], q[1])
            return math.hypot(q[0] - cx, q[1] - cy)
        return out(self.ahead(pose, self.step)) < out(pose) - 0.02


def run_mission(robot, ctrl, log):
    """
    Sense -> decide -> act until FINISH. Returns (trajectory rows, reason).

    robot needs: ekf; now() seconds since the start; ok(); do_turn(rad) and
    do_drive(m), which also run the EKF prediction; sense() -> (used, rejected)
    tag counts after the EKF update.
    """
    ekf, rows = robot.ekf, []

    def record(a, used, rej):
        rows.append([robot.now(), *ekf.pose, *pose_sd(ekf), a.behavior, a.kind, a.value,
                     used, rej, ctrl.grid.fraction])

    used, rej = robot.sense()
    ctrl.sensed(used, rej)
    ctrl.grid.mark(ekf.pose[:2], ekf.pose[:2])
    record(Action('START', 'stop', 0.0, ''), used, rej)
    reason, last = 'interrupted', None
    try:
        while robot.ok():
            a = ctrl.decide(ekf.pose, pose_sd(ekf), robot.now(), len(rows))
            if a.behavior != last:
                log(f'=== {a.behavior}: {a.why} ===')
                last = a.behavior
            if a.kind == 'stop':
                reason = a.why
                break
            before = ekf.pose
            if a.kind == 'turn':
                robot.do_turn(a.value)
            else:
                robot.do_drive(a.value)
            used, rej = robot.sense()
            ctrl.sensed(used, rej)
            if ctrl.rejects >= ctrl.p['reject_streak']:
                # Tags are in view but none fit the estimate: the estimate is wrong, not
                # the tags. Widen the robot's uncertainty so the next sighting is accepted.
                log('  every tag rejected: widening the pose uncertainty')
                ekf.Sigma[:3, :3] += np.diag(np.square([0.3, 0.3, 0.4]))
                ctrl.rejects = 0
            x, y, _ = ekf.pose
            if a.kind == 'drive':
                ctrl.grid.mark_drive(before[:2], (x, y), a.value)
            record(a, used, rej)
            log(f'{len(rows):4d} {a.behavior:10s} {a.kind} '
                + (f'{math.degrees(a.value):+.0f} deg' if a.kind == 'turn' else f'{a.value:+.2f} m')
                + f' | tags {used} used {rej} rejected | ({x:.2f}, {y:.2f}, '
                  f'{math.degrees(ekf.pose[2]):+.0f} deg) | {100 * ctrl.grid.fraction:.0f}% covered')
    except KeyboardInterrupt:
        pass
    except Exception as e:                 # still return the rows, so the logs get saved
        reason = f'stopped by an error: {e}'
    log(f'Finished: {reason}. {100 * ctrl.grid.fraction:.1f}% of the reachable area, '
        f'{100 * ctrl.grid.fraction_arena:.1f}% of the whole area.')
    return rows, reason


def save_run(out, p, ctrl, rows, reason, extra=()):
    """trajectory.csv, params.json, summary.txt (input for plot_hw5.py)."""
    os.makedirs(out, exist_ok=True)
    write_csv(out, 'trajectory.csv', TRAJ_HEADER, rows)
    with open(os.path.join(out, 'params.json'), 'w') as f:
        json.dump({k: (list(v) if hasattr(v, '__len__') and not isinstance(v, str) else v)
                   for k, v in p.items()}, f, indent=2)
    driven = sum(abs(r[9]) for r in rows if r[8] == 'drive')
    turned = sum(abs(r[9]) for r in rows if r[8] == 'turn')
    steps = {}
    for r in rows[1:]:
        steps[r[7]] = steps.get(r[7], 0) + 1
    lines = [
        f'HW5 run {os.path.basename(out)}  strategy: {p["strategy"]}',
        f'ended: {reason}',
        f'estimated coverage: {100 * ctrl.grid.fraction:.1f}% of the reachable area, '
        f'{100 * ctrl.grid.fraction_arena:.1f}% of the whole area',
        f'{rows[-1][0] if rows else 0:.0f} s, {driven:.1f} m driven, '
        f'{math.degrees(turned):.0f} deg turned',
        'steps per behavior: ' + ', '.join(f'{k} {v}' for k, v in steps.items()),
        *extra,
    ]
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return lines
