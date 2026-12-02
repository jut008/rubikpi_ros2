"""
Simulated checks of the HW5 behaviors (no robot needed):
    cd robot_control && python3 test/test_hw5_coverage.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from robot_control.hw4_planning import load_params  # noqa: E402
from robot_control.hw5_coverage import CoverageController, make_world  # noqa: E402
from robot_control.hw5_sim import CONFIG, simulate  # noqa: E402

SURE = (0.02, 0.02, 0.03)


def controller():
    p = load_params(CONFIG)
    return CoverageController(make_world(p), p)


def test_priorities():
    c = controller()
    assert c.decide((0.5, 0.5, 0.0), SURE, 0, 0).behavior == 'SWEEP'
    assert c.decide((0.1, 1.5, math.pi), SURE, 0, 0).behavior == 'AVOID'
    c.blind = 99                                     # RELOCALIZE outranks AVOID
    assert c.decide((0.1, 1.5, math.pi), SURE, 0, 0).behavior == 'RELOCALIZE'
    assert c.decide((0.1, 1.5, math.pi), SURE, 1e9, 0).behavior == 'FINISH'


def test_avoid_always_moves_inward():
    for k in range(24):
        c = controller()
        x, y, th = 0.12, 1.5, k * math.pi / 12
        for _ in range(20):
            a = c.decide((x, y, th), SURE, 0, 0)
            if a.behavior != 'AVOID':
                break
            if a.kind == 'turn':
                th += a.value
            else:
                assert a.value * math.cos(th) > 0
                x, y = x + a.value * math.cos(th), y + a.value * math.sin(th)
        else:
            raise AssertionError('never got back inside')


def test_sweep_covers_and_stays_inside():
    for seed in range(10):
        robot, _, rows, reason = simulate(load_params(CONFIG), seed)
        m = robot.stats(rows)
        print(f'seed {seed}: {100 * m["reachable"]:.0f}% true coverage, gap to the edge '
              f'{100 * m["edge"]:.1f} cm, {reason}')
        assert m['reachable'] > 0.85 and m['edge'] > 0


def test_recovers_from_a_shove():
    for seed in range(10):
        robot, _, rows, reason = simulate(load_params(CONFIG), seed, kidnap=(120, 0.3, 0.0, 0.5))
        x, y, _ = robot.true
        err = math.hypot(rows[-1][1] - x, rows[-1][2] - y)
        print(f'shoved, seed {seed}: final pose error {100 * err:.1f} cm, {reason}')
        assert err < 0.20


if __name__ == '__main__':
    test_priorities()
    test_avoid_always_moves_inward()
    test_sweep_covers_and_stays_inside()
    test_recovers_from_a_shove()
    print('all passed')
