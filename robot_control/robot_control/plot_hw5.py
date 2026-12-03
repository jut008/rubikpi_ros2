#!/usr/bin/env python3
"""
CSE 276A HW5: control-flow diagram, trajectory figure and video from run logs
(real or simulated; a simulated run also has truth.csv).

    cd robot_control
    python3 -m robot_control.plot_hw5 --diagram --out ../hw5_figures
    python3 -m robot_control.plot_hw5 RUN_DIR [RUN_DIR2] --out ../hw5_figures [--video]

Writes control_flow.png, and for each run <run>_trajectory.png and (--video)
<run>.mp4. With two or more runs also coverage_over_time.png.
"""
import argparse
import csv
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                        # noqa: E402
import numpy as np                                     # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle   # noqa: E402

from robot_control.hw5_coverage import CoverageGrid, make_world    # noqa: E402
from robot_control.plot_hw4 import INK, INK_2, INK_3, SURFACE, draw_tags   # noqa: E402

# Fixed color per behavior. Relocalizing and avoiding are also marked by shape.
COLORS = {'SWEEP': '#2a78d6', 'WANDER': '#2a78d6', 'SPOT': '#eb6834',
          'AVOID': '#1baf7a', 'RELOCALIZE': '#4a3aa7', 'START': '#2a78d6'}
MARKERS = {'AVOID': 's', 'RELOCALIZE': '^'}
COVERED = np.array([0xd3, 0xe3, 0xf6]) / 255.0         # light blue: been there
UNREACHABLE = np.array([0xe9, 0xe8, 0xe2]) / 255.0     # the boundary keeps the robot out


def load_run(d):
    with open(os.path.join(d, 'params.json')) as f:
        p = json.load(f)
    with open(os.path.join(d, 'trajectory.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k not in ('behavior', 'action'):
                r[k] = float(r[k])
    truth = None
    if os.path.exists(os.path.join(d, 'truth.csv')):
        with open(os.path.join(d, 'truth.csv'), newline='') as f:
            truth = np.array([[float(v) for v in r.values()] for r in csv.DictReader(f)])
    return {'name': os.path.basename(os.path.normpath(d)), 'p': p, 'rows': rows,
            'truth': truth, 'world': make_world(p)}


def replay_marks(grid, rows, k):
    """Mark the floor covered by step k."""
    b = (rows[k]['x'], rows[k]['y'])
    if k == 0:
        grid.mark(b, b)
    elif rows[k]['action'] == 'drive':
        grid.mark_drive((rows[k - 1]['x'], rows[k - 1]['y']), b, rows[k]['value'])


def cover_image(grid):
    img = np.ones((len(grid.cells), 3)) * np.array(matplotlib.colors.to_rgb(SURFACE))
    img[~grid.reachable] = UNREACHABLE
    img[grid.visits > 0] = COVERED
    return img.reshape(grid.ny, grid.nx, 3)


def base(ax, run, grid):
    w, p = run['world'], run['p']
    im = ax.imshow(cover_image(grid), origin='lower', extent=(0, w.W, 0, w.H),
                   interpolation='nearest', zorder=1)
    ax.add_patch(Rectangle((0, 0), w.W, w.H, fill=False, ec=INK, lw=1.5, zorder=4))
    for m, ls in ((w.r_inf, '--'), (w.robot_radius + p['hard_margin'], ':')):
        ax.add_patch(Rectangle((m, m), w.W - 2 * m, w.H - 2 * m, fill=False, ec=INK_2, lw=1,
                               ls=ls, zorder=3))
    draw_tags(ax, w)
    ax.set_xlim(-0.12, w.W + 0.12)
    ax.set_ylim(-0.12, w.H + 0.12)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def legend(ax, run, names):
    for n in names:
        ax.plot([], [], color=COLORS[n], lw=2, marker=MARKERS.get(n), ms=7, label=n.lower())
    if run['truth'] is not None:
        ax.plot([], [], color=INK_3, lw=1, label='true path (simulated)')
    ax.plot([], [], color=INK_2, lw=1, ls='--', label='soft boundary (center)')
    ax.plot([], [], color=INK_2, lw=1, ls=':', label='hard boundary (center)')
    ax.add_patch(Rectangle((0, 0), 0, 0, fc=COVERED, label='covered'))
    ax.add_patch(Rectangle((0, 0), 0, 0, fc=UNREACHABLE, label='unreachable, not covered'))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=8)


def behaviors_used(rows):
    return [b for b in ('SWEEP', 'WANDER', 'SPOT', 'AVOID', 'RELOCALIZE')
            if any(r['behavior'] == b for r in rows)]


def draw_step(ax, rows, k):
    """The step from row k-1 to row k in its behavior's color."""
    a, b = rows[k - 1], rows[k]
    c = COLORS[b['behavior']]
    ax.plot([a['x'], b['x']], [a['y'], b['y']], color=c, lw=2, solid_capstyle='round', zorder=5)
    if b['behavior'] in MARKERS:
        ax.plot(b['x'], b['y'], MARKERS[b['behavior']], color=c, ms=7, mec=SURFACE, mew=1,
                zorder=5.5)


def fig_trajectory(run, out):
    rows, grid = run['rows'], CoverageGrid(run['world'], run['p'])
    for k in range(len(rows)):
        replay_marks(grid, rows, k)
    fig, ax = plt.subplots(figsize=(6.4, 7.2))
    base(ax, run, grid)
    if run['truth'] is not None:
        ax.plot(run['truth'][:, 1], run['truth'][:, 2], color=INK_3, lw=1, zorder=4.5)
    for k in range(1, len(rows)):
        draw_step(ax, rows, k)
    for r, name, mfc in ((rows[0], 'Start', SURFACE), (rows[-1], 'End', INK)):
        ax.plot(r['x'], r['y'], 'o', ms=9, mfc=mfc, mec=INK, mew=2, zorder=7)
        ax.annotate(name, (r['x'], r['y']), xytext=(9, 7), textcoords='offset points',
                    weight='bold', zorder=8,
                    bbox=dict(fc=SURFACE, ec='none', pad=1, alpha=0.85))
    sim = 'Simulated' if run['truth'] is not None else 'Robot'
    true = (f' (true: {100 * run["truth"][-1, 4]:.0f}%)' if run['truth'] is not None else '')
    ax.set_title(f'{sim} run, {run["p"]["strategy"]}: {100 * grid.fraction:.0f}% of the reachable '
                 f'area{true}\nin {rows[-1]["t"]:.0f} s', loc='left')
    legend(ax, run, behaviors_used(rows))
    fig.tight_layout()
    fig.savefig(os.path.join(out, run['name'] + '_trajectory.png'), dpi=180)
    plt.close(fig)


def fig_coverage(runs, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for run, c in zip(runs, ('#2a78d6', '#eb6834', '#1baf7a', '#4a3aa7')):
        t = [r['t'] for r in run['rows']]
        y = [100 * r['coverage'] for r in run['rows']]
        ax.plot(t, y, color=c, lw=2, label=run['name'])
        ax.annotate(f'{run["p"]["strategy"]} {y[-1]:.0f}%', (t[-1], y[-1]), xytext=(5, 0),
                    textcoords='offset points', va='center', color=INK)
    ax.set_xlim(0, 1.15 * max(r['rows'][-1]['t'] for r in runs))
    ax.set_ylim(0, 100)
    ax.grid(axis='y', color='#e4e3dd', lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('% of reachable area')
    ax.set_title('Estimated coverage over time', loc='left')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'coverage_over_time.png'), dpi=180)
    plt.close(fig)


def video(run, out, fps=20):
    rows, w = run['rows'], run['world']
    grid = CoverageGrid(w, run['p'])
    fig, ax = plt.subplots(figsize=(6.4, 7.2), dpi=120)
    im = base(ax, run, grid)
    legend(ax, run, behaviors_used(rows))
    body = Circle((0, 0), run['p']['cover_radius'], fc=INK, alpha=0.25, ec=INK, lw=1.5, zorder=8)
    ax.add_patch(body)
    nose, = ax.plot([], [], color=INK, lw=2, zorder=9)
    path, = ax.plot([], [], color=INK_3, lw=1, zorder=4.5)
    title = ax.set_title(' \n ', loc='left')
    fig.tight_layout()
    fig.canvas.draw()
    wd, ht = fig.canvas.get_width_height()
    wd, ht = wd // 2 * 2, ht // 2 * 2
    name = os.path.join(out, run['name'] + '.mp4')
    for codec in ('avc1', 'mp4v'):                     # H.264 if this machine has it
        vw = cv2.VideoWriter(name, cv2.VideoWriter_fourcc(*codec), fps, (wd, ht))
        if vw.isOpened():
            break
    else:
        raise RuntimeError('OpenCV cannot write mp4 here')
    for k, r in enumerate(rows):
        replay_marks(grid, rows, k)
        im.set_data(cover_image(grid))
        if k:
            draw_step(ax, rows, k)
        body.center = (r['x'], r['y'])
        tip = run['p']['cover_radius']
        nose.set_data([r['x'], r['x'] + tip * np.cos(r['theta'])],
                      [r['y'], r['y'] + tip * np.sin(r['theta'])])
        if run['truth'] is not None:
            path.set_data(run['truth'][:k + 1, 1], run['truth'][:k + 1, 2])
        sim = 'Simulation' if run['truth'] is not None else 'Robot (estimated pose)'
        title.set_text(f'{sim}, {r["t"]:.0f} s: {r["behavior"]}\n'
                       f'{100 * r["coverage"]:.0f}% of the reachable area covered, '
                       f'{r["tags_used"]:.0f} tags used')
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:ht, :wd, :3]
        for _ in range(1 if k < len(rows) - 1 else 2 * fps):      # hold the last frame
            vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    vw.release()
    plt.close(fig)


def fig_diagram(out):
    """Subsumption layers: sensing on the left, motors on the right."""
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 110)
    ax.set_ylim(3, 68)
    ax.axis('off')

    def box(x, y, w, h, head, text, color=INK_3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1',
                                    fc=SURFACE, ec=color, lw=2 if color != INK_3 else 1.2, zorder=3))
        ax.text(x + w / 2, y + h - 2.2, head, ha='center', va='center', weight='bold', zorder=4)
        ax.text(x + w / 2, y + (h - 3.4) / 2, text, ha='center', va='center', fontsize=8,
                color=INK_2, zorder=4, linespacing=1.35)

    def arrow(*pts):
        for a, b in zip(pts[:-2], pts[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=INK_2, lw=1.3, zorder=2)
        ax.annotate('', xy=pts[-1], xytext=pts[-2], zorder=2,
                    arrowprops=dict(arrowstyle='-|>', color=INK_2, lw=1.3, shrinkA=0, shrinkB=0))

    box(1, 44, 19, 10, 'Camera', 'AprilTag detection\n(ID, range, bearing)')
    box(1, 27, 19, 11, 'EKF localization', 'known tag map\npredict, then correct')
    box(1, 10, 19, 11, 'Coverage grid', '5 cm cells the robot\nhas passed over')
    arrow((10.5, 44), (10.5, 38))
    arrow((10.5, 27), (10.5, 21))
    ax.text(11.3, 24, 'pose', fontsize=8, color=INK_2, va='center')
    layers = [('4  FINISH', 'covered enough, out of time, or lost: stop', INK),
              ('3  RELOCALIZE', 'uncertain or no tags for 8 looks: turn to find tags', COLORS['RELOCALIZE']),
              ('2  AVOID', 'outside the hard virtual boundary: go back in', COLORS['AVOID']),
              ('1  SPOT', 'lanes done: drive to the best missed spot', COLORS['SPOT']),
              ('0  SWEEP  (or WANDER)', 'back-and-forth lanes (or straight + bounce)', COLORS['SWEEP'])]
    ys = [54, 43.5, 33, 22.5, 12]
    ax.plot([25, 25], [ys[-1] + 4, ys[0] + 4], color=INK_2, lw=1.3)
    for y in (32.5, 16):
        ax.plot([20, 25], [y, y], color=INK_2, lw=1.3)
    for (head, text, c), y in zip(layers, ys):
        box(30, y, 38, 8, head, text, c)
        arrow((25, y + 4), (30, y + 4))
    # each higher layer suppresses the output of the ones below it
    sx = 74
    for i, y in enumerate(ys):
        ax.plot([68, sx - (1.6 if i else 0)], [y + 4, y + 4], color=INK_2, lw=1.3, zorder=2)
        if i:
            ax.add_patch(Circle((sx, y + 4), 1.6, fc=SURFACE, ec=INK, lw=1.3, zorder=4))
            ax.text(sx, y + 4, 'S', ha='center', va='center', fontsize=8, weight='bold', zorder=5)
            arrow((sx, ys[i - 1] + (4 if i == 1 else 2.4)), (sx, y + 5.6))
    box(82, 11, 25, 10, 'Boundary guard', 'inhibits a drive that would end\noutside; turns to center instead',
        COLORS['AVOID'])
    arrow((sx + 1.6, 16), (82, 16))
    box(82, 33, 25, 10, 'Motors', 'one timed turn or 10 cm drive,\nthen stop and settle')
    arrow((94.5, 21), (94.5, 33))
    arrow((94.5, 43), (94.5, 64.5), (10.5, 64.5), (10.5, 54))
    ax.text(52, 65.2, 'next step: take a new picture (the EKF predicts from the motion command)',
            ha='center', va='bottom', fontsize=8, color=INK_2)
    ax.text(30, 5.5, 'S = suppress: the highest active layer wins and the layers below it are ignored.',
            fontsize=8.5, color=INK_2)
    fig.savefig(os.path.join(out, 'control_flow.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='HW5 figures and video')
    ap.add_argument('runs', nargs='*')
    ap.add_argument('--out', default='hw5_figures')
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--diagram', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.diagram:
        fig_diagram(a.out)
    runs = [load_run(d) for d in a.runs]
    for run in runs:
        fig_trajectory(run, a.out)
        if a.video:
            video(run, a.out)
    if len(runs) > 1:
        fig_coverage(runs, a.out)
    print(f'written to {os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
