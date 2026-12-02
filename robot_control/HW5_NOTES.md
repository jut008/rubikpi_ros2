# HW5 coverage ("roomba"): notes

| file | what |
|---|---|
| `robot_control/hw5_coverage.py` | behaviors, arbiter, coverage grid (no ROS) |
| `robot_control/hw5_navigator.py` | ROS node; motors, camera and EKF update come from HW4 |
| `robot_control/hw5_sim.py` | same behaviors on a simulated robot |
| `robot_control/plot_hw5.py` | control-flow diagram, trajectory figures, video |
| `config/hw5_params.yaml` | all settings |
| `test/test_hw5_coverage.py` | simulated checks |

## 1. Environment
10 ft x 10 ft (3.048 m), origin at the SW corner. Three tags per side, as in the
figure, at 1, 5 and 9 ft. The figure repeats two landmark types (LM1/LM2); we use
12 different AprilTag IDs, so each sighting says exactly which landmark it is.

    north (W to E): 6, 2, 0      east (N to S): 4, 3, 9
    south (E to W): 8, 5, 10     west (S to N): 11, 1, 7

**These positions are nominal. Tape-measure the real ones and put them in
`tag_x` / `tag_y` before a run.**

## 2. Localization and virtual boundary
HW3 EKF with the tag map known in advance (as in HW4). It predicts from the motion
command, then corrects with the range and bearing of every tag in view. The robot
cannot sense walls, so the boundary is only a box in the map:

- soft box: center at least 0.27 m from the edge (robot radius 0.15 + 0.12). Lanes stay in it.
- hard box: 0.21 m (0.15 + 0.06). AVOID reacts outside it.

## 3. Behaviors (highest priority first)
| layer | active when | does |
|---|---|---|
| 4 FINISH | 97% of reachable cells covered, time/step limit, or lost | stop |
| 3 RELOCALIZE | 8 looks without an accepted tag, or position sd > 10 cm | turn 45 deg at a time until a tag is used. After a full circle with no tag: move 3 steps toward the center, look around once more, then stop |
| 2 AVOID | estimate outside the hard box | turn, drive or back up toward the inside |
| 1 SPOT | all lanes driven, missed cells left | drive to the spot that covers the most missed cells for the distance |
| 0 SWEEP | otherwise | back-and-forth lanes, at most 0.23 m apart |

`strategy: random` replaces SWEEP and SPOT with WANDER (straight, bounce at the
boundary) as a comparison.

A boundary guard on the output blocks any forward drive that would end outside the hard
box. RELOCALIZE outranks AVOID because avoiding a virtual wall from a wrong pose is
meaningless. If 3 looks in a row contain only rejected tags, the filter is wrong rather
than the tags, so the pose uncertainty is widened to let it recover (HW3 runs got
stuck this way).

## 4. Running on the robot
```bash
cd ~/ros2_ws && colcon build --packages-select robot_control && source install/setup.bash
# three terminals
ros2 launch robot_vision_camera robot_vision_camera.launch.py
ros2 run robot_control motor_control
ros2 run robot_control hw5_navigator --ros-args \
    --params-file ~/ros2_ws/src/rubikpi_ros2/robot_control/config/hw5_params.yaml
```
Start: robot center 1 ft from the W and S edges, facing north. Keep a hand near the
robot on the first run. A short first test: add `-p max_steps:=60`.

Then copy the log folder to `hw5_runs/` on the laptop and, from `robot_control/`:
```bash
python3 -m robot_control.plot_hw5 ../hw5_runs/hw5_sweep_<time> --video --out ../hw5_figures
```

## 5. Simulation
```bash
python3 -m robot_control.hw5_sim --out ../hw5_runs/sim_sweep
python3 -m robot_control.hw5_sim --strategy random --max-time 430 --out ../hw5_runs/sim_random
python3 -m robot_control.hw5_sim --trials 40
python3 test/test_hw5_coverage.py
python3 -m robot_control.plot_hw5 ../hw5_runs/sim_sweep ../hw5_runs/sim_random \
    --diagram --video --out ../hw5_figures
```
40 simulated runs each, coverage measured with the TRUE simulated path:

| | sweep | random bounce, same time |
|---|---|---|
| reachable area covered (mean / worst) | 95.9% / 91.3% | 69.0% / 56.1% |
| whole 10 x 10 ft covered (mean) | 83.5% | 59.9% |
| time | 433 s | 431 s |
| pose error (mean / worst moment) | 2.3 / 15.2 cm | 2.6 / 16.8 cm |
| smallest gap, robot edge to arena edge | 1.4 cm | 4.1 cm |

These are simulation results; the noise sizes are assumptions, not fits to our logs.

## Limits
- "Reachable" leaves out a strip of about 12 cm along the edges that the safety margin
  keeps the robot out of. That is why whole-area coverage tops out around 85%.
- "Covered" means under a 0.15 m radius circle around the robot center. If the robot's
  real cleaning width is smaller, lower `cover_radius` and `lane_spacing`.
- On the real robot, coverage is computed from the ESTIMATED path.
- The worst simulated run came within 1.4 cm of the edge. For real walls, raise `safety_margin`
  and `hard_margin`.
