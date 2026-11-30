# Autonomous Humanoid Manipulation & Inspection Workcell (`humanoid_workcell`)

![Humanoid Workcell](assets/humanoid_workcell.gif)

`humanoid_workcell` is the flagship all-milestone demonstration for `mujoco-mac-metal`, integrating **every native Metal physics milestone (`005`–`020`)** in a single closed-loop simulation on `integrated_scalable_v1` with `PYTORCH_ENABLE_MPS_FALLBACK=0`.

## Integrated Feature Coverage (`005`–`020`)

| Milestone | Native Subsystem Exercised in `humanoid_workcell` |
|---|---|
| `005`–`008` | Full articulated humanoid (adapted from `model/humanoid/humanoid.xml`) + workcell mechanisms (`nq=66`, `nv=63`, `nu=15`, `na=7`, `ntree=14`) spanning `free`, `ball`, `hinge`, and `slide` joints plus a `mocap` target beacon |
| `009` | Passive joint/tendon springs & damping, `gravcomp="1"` overhead camera gimbal, and generalized disturbance impulses |
| `010` | Stateful `filterexact` manipulation-arm servos, trunk/leg posture `<motor>` drives, `<fixed>` hamstring tendons, and a `<spatial>` pulley return cable |
| `011`–`013` | Broadphase + narrowphase across `plane`, `box`, `sphere`, `capsule`, `cylinder`, `ellipsoid`, convex `mesh` guide wedge, `hfield` relief pad, and bundled `mujoco.sdf.gear` precision workpiece |
| `014` | Elliptic frictional `Newton` solver with joint limits, `frictionloss`, and a `<connect>` torso-stabilizer equality constraint |
| `015` | Ambient air fluid medium (`density="1.2"`, `viscosity="0.00002"`) inertia-box drag + stateful actuator activation integration |
| `016` | Multi-stage `POS`/`VEL`/`ACC` sensors: `16 x 12` (`192`-ray) optical `rangefinder` depth camera, torso IMU (`framepos`, `framelinvel`, `gyro`, `accelerometer`), wrist `force`/`torque` wrench sensors, and bundled `mujoco.sensor.touch_grid` (`3 x 3 x 3`) tactile palm array |
| `017` | Scalable capacities (`nv=63 > 32`), automatic sparse CSR constraint Jacobians (`jacobian="auto"`), component block-sparse mass, and native island sleep/wake (`spare_roller` damps to sleep after 11 steps and wakes on mid-episode impulse with zero tree-state mismatches) |
| `018` | Native `MetalFlex` 1D deformable overhead power/telemetry umbilical cable (`<flexcomp type="grid" count="10 1 1" dim="1">`) draped between the gantry post and camera boom (`0.444 m` dynamic excursion) |
| `019`–`020` | Split-step closed-loop control (`mj_step1` -> GPU sensor feedback -> `mj_step2`), post-episode `mj_sensorPos` / `mj_rnePostConstraint` / `mj_inverse` / `mj_compareFwdInv` verification, bundled compiled plugins (`mujoco.pid`, `mujoco.sdf.gear`, `mujoco.sensor.touch_grid`), bitwise-exact mid-episode `snapshot`/`restore` replay, and packaged `mujoco-metal demo humanoid_workcell` CLI execution |

## Recorded 75-Step Qualification Summary

Across 75 closed-loop split steps (`0.150 s` simulated time) on Apple Silicon Metal (`PYTORCH_ENABLE_MPS_FALLBACK=0`) against pinned CPU MuJoCo 3.10.0, with automated `< 2.0 mm` pairwise narrowphase clipping verification across all visible geoms:

- **Generalized coordinates & velocities:** `max |dqpos| = 1.45e-7` (`0.00015 mm`), `max |dqvel| = 4.18e-6`, `max |dact| = 2.49e-7`
- **Multi-stage sensors:** mid-step kinematic `POS`/`VEL` `max |dsensor| = 3.32e-6`, full-step `POS`/`VEL`/`ACC` + `16 x 12` optical depth + `touch_grid` `max |dsensor| = 3.12e-4`
- **Inverse & post-constraint RNE queries:** `max |dqfrc_inverse| = 1.66e-5`, relative `cfrc_ext` trajectory drift `3.51e-5` (`0.0035%`)
- **Sleep/wake & checkpoint replay:** `spare_roller` sleep (`True`) and wake (`True`) with `0` tree-state mismatch steps and bitwise-exact 15-step `snapshot`/`restore` replay (`True`)

## Running the Showcase

```bash
# Headless native Metal qualification + parity & checkpoint replay check
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal demo humanoid_workcell --mode metal --headless --check --steps 75

# Record composite scene + live 16x12 optical depth HUD GIF
PYTORCH_ENABLE_MPS_FALLBACK=0 python metal/examples/humanoid_workcell.py \
  --mode metal --headless --check --steps 75 \
  --record metal/examples/assets/humanoid_workcell.gif
```
