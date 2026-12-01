# Autonomous Humanoid Assembly & Inspection Workcell (`humanoid_workcell`)

![Humanoid Workcell](assets/humanoid_workcell.gif)

`humanoid_workcell` is the flagship all-milestone demonstration for `mujoco-mac-metal`, integrating **every native Metal physics milestone (`005`–`020`)** in one clear, bimanual simulation on `integrated_scalable_v1` with `PYTORCH_ENABLE_MPS_FALLBACK=0`:

- **Right station (SDF gear indexing):** The humanoid lowers its right hand onto the crank handle of a `22 cm` 12-tooth `mujoco.sdf.gear` wheel and sweeps across to crank the gear `~110°` on its rotary spindle.
- **Left station (PID belt shuttle & contact wake-up):** A horizontal belt-anchored `mujoco.pid` shuttle glides along its rail, physically colliding with a sleeping green workpiece (`ASLEEP` → `AWAKE`) and feeding it `12 cm` down the `mesh`-curbed track beside an `hfield` calibration pad as the left arm poises overhead.
- **Overhead gantry:** A `16 × 12` GPU `rangefinder` optical depth camera images the workspace in real time beside an under-beam 1D `flexcomp` power conduit.

## Integrated Feature Coverage (`005`–`020`)

| Milestone | Native Subsystem Exercised in `humanoid_workcell` |
|---|---|
| `005`–`008` | Full articulated humanoid (adapted from `model/humanoid/humanoid.xml`) + workcell mechanisms (`nq=66`, `nv=64`, `nu=15`, `na=7`, `ntree=16`) spanning `free`, `ball`, `hinge`, and `slide` joints plus a gantry `mocap` status beacon |
| `009` | Passive joint/tendon springs & damping and `gravcomp="1"` overhead camera gimbal |
| `010` | Stateful `filterexact` arm servos, trunk/leg posture `<motor>` drives, `<fixed>` hamstring tendons, and a horizontal `<spatial>` belt-return rail tendon |
| `011`–`013` | Broadphase + narrowphase across `plane`, `box`, `sphere`, `capsule`, `cylinder`, `ellipsoid`, convex `mesh` guide rail, `hfield` calibration pad, and bundled `mujoco.sdf.gear` wheel |
| `014` | Elliptic frictional `Newton` solver with joint limits, `frictionloss`, and a `<connect>` rear waist-harness stabilizer |
| `015` | Ambient air fluid medium (`density="1.2"`, `viscosity="0.00002"`) inertia-box drag + stateful actuator activation integration |
| `016` | Multi-stage `POS`/`VEL`/`ACC` sensors: `16 x 12` (`192`-ray) optical `rangefinder` depth camera, torso IMU (`framepos`, `framelinvel`, `gyro`, `accelerometer`), wrist `force`/`torque` wrench sensors, and bundled `mujoco.sensor.touch_grid` (`3 x 3 x 3`) palm array |
| `017` | Scalable capacities (`nv=64 > 32`), automatic sparse CSR constraint Jacobians (`jacobian="auto"`), component block-sparse mass, and native island sleep/wake (`spare_roller` damps to sleep at step 9 and wakes on shuttle contact at step 60 with zero tree-state mismatches) |
| `018` | Native `MetalFlex` 1D deformable under-beam power conduit (`<flexcomp type="grid" count="12 1 1" dim="1">`) with dual gantry pins (`0.355 m` dynamic excursion) |
| `019`–`020` | Split-step closed-loop control (`mj_step1` -> GPU sensor feedback -> `mj_step2`), post-episode `mj_sensorPos` / `mj_rnePostConstraint` / `mj_inverse` / `mj_compareFwdInv` verification, bundled compiled plugins (`mujoco.pid`, `mujoco.sdf.gear`, `mujoco.sensor.touch_grid`), bitwise-exact `snapshot`/`restore` replay, and automated `< 2.0 mm` all-geom 3D clipping verification |

## Recorded 210-Step (`0.840 s`) Qualification Summary

Across 210 closed-loop split steps (`0.840 s` simulated time) on Apple Silicon Metal (`PYTORCH_ENABLE_MPS_FALLBACK=0`) against pinned CPU MuJoCo 3.10.0:

- **Generalized coordinates & velocities:** `max |dqpos| = 2.21e-6` (`0.0022 mm`), `max |dqvel| = 1.62e-5`, `max |dact| = 6.39e-8`
- **Multi-stage sensors:** mid-step kinematic `POS`/`VEL` `max |dsensor| = 6.88e-6`, full-step `POS`/`VEL`/`ACC` + `16 x 12` optical depth + `touch_grid` `max |dsensor| = 6.39e-4`
- **Inverse & post-constraint RNE queries:** `max |dqfrc_inverse| = 6.92e-5`, relative `cfrc_ext` trajectory drift `8.27e-6` (`0.00083%`)
- **Sleep/wake, zero-clipping & checkpoint replay:** `spare_roller` sleep (`True`) and contact wake (`True`) with `0` tree-state mismatch steps, `< 1.0 mm` max contact overlap across all 47 geoms, and bitwise-exact 15-step `snapshot`/`restore` replay (`True`)

## Running the Showcase

```bash
# Quick 75-step headless native Metal parity, sleep/wake & checkpoint replay check
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal demo humanoid_workcell --mode metal --headless --check --steps 75

# Record full 210-step (109-degree gear crank + shuttle feed) composite GIF
PYTORCH_ENABLE_MPS_FALLBACK=0 python metal/examples/humanoid_workcell.py \
  --mode metal --headless --check --steps 210 \
  --record metal/examples/assets/humanoid_workcell.gif
```
