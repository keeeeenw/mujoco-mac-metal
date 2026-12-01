# Autonomous Humanoid Assembly & Inspection Workcell (`humanoid_workcell`)

![Humanoid Workcell](assets/humanoid_workcell.gif)

`humanoid_workcell` is the flagship all-milestone demonstration for `mujoco-mac-metal`, integrating **every native Metal physics milestone (`005`–`020`)** in one clear, bimanual simulation on `integrated_scalable_v1` with `PYTORCH_ENABLE_MPS_FALLBACK=0`:

- **Right station (SDF gear indexing):** The humanoid lowers its right hand onto the middle shaft of the vertical crank handle on a `20 cm` 12-tooth `mujoco.sdf.gear` wheel and sweeps smoothly counterclockwise to crank the gear **`~140°`** on its rotary spindle while maintaining continuous flush contact through the final frame.
- **Left station (tethered scanner & PID shuttle wake-up):** An overhead 1D deformable `flexcomp` tool-balancer cord feeds down from a gantry strain-relief reel directly into the collar of a handheld optical inspection scanner gripped in the humanoid's left hand (`<connect>` equality), while a horizontal belt-anchored `mujoco.pid` shuttle collides with a sleeping green workpiece (`ASLEEP` → `AWAKE`) and feeds it down the `mesh`-curbed track beside an `hfield` calibration pad.
- **Overhead gantry:** A gravity-compensated `16 × 12` GPU `rangefinder` optical depth camera images the bimanual workspace in real time alongside a gantry status `mocap` beacon.

## Integrated Feature Coverage (`005`–`020`)

| Milestone | Native Subsystem Exercised in `humanoid_workcell` |
|---|---|
| `005`–`008` | Full articulated humanoid (adapted from `model/humanoid/humanoid.xml`) + workcell mechanisms (`nq=66`, `nv=64`, `nu=15`, `na=7`, `ntree=16`) spanning `free`, `ball`, `hinge`, and `slide` joints plus a gantry `mocap` status beacon |
| `009` | Passive joint/tendon springs & damping and `gravcomp="1"` overhead camera gimbal |
| `010` | Stateful `filterexact` arm servos, trunk/leg posture `<motor>` drives, `<fixed>` hamstring tendons, and a horizontal `<spatial>` belt-return rail tendon |
| `011`–`013` | Broadphase + narrowphase across `plane`, `box`, `sphere`, `capsule`, `cylinder`, `ellipsoid`, convex `mesh` guide rail, `hfield` calibration pad, and bundled `mujoco.sdf.gear` wheel |
| `014` | Elliptic frictional `Newton` solver with joint limits, `frictionloss`, rear waist-harness `<connect>`, and handheld scanner-to-cord `<connect>` equality constraints |
| `015` | Ambient air fluid medium (`density="1.2"`, `viscosity="0.00002"`) inertia-box drag + stateful actuator activation integration |
| `016` | Multi-stage `POS`/`VEL`/`ACC` sensors: `16 x 12` (`192`-ray) optical `rangefinder` depth camera, torso IMU (`framepos`, `framelinvel`, `gyro`, `accelerometer`), wrist `force`/`torque` wrench sensors, and bundled `mujoco.sensor.touch_grid` (`3 x 3 x 3`) palm array |
| `017` | Scalable capacities (`nv=64 > 32`), automatic sparse CSR constraint Jacobians (`jacobian="auto"`), component block-sparse mass, and native island sleep/wake (`spare_roller` damps to sleep and wakes on shuttle contact with zero tree-state mismatches) |
| `018` | Native `MetalFlex` 1D deformable overhead tool-balancer cord (`<flexcomp type="grid" count="11 1 1" dim="1">`) pinned to the gantry reel and physically tethered into the left-hand scanner (`0.781 m` cumulative dynamic excursion) |
| `019`–`020` | Split-step closed-loop control (`mj_step1` -> GPU sensor feedback -> `mj_step2`), post-episode `mj_sensorPos` / `mj_rnePostConstraint` / `mj_inverse` / `mj_compareFwdInv` verification, bundled compiled plugins (`mujoco.pid`, `mujoco.sdf.gear`, `mujoco.sensor.touch_grid`), bitwise-exact `snapshot`/`restore` replay, and permanent CI checks for `< 2.0 mm` all-geom clipping, `< 2.0 mm` cord tether attachment, monotonic cord profile, and `<= 1.0 mm` continuous crank contact |

## Recorded 210-Step (`0.840 s`) Qualification Summary

Across 210 closed-loop split steps (`0.840 s` simulated time) on Apple Silicon Metal (`PYTORCH_ENABLE_MPS_FALLBACK=0`) against pinned CPU MuJoCo 3.10.0:

- **Generalized coordinates & velocities:** `max |dqpos| = 4.03e-7` (`0.00040 mm`), `max |dqvel| = 1.96e-5`, `max |dact| = 1.74e-7`
- **Multi-stage sensors:** mid-step kinematic `POS`/`VEL` `max |dsensor| = 3.99e-6`, full-step `POS`/`VEL`/`ACC` + `16 x 12` optical depth + `touch_grid` `max |dsensor| = 1.27e-3`
- **Inverse & post-constraint RNE queries:** `max |dqfrc_inverse| = 2.83e-5`, relative `cfrc_ext` trajectory drift `3.16e-6` (`0.00032%`)
- **Sleep/wake, zero-clipping & checkpoint replay:** `spare_roller` sleep (`True`) and contact wake (`True`) with `0` tree-state mismatch steps, `< 2.0 mm` max overlap across all visible geoms, continuous middle-shaft crank contact through `+140°`, and bitwise-exact 15-step `snapshot`/`restore` replay (`True`)

## Running the Showcase

```bash
# Quick 75-step headless native Metal parity, sleep/wake & checkpoint replay check
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal demo humanoid_workcell --mode metal --headless --check --steps 75

# Record full 210-step (140-degree gear crank + tethered scanner + shuttle feed) composite GIF
PYTORCH_ENABLE_MPS_FALLBACK=0 python metal/examples/humanoid_workcell.py \
  --mode metal --headless --check --steps 210 \
  --record metal/examples/assets/humanoid_workcell.gif
```
