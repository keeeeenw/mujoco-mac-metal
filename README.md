# MuJoCo Mac Metal

Experimental native Apple GPU physics for MuJoCo, maintained by
[keeeeenw](https://github.com/keeeeenw). This community project builds on
[Google DeepMind's MuJoCo](https://github.com/google-deepmind/mujoco) and adds an
optional [Metal package](metal/README.md). It is not an official MuJoCo release.

**Native stepping works for explicit, bounded model profiles. Full MuJoCo
Metal support remains a work in progress.** The ordinary MuJoCo build remains
available alongside the optional package.

## Our contributions

- **Native Metal physics pipeline:** model-derived forward kinematics, dense mass
  matrices and inertial/gravity bias, a dense Cholesky acceleration solve, and
  quaternion-aware semi-implicit Euler integration. Hinge, slide, ball and free
  joints are supported within the explicit `contact_free_euler_v1` profile.
- **Persistent GPU simulation state:** batched stepping without CPU physics or
  per-step host state readback, per-world failure handling, selected-row reset,
  and checkpoint ownership/restore. Host-side lifecycle utilities also cover
  model-constant recomputation and invalidation.
- **Expanded source coverage:** connect/weld equalities with runtime activation,
  per-environment mocap and keyframe/state restoration, stateful actuator families,
  spatial tendons with wrapping and site-only armature bias, and ball-joint limits.
  These features extend the bounded integrated Euler profile; they do not imply
  full MuJoCo compatibility.
- **Earlier baseline qualification:** **518 native GPU tests passed** in the recorded physics
  qualification, and **215 CPU tests passed** in its publication check
  (304 GPU-dependent checks skipped in the no-Torch environment). See the
  [validation results and limits](metal/QUALIFICATION.md) for test scope,
  reproducibility and outstanding checks.
- **Forces and controls:** explicit generalized-force and linear-damping support,
  plus bounded hinge/slide motors with clipping and disable flags. Separate
  profiles preserve the original unforced baseline.
- **Integrated physics on main:** `integrated_euler_v1` combines contacts,
  actuation, fixed tendons, passive forces, fluid drag, scalar joint constraints
  and sensor queries in one pipeline. Primitive collisions cover all nine valid
  pairs among planes, spheres, capsules and boxes, including multi-point manifolds.
- **Sliding, spinning and rolling friction:** contact dimensions 1/3/4/6 support
  pyramidal and elliptic cones, anisotropic coefficients and explicit contact
  pairs. Contact and joint constraints share one coupled solve, with independent
  force, residual, trajectory and failure-recovery checks. Try the new
  [Spin-and-Grip arcade](metal/examples/spin_and_grip.md).
- **Additional bounded profiles:** RK4 and implicitfast, springs and body forces,
  inertia-box fluid drag, fixed-tendon servos and selected sensor queries.
  See [precise coverage and limits](metal/DEVELOPMENT.md). Integrated physics and
  expanded primitive/friction support require the source checkout; they are not
  included in the published 0.4.0 wheel.
- **Tools and documentation:** creative simulation demos, capability inventory,
  runtime/shader provenance, Apple Silicon FAQ, and a portable benchmark runner.
- **Upstream regression coverage:** an `mj_setConst` inertial-update roundtrip test
  and documentation clarifying compiled simple-body/sparsity limitations.

These contributions implement and qualify existing dynamics and numerical
methods on Metal; MuJoCo's physics methods and PPO/RL algorithms are not our
inventions. See [LICENSE](LICENSE) and [Metal attribution](metal/NOTICE).

### Development coverage expansion

Current `main` includes the experimental development backend: component mass
factorization, scalable constraint workspaces, expanded forward/inverse and
state APIs, native extensions, additional collision families, and deformable
material/contact paths. It also includes source-precision and transactional
cache corrections, with regression tests preserving the original physics bounds.
The pinned catalogue covers 70 enum groups, 809 runtime binding fields and 317
free-function bindings; a matching inventory does not prove native execution.

**Milestone 005 is qualified: the pinned inventory and executable support
contract pass 1,292 targeted checks. Milestone 006 also qualifies state/model
lifecycle with 170 host and 191 native checks, a full crane demo and exact
checkpoint replay. Milestone 007 qualifies built-in actuation and rigid
transmissions with 181 host and 198 native checks, the complete muscle gripper
and exact replay. Milestone 008 qualifies spatial tendon mechanics with
113 host and 66 native checks, wrap transitions, complete drawbridge and exact
replay. Milestone 009 qualifies rigid constraint composition with 54 host and
76 native checks, the complete suspension platform and exact replay.
Milestone 010 qualifies the pinned analytic collision pair matrix, including
cylinder/ellipsoid geometry, contact forces, frictional impacts and exact replay.
The complete roller comparison and native Mac viewer pass.
Milestone 011 qualifies compiled convex mesh contact, imported OBJ/STL asset frames,
materials, full-mass forces, frictional impacts and exact checkpoint replay.
The complete assembly comparison and native Mac viewer pass.
Milestone 012 qualifies all six rigid heightfield partners, strict geometry and
full-mass forces, both CCD profiles, lifecycle/query contracts, and the complete
rover/replay/GIF/native Mac viewer. Its accepted shared reference convention and
compatibility limits are recorded in [qualification](metal/QUALIFICATION.md).
Milestone 013 qualifies signed-distance collision across plugin-free compiled
octrees, the five bundled analytic SDF providers, all eight rigid partners
(including Plane-SDF and Mesh-SDF), seam/singularity neighborhoods, full-mass
forces, true MPS fault isolation/repair, and the complete 900-step screw-chute
comparison, loaded replays, 1× force-overlay GIF and bounded native Mac viewer.
Milestone 014 qualifies the complete constraint solver and option matrix across
`PGS`, `CG` and `Newton`, pyramidal and elliptic cones, `condim` `1/3/4/6`,
`noslip` post-pass reconstruction across all three solvers, `mjENBL_DIAGEXACT`
exact constraint diagonal/impedance across dense and component mass routes,
`mjSTATE_WARMSTART` cost-gated retention and `mjDSBL_WARMSTART`, `mjDSBL_ISLAND`
multi-island vs monolithic parity, `iterations=0/1` budget boundaries, and the
complete 700-step friction carousel, loaded checkpoint replay and 1× comparison GIF.
Milestone 015 qualifies all four integrators (`Euler`, `RK4`, `implicitfast`,
`implicit`), velocity derivatives, inertia-box and per-geom ellipsoid fluid
(added-mass, Magnus/Kutta lift, blunt/slender/angular drag, and pinned
`implicitfast` ellipsoid fluid symmetrization), `mjSTATE_HISTORY` actuator/sensor
delay lines (`interp` `0/1/2`), fourth-order `RK4` refinement, and the complete
600-step tide-jellyfish comparison, loaded replay and 1× comparison GIF.
Milestone 016 qualifies complete `POS`/`VEL`/`ACC` sensor stages, spatial/frame/subtree/IMU/wrench/contact/energy/clock/magnetometer/camera/tactile/cutoff evaluation, standalone `mj_sensorPos`/`mj_sensorVel`/`mj_sensorAcc` stage isolation, independent `mj_geomDistance` and `mj_ray`/`mj_multiRay` queries across primitives, convex meshes, heightfields and SDF octrees, and the complete 600-step pinball inspection table, loaded replay and 1× comparison GIF.
Milestone 017 qualifies model-derived scalable capacities above historical ceilings (`nv > 64`, `npairs > 16`, `nslots > 24`, `nrows > 256`), component block-sparse mass and restarted-GMRES implicit operators, dense/CSR/`mjJAC_AUTO` packed constraint Jacobians across `PGS`/`CG`/`Newton`, candidate compaction and broadphase pruning, device-owned multi-tree sleep/wake scheduling (`sleep="init"`/`"allowed"`, 10-frame countdown, contact/force/equality wake, sensor refresh, and checkpoint replay), and the complete scalable marble factory and marble plinko comparisons and GIFs.
Milestone 018 qualifies native deformable (`flex` / `flexcomp`) simulation across 1D/2D/3D direct, trilinear (`Q1`) and quadratic (`Q2`) elements and shells, edge/stretch/bending/corotational-FE elasticity and damping, `mjEQ_FLEX`/`mjEQ_FLEXVERT`/`mjEQ_FLEXSTRAIN` equalities, rigid/mesh/heightfield/SDF/self/cross-flex contact narrowphase with dynamic BVH `mj_collideTree` traversal and 53-bit `filterFlexContacts` selection across dense and CSR Jacobians, explicit and implicit integrators, bitwise checkpoint replay/reset, and the 300-step deformable cable cradle comparison and GIF.
Milestone 019 qualifies public stage/split-step and query APIs (`mj_step1`/`mj_step2`, `mj_forwardSkip`, `mj_inverse`/`mj_inverseSkip`, `mj_compareFwdInv`, `mj_rne`/`mj_rnePostConstraint`, mass/Jacobian/spatial/ray/geom-distance queries, `mjd_transitionFD`/`mjd_inverseFD`, and `mj_getState`/`mj_setState` groups), native `NativePlugin` and `mjDYN_USER`/`mjGAIN_USER`/`mjBIAS_USER`/`mjSENS_USER` callback protocols, all eight pinned bundled plugins (`mujoco.pid`, `mujoco.elasticity.cable`, `mujoco.sensor.touch_grid`, and `mujoco.sdf.{bolt,bowl,gear,nut,torus}`), and the haptic calligraphy and optical inspection carousel comparisons and GIFs.
Milestone 020 qualifies cross-feature closure across 88 host and 70 native GPU checks, clean workspace-local wheel packaging and isolated-environment CLI/shader/demo execution across all 64 Metal shaders, reconciled support/coverage contracts, and the flagship 63-DOF autonomous humanoid manipulation and inspection workcell showcase. All 16 development milestones 005–020 are accepted.**
Inventory qualification does not establish native physics correctness. Earlier
bounded capabilities and selected development fixtures remain usable and retain
their passing checks. Further milestones are qualified individually, in order.
A general source-precision correction preserves native mass and bias operands
through dense/component execution and retained stages. The suspension comparison
now meets its original pose, stop-travel and geometry bounds. These results do
not qualify every solver/integrator combination or imply a performance gain.
See the [milestone status](metal/STATUS.md) and
[qualification record](metal/QUALIFICATION.md) for the tested scope and known failures.
The earlier host publication check passed **2,163 tests, with 1,615
native-dependent tests skipped**. More recent development corrections preserve
retained precision in inertial bias, inverse derivatives and elastic forces,
with independent trajectory, energy and lifecycle checks. The latest CPU
selection passed **3,008 tests, with 99 skipped** in its prepared development
environment. These are separate source/environment results, not a full GPU or
installed-wheel qualification. The development source has not been released
to PyPI.

Recent development corrections add independent publication of prepared sensor
stages and restore eligible free-body midpoint advancement on the component
implicitfast route. Newton/CG stopping now also follows MuJoCo when constraint
islands are disabled. Focused CPU-oracle, trajectory, rollback and replay checks
pass; these changes do not close the full milestones. See the
[API contracts](metal/API.md) and [qualification evidence](metal/QUALIFICATION.md).

Further corrections protect complete reset/keyframe/copy transactions, retain
sleeping pose precision, apply source sensor cutoffs and isolate invalid sensor
and typed-actuator extension outputs. A coherent affected selection passes
**1,100 checks**, followed by **495 checks** after the exact source port. These
overlapping checks cover native physics and host contracts; they are separate
from complete repository, installed-wheel and final demo qualification.

## Measured performance on M1 Max

For the contact-free four-DOF pendulum on an **M1 Max with 32 GB unified memory**,
200 steps at 524,288 environments took **18.905 s on eight-thread CPU rollout
versus 5.907 s on Metal: 3.20x faster**, reaching **17.75 million world-steps/s**.
CPU wins at small batches; gains level off at large batches. These measurements
belong to the recorded earlier backend; the source-precision correction has
not been rebenchmarked.

This is a short physics API benchmark, not a walking or PPO training result.
CPU rollout records float64 trajectories; Metal retains float32 device state.
Those different precision and output costs are included in the comparison.
[Complete results, raw trials and reproduction commands](metal/benchmarks/README.md)
explain the measurement boundaries.

## Install and check

In an isolated Python 3.12 environment, install the experimental release from PyPI:

```sh
python -m pip install mujoco-mac-metal
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal doctor --gpu
```

[Version 0.4.0](https://pypi.org/project/mujoco-mac-metal/0.4.0/) includes the
earlier bounded physics profiles. Existing installations can upgrade with
`python -m pip install --upgrade mujoco-mac-metal`. Clone the repository for
the demo scripts and assets using the [source setup](metal/INSTALL.md#development-source).
See [installation and diagnostics](metal/INSTALL.md) for requirements and status.

## Try the Mac demos

We built these demos to explore Metal physics on the Mac—give them a try!
Each guide includes runnable commands and an independent CPU MuJoCo comparison.
Use the current `main` checkout and the [demo/source setup](metal/INSTALL.md#development-source).
The integrated demos below, including the new crane, gripper and drawbridge,
require this source installation; the published 0.4.0 wheel is insufficient.
The repository contains the scripts, models and GIFs; the wheel contains the
physics package and its shaders.

The clips show actual simulation at a presentation playback rate, not measured
execution speed. Rendering uses MuJoCo OpenGL. Most examples offer headless
checks and GIF recording; interactive viewing is documented where available.
The [compact gallery](metal/examples/demo_gallery.md) maps each demo to its
physics capability.

### [Autonomous humanoid manipulation & inspection workcell](metal/examples/humanoid_workcell.md)

Our flagship all-milestone (`005`–`020`) showcase integrates an articulated
humanoid (adapted from `model/humanoid/humanoid.xml`) with a precision workcell
(`nq = 66`, `nv = 63`, `nu = 15`, `na = 7`, `ntree = 14`, `nplugin = 3`) on
`integrated_scalable_v1`: component block-sparse mass and automatic CSR
constraint Jacobians, elliptic frictional `Newton` contact across primitives, a
convex `mesh` guide wedge, an `hfield` relief pad and a bundled `mujoco.sdf.gear`
workpiece, stateful `filterexact` servos and `mujoco.pid` clamp control, a
`16 × 12` optical `rangefinder` depth camera and `mujoco.sensor.touch_grid` palm
array, island sleep/wake scheduling, a 1D deformable `flexcomp` umbilical cable,
and closed-loop split-step `mj_step1`/`mj_step2` control (`3.78e-5` max `qpos`
error and bitwise-exact checkpoint replay across 75 steps).

![Humanoid workcell: flagship all-milestone native Metal showcase](metal/examples/assets/humanoid_workcell.gif)

### [Haptic calligraphy](metal/examples/haptic_calligraphy.md)

A two-link arm draws a moving loop through a native Cartesian feedback force,
with measured world position, velocity and force shown in the scene. This
development demo exercises a FORCE extension and Jacobian-transpose projection.
Selected 120-step tests cover two worlds, checkpoint replay and partial reset;
the clip shows a separate 5,000-step native rollout with OpenGL rendering.

![Haptic calligraphy: native Metal physics](metal/examples/assets/haptic_calligraphy.gif)

### [Muscle-powered gripper](metal/examples/muscle_gripper.md)

A muscle-driven parallel-jaw gripper delivers a ball into a bin and places a capsule on a
pedestal, exercising stateful actuation and contact-rich manipulation. The guide
reports both successful behavior and numerical comparison boundaries.

![Muscle gripper: native Metal beside CPU MuJoCo](metal/examples/assets/muscle_gripper.gif)

### [Cable drawbridge](metal/examples/cable_drawbridge.md)

A winch hauls, releases and re-tensions a routed cable around a cylindrical
bollard and pulley, lifting a deck and its payload. This demonstrates spatial
tendon wrapping, spring/damping forces and a stateful actuator. The complete
1,400-step native run and constant-release counterfactual pass, with exact
checkpoint replay during slack and re-haul. Its default soft-contact impact
compression is documented in the guide; this is a bounded source qualification.

![Cable drawbridge: native Metal beside CPU MuJoCo](metal/examples/assets/cable_drawbridge.gif)

### [Magnetic crane](metal/examples/magnetic_crane.md)

A prescribed mocap hook carries welded cargo and releases it into a bin,
combining mocap inputs, runtime equality activation and keyframe reset.

![Magnetic crane: native Metal beside CPU MuJoCo](metal/examples/assets/magnetic_crane.gif)

### [Latch-and-release cargo bridge](metal/examples/cargo_bridge.md)

Two connected deck sections release a weld brace and settle onto a solid stop
while carrying a payload, exercising coupled connect/weld constraints and contact dynamics.

![Cargo bridge: native Metal beside CPU MuJoCo](metal/examples/assets/cargo_bridge.gif)

### [Suspension platform](metal/examples/suspension_platform.md)

A cable-supported platform and payload exercise tendon constraints and
ball-joint limits. See the guide for the bounded configuration and comparison.

![Suspension platform: native Metal beside CPU MuJoCo](metal/examples/assets/suspension_platform.gif)

### [Eccentric roller workshop](metal/examples/eccentric_roller.md)

A cylinder rolls and two ellipsoids slide down a tilted table into separate
catch bins. The complete 900-step native/CPU comparison meets the original
sorting and pose bounds, with exact checkpoint replay during loaded motion.
The clip runs at 1× simulated time; the guide documents compliant contact
compression and the prescribed lanes and friction settings.

![Eccentric roller workshop: native Metal beside CPU MuJoCo](metal/examples/assets/eccentric_roller.gif)

### [Clockwork parcel sorter](metal/examples/clockwork_parcel_sorter.md)

Real box parcels, capsule rollers, and swinging diverter gates routing parcels to bins demonstrate complete primitive collisions: multi-contact manifolds across all pairs of planes, spheres, capsules, and boxes coupled with joint equality, tendons, actuation, limits, and live sensor queries in one unified solve.

![Clockwork parcel sorter: native Metal beside CPU MuJoCo](metal/examples/assets/clockwork_parcel_sorter.gif)

### [Robotic marble music machine](metal/examples/marble_music_machine.md)

Dual selector gates and resonant chime bars struck by descending marbles demonstrate the integrated Euler pipeline: motor actuation, fixed tendons, passive resonant springs, fluid drag, joint limits, dry friction, polynomial equality, and pyramidal contacts coupled in one solve.

![Robotic marble music machine: native Metal beside CPU MuJoCo](metal/examples/assets/marble_music_machine.gif)

### [Off-center balance workshop](metal/examples/offcenter_balance.md)

L-shaped tools spin around nearly stationary centers of mass. Independent orbit plots show free-body midpoint integration with offset inertias.

![Off-center balance workshop: native Metal beside CPU MuJoCo](metal/examples/assets/offcenter_balance.gif)

### [Clockwork automaton](metal/examples/clockwork_automaton.md)

Counter-rotating gears and a sequenced pawl exercise joint equality, limits and dry friction. The gear teeth are visual; contacts are disabled.

![Clockwork automaton: native Metal beside CPU MuJoCo](metal/examples/assets/clockwork_automaton.gif)

### [Crossed-cable plotter](metal/examples/cable_plotter.md)

Two fixed-joint tendon servos guide a pen along a figure-eight path, leaving measured trails. The cable lines illustrate the transmission; they are not wrapping-cable physics.

![Crossed-cable plotter: native Metal beside CPU MuJoCo](metal/examples/assets/cable_plotter.gif)

### [Friction laboratory](metal/examples/friction_laboratory.md)

Three marbles with different friction coefficients transition from sliding to rolling, exercising pyramidal friction contact.

![Friction laboratory: native Metal beside CPU MuJoCo](metal/examples/assets/friction_laboratory.gif)

### [Spin-and-Grip arcade](metal/examples/spin_and_grip.md)

A rolling sphere, spinning sphere and actuated press demonstrate rolling
resistance, torsional friction and frictional hold/release. The elliptic scene
uses condim 6 for rolling, 4 for spin and 3 for the press/object contact.

![Spin-and-Grip arcade: native Metal beside CPU MuJoCo](metal/examples/assets/spin_and_grip.gif)

### [Marble cascade](metal/examples/marble_cascade.md)

Marbles slide and collide on a tilted plane using plane–sphere and sphere–sphere normal contacts.

![Marble cascade: native Metal beside CPU MuJoCo](metal/examples/assets/marble_cascade.gif)

### [Spring flower](metal/examples/kinetic_sculpture.md)

Spring-driven petals fold and sway under damping, gravity compensation and applied body forces.

![Spring flower: native Metal beside CPU MuJoCo](metal/examples/assets/kinetic_sculpture.gif)

### [Mechanical wave lattice](metal/examples/wave_lattice.md)

A motor drives a colorful articulated chain, exercising coupled springs, damping and implicitfast integration.

![Mechanical wave lattice: native Metal beside CPU MuJoCo](metal/examples/assets/wave_lattice.gif)

### [Current-driven bodies](metal/examples/fluid_buoys.md)

Colorful bodies drift and rotate in a current using inertia-box fluid drag and viscosity. This does not model buoyancy or geom-level fluid lift.

![Current-driven bodies: native Metal beside CPU MuJoCo](metal/examples/assets/fluid_buoys.gif)

### [Sensor scanning rig](metal/examples/scanning_rig.md)

A pan/tilt scanner plots current-state pose and velocity measurements. The target is a frame reference; the demo does not ray cast or measure depth.

![Sensor scanning rig: native Metal beside CPU MuJoCo](metal/examples/assets/scanning_rig.gif)

### [Optical inspection carousel](metal/examples/optical_inspection.md)

Colorful parts turn under perspective and orthographic depth cameras. The image panels show actual stored rangefinder samples computed on Metal and checked against CPU MuJoCo.

![Rotating inspection carousel and native depth images](metal/examples/assets/optical_inspection.gif)

### [Tumbling toys](metal/examples/tumbling_toys.md)

Asymmetric toys spin around different axes, demonstrating quaternion-aware RK4 integration.

![Tumbling toys: native Metal beside CPU MuJoCo](metal/examples/assets/tumbling_toys.gif)

### [Spacecraft approach](metal/examples/space_docking.md)

Three craft chase moving markers under host controls, applied forces and damping. Native Metal advances the physics; docking contacts and latches are not modeled.

![Spacecraft approach: native Metal beside CPU MuJoCo](metal/examples/assets/space_docking.gif)

### [Gravity assembly puzzle](metal/examples/assembly_puzzle.md)

Procedural convex pieces settle and stack in a divided tray. The full native/CPU
comparison passes its original bounds, with a 1.68 mm maximum position error,
loaded checkpoint replay and a working Mac viewer. The guide records the scope
and compliant contact limits.

![Gravity assembly puzzle: recorded simulation](metal/examples/assets/assembly_puzzle.gif)

### [Rock-garden axle cart](metal/examples/terrain_rover.md)

A passive cart rolls over a heightfield garden and settles near a berm.
The original 800-step comparison, loaded replays, complete GIF and native Mac
viewer pass the Milestone 012 qualification. The guide records the bounds.

![Rock-garden axle cart: recorded simulation](metal/examples/assets/terrain_rover.gif)

### [SDF screw chute](metal/examples/sdf_chute.md)

Three spheres descend a procedural helical SDF chute onto a plane floor with a
live native contact/force overlay. The complete 900-step native/CPU comparison
(`6.49e-8 m` max position error), loaded replays, 45-frame 1× overlay GIF and
bounded native Mac viewer pass the Milestone 013 qualification.

![SDF screw chute: recorded simulation](metal/examples/assets/sdf_chute.gif)

### [Friction carousel](metal/examples/friction_carousel.md)

A turntable carries a grippy box stack while a slippery sphere rolls away.
The guide records the fixture and its numerical limits.

![Friction carousel: recorded simulation](metal/examples/assets/friction_carousel.gif)

### [Tide jellyfish](metal/examples/tide_jellyfish.md)

Actuated fins flap in a modeled current, exercising stateful controls and fluid forces.
The guide records the fixture and its numerical limits.

![Tide jellyfish: recorded simulation](metal/examples/assets/tide_jellyfish.gif)

### [Pinball inspection table](metal/examples/pinball_table.md)

Flippers and falling balls produce live touch, acceleration and range measurements.
The guide records the fixture and its numerical limits.

![Pinball inspection table: recorded simulation](metal/examples/assets/pinball_table.gif)

### [Marble plinko](metal/examples/marble_plinko.md)

A cascade of marbles exercises contact capacity and candidate workspaces.
The guide records the fixture and its numerical limits.

![Marble plinko: recorded simulation](metal/examples/assets/marble_plinko.gif)

### [Deformable cable cradle](metal/examples/deformable_cable_cradle.md)

A 6-element suspended flexible cable swings through a large-amplitude arc under gravity, exercising native `flexcomp` kinematics, bilateral `mjEQ_FLEX` edge equalities, and coupled MPS Delassus solves (`2.06e-7 m` max `qpos` error across 300 steps).

![Deformable cable cradle: recorded simulation](metal/examples/assets/deformable_cable_cradle.gif)

### [Chaotic pendulum](metal/examples/README.md)

Four connected arms swing and tumble. This recorded clip uses **Metal mass/bias
with CPU solve and integration** on the left and CPU MuJoCo on the right.
The same demo also offers fully native contact-free physics with `--mode metal`.
Native headless/offscreen checks passed; native interactive playback still needs
qualification with an active macOS display.

![Chaotic pendulum: hybrid Metal physics beside CPU MuJoCo](metal/examples/assets/pendulum.gif)

## Current limits and next steps

The optional package targets Python **3.12**, MuJoCo **3.10.0** and Torch
**2.9.1** on Apple Silicon, using custom Metal shaders through PyTorch MPS.
Rendering uses upstream MuJoCo OpenGL. The published **0.4.0** wheel contains
earlier bounded profiles; the expanded backend and demos require current source.
This update does not publish a new wheel.

The legacy `integrated_euler_v1` profile retains its explicit model/workspace
bounds. The opt-in `integrated_scalable_v1` path allocates larger workspaces with
model-derived capacity and memory guards; it does not promise unlimited sizes or
every feature combination. Additional cylinder/ellipsoid, mesh, heightfield,
SDF, flex, solver, integrator, sensor and API paths are implemented in development,
with different qualification levels documented in the [coverage contract](metal/COVERAGE.md).

All 16 development milestones (`005`–`020`) are accepted on current `main` for
their documented profiles, capacities and test fixtures; see the reconciled
[coverage contract](metal/COVERAGE.md). Locally built wheels from `./metal` ship
all 64 Metal shaders, pinned inventories, runtime receipts and runnable demo
assets; the historical **0.4.0** wheel on PyPI remains the earlier bounded
release until a new version is published manually. Historical clips demonstrate
the configurations recorded in their guides; they do not claim universal
Cartesian-product compatibility across arbitrary models.

Per-environment model randomization is not connected to native stepping. Native
rendering, RL integration, robot deployment, Linux/CUDA integration and broader
Mac hardware/OS validation remain outside this qualification. No new speedup is
claimed. See [milestone status](metal/STATUS.md), [development coverage](metal/DEVELOPMENT.md),
[API contracts](metal/API.md) and the [Apple Silicon FAQ](metal/FAQ.md).

## Contribute

Community testing, code review and pull requests are welcome—especially numerical
edge cases, other Apple hardware, better matched CPU/GPU benchmarks, and ideas
for code structure. Follow [CONTRIBUTING.md](CONTRIBUTING.md) and include the model,
software versions and reproduction commands with reports.

Upstream proposals: [native Metal support #3626](https://github.com/google-deepmind/mujoco/pull/3626)
and [inertial-update regression #3624](https://github.com/google-deepmind/mujoco/pull/3624).
The broader request is [MuJoCo issue #95](https://github.com/google-deepmind/mujoco/issues/95).
The older robot-specific implementation remains on
[`archive/metal-microduck-v1`](https://github.com/keeeeenw/mujoco-mac-metal/tree/archive/metal-microduck-v1).

## Upstream MuJoCo

The following documentation describes the underlying upstream project. Its
installation and feature descriptions do not imply Metal acceleration.

<h1>
  <a href="#"><img alt="MuJoCo" src="banner.png" width="100%"/></a>
</h1>

<p>
  <a href="https://github.com/google-deepmind/mujoco/actions/workflows/build.yml?query=branch%3Amain" alt="GitHub Actions">
    <img src="https://img.shields.io/github/actions/workflow/status/google-deepmind/mujoco/build.yml?branch=main">
  </a>
  <a href="https://mujoco.readthedocs.io/" alt="Documentation">
    <img src="https://readthedocs.org/projects/mujoco/badge/?version=latest">
  </a>
  <a href="https://github.com/google-deepmind/mujoco/blob/main/LICENSE" alt="License">
    <img src="https://img.shields.io/github/license/google-deepmind/mujoco">
  </a>
</p>

**MuJoCo** stands for **Mu**lti-**Jo**int dynamics with **Co**ntact. It is a
general purpose physics engine that aims to facilitate research and development
in robotics, biomechanics, graphics and animation, machine learning, and other
areas which demand fast and accurate simulation of articulated structures
interacting with their environment.

Upstream MuJoCo is maintained by [Google DeepMind](https://www.deepmind.com/).

MuJoCo has a C API and is intended for researchers and developers. The runtime
simulation module is tuned to maximize performance and operates on low-level
data structures that are preallocated by the built-in XML compiler. The library
includes interactive visualization with a native GUI, rendered in OpenGL. MuJoCo
further exposes a large number of utility functions for computing
physics-related quantities.

We also provide [Python bindings] and a plug-in for the [Unity] game engine.

## Documentation

MuJoCo's documentation can be found at [mujoco.readthedocs.io]. Upcoming
features due for the next release can be found in the [changelog] in the
"latest" branch.

## Getting Started

There are two easy ways to get started with MuJoCo:

1. **Run `simulate` on your machine.**
[This video](https://www.youtube.com/watch?v=P83tKA1iz2Y) shows a screen capture
of `simulate`, MuJoCo's native interactive viewer. Follow the steps described in
the [Getting Started] section of the documentation to get `simulate` running on
your machine.

2. **Explore our online IPython notebooks.**
If you are a Python user, you might want to start with our tutorial notebooks
running on Google Colab:

 - The **introductory** tutorial teaches MuJoCo basics:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/tutorial.ipynb)
 - The **Model Editing** tutorial shows how to create and edit models procedurally:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/mjspec.ipynb)
 - The **rollout** tutorial shows how to use the multithreaded `rollout` module:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/rollout.ipynb)
 - The **LQR** tutorial synthesizes a linear-quadratic controller, balancing a
   humanoid on one leg:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/LQR.ipynb)
 - The **least-squares** tutorial explains how to use the Python-based nonlinear
   least-squares solver:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/least_squares.ipynb)
 - The **MJX** tutorial provides usage examples of
   [MuJoCo XLA](https://mujoco.readthedocs.io/en/stable/mjx.html), a branch of MuJoCo written in JAX:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/mjx/tutorial.ipynb)
 - The **differentiable physics** tutorial trains locomotion policies with
   analytical gradients automatically derived from MuJoCo's physics step:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/mjx/training_apg.ipynb)

## Installation

### Prebuilt binaries

Versioned releases are available as precompiled binaries from the GitHub
[releases page], built for Linux (x86-64 and AArch64), Windows (x86-64 only),
and macOS (universal). This is the recommended way to use the software.

### Building from source

Users who wish to build MuJoCo from source should consult the [build from
source] section of the documentation. However, note that the commit at
the tip of the `main` branch may be unstable.

### Python (>= 3.10)

The native Python bindings, which come pre-packaged with a copy of MuJoCo, can
be installed from [PyPI] via:

```bash
pip install mujoco
```

Note that Pre-built Linux wheels target `manylinux2014`, see
[here](https://github.com/pypa/manylinux) for compatible distributions. For more
information such as building the bindings from source, see the [Python bindings]
section of the documentation.

## Versioning

We aim to release MuJoCo in the first week of each month. Our versioning
standards changed to modified Semantic Versioning in 3.5.0,
see [versioning](VERSIONING.md) for details.

## Contributing

We welcome community engagement: questions, requests for help, bug reports and
feature requests. To read more about bug reports, feature requests and more
ambitious contributions, please see our [contributors guide](CONTRIBUTING.md)
and [style guide](STYLEGUIDE.md).

## Asking Questions

Questions and requests for help are welcome as a GitHub
["Asking for Help" Discussion](https://github.com/google-deepmind/mujoco/discussions/categories/asking-for-help)
and should focus on a specific problem or question.

## Bug reports and feature requests

GitHub [Issues](https://github.com/google-deepmind/mujoco/issues) are reserved
for bug reports, feature requests and other development-related subjects.

## Related software
MuJoCo is the backbone for numerous environment packages. Below we list several
bindings and converters.

### Bindings

These packages give users of various languages access to MuJoCo functionality:

#### First-party bindings:

- [Python bindings](https://mujoco.readthedocs.io/en/stable/python.html)
  - [dm_control](https://github.com/google-deepmind/dm_control), Google
    DeepMind's related environment stack, includes
    [PyMJCF](https://github.com/google-deepmind/dm_control/blob/main/dm_control/mjcf/README.md),
    a module for procedural manipulation of MuJoCo models.
- [JavaScript bindings and WebAssembly support](/wasm/README.md) (inspired [stillonearth](https://github.com/stillonearth) and [zalo](https://github.com/zalo)'s community projects; [mjswan](https://github.com/ttktjmt/mjswan) extends these with real-time policy control, interactive force
application, and more).
- [C# bindings and Unity plug-in](https://mujoco.readthedocs.io/en/stable/unity.html)

#### Third-party bindings:

- **MATLAB Simulink**: [Simulink Blockset for MuJoCo Simulator](https://github.com/mathworks-robotics/mujoco-simulink-blockset)
  by [Manoj Velmurugan](https://github.com/vmanoj1996).
- **Swift**: [swift-mujoco](https://github.com/liuliu/swift-mujoco)
- **Java**: [mujoco-java](https://github.com/CommonWealthRobotics/mujoco-java)
- **Julia**: [MuJoCo.jl](https://github.com/JamieMair/MuJoCo.jl)
- **Rust**: [MuJoCo-rs](https://github.com/davidhozic/mujoco-rs)

### Converters

- **OpenSim**: [MyoConverter](https://github.com/MyoHub/myoconverter) converts
  OpenSim models to MJCF.
- **SDFormat**: [gz-mujoco](https://github.com/gazebosim/gz-mujoco/) is a
  two-way SDFormat <-> MJCF conversion tool.
- **OBJ**: [obj2mjcf](https://github.com/kevinzakka/obj2mjcf)
  a script for converting composite OBJ files into a loadable MJCF model.
- **onshape**: [Onshape to Robot](https://github.com/rhoban/onshape-to-robot)
  Converts [onshape](https://www.onshape.com/en/) CAD assemblies to MJCF.

## Citation

If you use MuJoCo for published research, please cite:

```
@inproceedings{todorov2012mujoco,
  title={MuJoCo: A physics engine for model-based control},
  author={Todorov, Emanuel and Erez, Tom and Tassa, Yuval},
  booktitle={2012 IEEE/RSJ International Conference on Intelligent Robots and Systems},
  pages={5026--5033},
  year={2012},
  organization={IEEE},
  doi={10.1109/IROS.2012.6386109}
}
```

## License and Disclaimer

Copyright 2021 DeepMind Technologies Limited.

Box collision code ([`engine_collision_box.c`](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_collision_box.c))
is Copyright 2016 Svetoslav Kolev.

ReStructuredText documents, images, and videos in the `doc` directory are made
available under the terms of the Creative Commons Attribution 4.0 (CC BY 4.0)
license. You may obtain a copy of the License at
https://creativecommons.org/licenses/by/4.0/legalcode.

Source code is licensed under the Apache License, Version 2.0. You may obtain a
copy of the License at https://www.apache.org/licenses/LICENSE-2.0.

This is not an officially supported Google product.

[build from source]: https://mujoco.readthedocs.io/en/latest/programming#building-from-source
[Getting Started]: https://mujoco.readthedocs.io/en/latest/programming#getting-started
[Unity]: https://unity.com/
[releases page]: https://github.com/google-deepmind/mujoco/releases
[mujoco.readthedocs.io]: https://mujoco.readthedocs.io
[changelog]: https://mujoco.readthedocs.io/en/latest/changelog.html
[Python bindings]: https://mujoco.readthedocs.io/en/stable/python.html#python-bindings
[PyPI]: https://pypi.org/project/mujoco/
