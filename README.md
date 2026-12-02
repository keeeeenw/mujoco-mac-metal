# MuJoCo Mac Metal

**Comprehensive native Apple Silicon GPU physics for [MuJoCo](https://github.com/google-deepmind/mujoco).**

Built for M-series Macs, **MuJoCo Mac Metal** brings batched, device-resident GPU physics simulation directly to Apple Silicon through **65 custom Metal Shading Language (MSL) kernels** and PyTorch MPS—no CUDA required, and no per-step CPU physics roundtrips.

> Maintained by [keeeeenw](https://github.com/keeeeenw) as an open-source community backend on top of Google DeepMind's **MuJoCo 3.10.0** ([Apache-2.0](LICENSE), [attribution](metal/NOTICE)). Not an official Google DeepMind release.

<p align="center">
  <a href="metal/examples/humanoid_workcell.md">
    <img src="metal/examples/assets/humanoid_workcell.gif" alt="Autonomous Humanoid Assembly & Inspection Workcell on Native Metal" width="88%">
  </a>
  <br>
  <em>Flagship 64-DOF <strong>Humanoid Assembly &amp; Inspection Workcell</strong> on Apple Silicon Metal—the humanoid cranks a 20 cm 12-tooth SDF gear ~140° with its right hand while holding a cord-tethered optical scanner in its left hand as a belt-driven PID shuttle wakes and feeds a workpiece under a live 16×12 GPU depth camera (<code>max |dqpos| = 4.03e-7</code> vs. CPU MuJoCo).</em>
</p>

---

## Why MuJoCo Mac Metal?

Robotics researchers and Embodied AI builders often develop on Apple Silicon Macs, yet GPU-accelerated MuJoCo workflows traditionally require Linux + CUDA. **MuJoCo Mac Metal** provides a comprehensive native Metal physics backend engineered against MuJoCo `3.10.0`:

| Capability Pillar | Native Metal Support |
| :--- | :--- |
| **Articulated & Scalable Dynamics** | Forward & inverse dynamics (`CRBA`, `RNE`), dense & component block-sparse mass factorization, automatic `CSR` constraint Jacobians, multi-tree sleep/wake islands, and scalable `nv > 64` workspaces |
| **Comprehensive Collisions** | All analytic primitives (planes, spheres, capsules, boxes, cylinders, ellipsoids), imported `OBJ`/`STL` convex meshes, terrain `hfield` heightfields, and compiled octree + bundled analytic `SDF`s |
| **Solvers & Friction Cones** | `PGS`, `CG`, and `Newton` solvers across pyramidal and elliptic friction cones (`condim` `1/3/4/6`), warmstarts, constraint islands, exact diagonal impedance, and `noslip` post-solving |
| **Integrators, Fluids & History** | `Euler`, `RK4`, `implicitfast`, and full `implicit` integrators with analytical velocity derivatives, inertia-box & ellipsoid fluid drag/lift, and actuator/sensor delay lines |
| **Actuation, Tendons & Deformables** | Motors, stateful muscles/filters, adhesion, spatial wrapping tendons with pulleys, and native 1D/2D/3D deformable bodies (`flex` / `flexcomp` cables, shells, and solids with BVH self-collision) |
| **Sensors, Stage APIs & Plugins** | Full `POS`/`VEL`/`ACC` sensors, GPU camera ray-casting (`mj_ray`/`mj_multiRay`), split-step control (`mj_step1`/`mj_step2`), `mj_inverse`, custom Metal callbacks, and all 8 bundled MuJoCo plugins |
| **Persistent GPU State** | Batched `float32` MPS device tensors (with compensated residual precision words), selective per-world resets, fault isolation, and bitwise-exact checkpoint snapshot/replay |

All **16 core engineering milestones (`005`–`020`)** are complete and verified on Apple Silicon against CPU MuJoCo `3.10.0`. For deep technical specifications, profile admission rules, numerical tolerances, and test inventories, see the [Metal Documentation Hub](metal/README.md):
- [Coverage Matrix](metal/COVERAGE.md) · [Milestone Status (`005`–`020`)](metal/STATUS.md) · [Architecture & Profiles](metal/DEVELOPMENT.md) · [API Reference](metal/API.md) · [Qualification Record](metal/QUALIFICATION.md) · [Apple Silicon FAQ](metal/FAQ.md)

---

## Quick Start

Install from `main` in a clean **Python 3.12** virtual environment on an Apple Silicon Mac to get all **65 Metal shaders** and the full runnable demo suite:

```sh
git clone https://github.com/keeeeenw/mujoco-mac-metal.git
cd mujoco-mac-metal
python3.12 -m venv .venv-metal
source .venv-metal/bin/activate
python -m pip install --upgrade pip
python -m pip install -e './metal[metal,test]' pillow

# Verify native Apple GPU execution (with CPU fallback strictly disabled)
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal doctor --gpu

# Fast native Metal physics & sensor parity check against CPU MuJoCo
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal demo haptic_calligraphy --mode metal --headless --steps 120 --check

# Full 64-DOF flagship humanoid workcell parity, sleep/wake & checkpoint replay check
PYTORCH_ENABLE_MPS_FALLBACK=0 mujoco-metal demo humanoid_workcell --mode metal --headless --check --steps 75
```

> **PyPI preview note:** `pip install mujoco-mac-metal` installs the earlier `0.4.0` preview snapshot (initial bounded profiles). Use the source checkout above—or build a local wheel via `python -m build metal`—for the complete `005`–`020` Metal backend and demos. Full setup and viewer instructions (`mjpython`) live in [metal/INSTALL.md](metal/INSTALL.md).

---

## Performance Snapshot on Apple Silicon

On an **Apple M1 Max (32 GB unified memory)** running the contact-free 4-DOF pendulum rollout across **524,288 parallel environments** (200 steps):
- **Native Metal:** `5.907 s` (**17.75 million world-steps/s**)
- **8-thread CPU MuJoCo rollout:** `18.905 s` (**3.20× speedup on Metal**)

CPU remains faster at tiny batch sizes where GPU kernel launch overhead dominates; Metal shines on batched parallel rollouts and persistent device pipelines. Full methodology, precision notes (`float32` GPU vs. `float64` CPU rollout), and reproduction scripts are in [metal/benchmarks/README.md](metal/benchmarks/README.md).

---

## Flagship Showcase & Interactive Demos

Every demo runs genuine native Metal physics verified side-by-side against CPU MuJoCo `3.10.0` (with presentation-rate OpenGL GIF capture). Browse all **33 runnable scenes** via `mujoco-metal demo --list` or in the [Complete Demo Gallery](metal/examples/demo_gallery.md).

### Hero Showcase: [Humanoid Assembly & Inspection Workcell](metal/examples/humanoid_workcell.md)

An articulated humanoid (`nq = 66, nv = 64, nu = 15, ntree = 16`) operates a dual-station bench—exercising every native Metal physics milestone (`005`–`020`) in one closed-loop simulation:
- **Right station — SDF gear cranking:** Closed-loop `filterexact` arm servos engage the middle shaft of the vertical crank handle on a `20 cm` bundled `mujoco.sdf.gear` wheel and crank it `~140°` under elliptic `Newton` friction while `mujoco.sensor.touch_grid` and wrist wrench sensors measure contact forces.
- **Left station — Tethered scanner & PID shuttle wake-up:** An overhead 1D deformable `flexcomp` tool-balancer cord feeds from a gantry reel directly into a handheld optical scanner gripped in the left hand (`<connect>` equality), while a belt-anchored `mujoco.pid` shuttle physically collides with a sleeping workpiece (`ASLEEP` → `AWAKE`) and feeds it down a `mesh`-curbed track beside an `hfield` calibration pad.
- **Overhead gantry — Live GPU depth camera & exact replay:** A gravity-compensated `16 × 12` GPU `rangefinder` camera images the moving workspace in real time (`4.03e-7` max `qpos` error vs. CPU MuJoCo and bitwise-exact `snapshot`/`restore` replay).

---

### Featured Demos Across the Physics Stack

| Manipulation, Actuation & Control | Collisions, SDFs & Terrain |
| :---: | :---: |
| [![Muscle-powered gripper](metal/examples/assets/muscle_gripper.gif)](metal/examples/muscle_gripper.md)<br>**[Muscle-Powered Gripper](metal/examples/muscle_gripper.md)** — Stateful muscle actuation & contact-rich pick-and-place into bins and pedestals. | [![SDF screw chute](metal/examples/assets/sdf_chute.gif)](metal/examples/sdf_chute.md)<br>**[SDF Screw Chute](metal/examples/sdf_chute.md)** — Spheres descending a helical Signed Distance Field chute with live contact-force overlays (`6.49e-8 m` max error). |
| [![Haptic calligraphy](metal/examples/assets/haptic_calligraphy.gif)](metal/examples/haptic_calligraphy.md)<br>**[Haptic Calligraphy](metal/examples/haptic_calligraphy.md)** — Real-time Cartesian feedback force extension & Jacobian-transpose wrench projection. | [![Clockwork parcel sorter](metal/examples/assets/clockwork_parcel_sorter.gif)](metal/examples/clockwork_parcel_sorter.md)<br>**[Clockwork Parcel Sorter](metal/examples/clockwork_parcel_sorter.md)** — Multi-contact box/capsule/sphere manifolds routed by actuated diverter gates. |
| [![Cable drawbridge](metal/examples/assets/cable_drawbridge.gif)](metal/examples/cable_drawbridge.md)<br>**[Cable Drawbridge](metal/examples/cable_drawbridge.md)** — Spatial tendon wrapping over cylindrical bollards & pulleys through slack and re-haul. | [![Rock-garden axle cart](metal/examples/assets/terrain_rover.gif)](metal/examples/terrain_rover.md)<br>**[Rock-Garden Axle Cart](metal/examples/terrain_rover.md)** — Articulated cart traversing a dense `hfield` terrain rock garden. |

| Deformables, Fluids & Solvers | Depth Cameras, Tactile & Coupled Mechanisms |
| :---: | :---: |
| [![Deformable cable cradle](metal/examples/assets/deformable_cable_cradle.gif)](metal/examples/deformable_cable_cradle.md)<br>**[Deformable Cable Cradle](metal/examples/deformable_cable_cradle.md)** — Native `flexcomp` deformable cable with bilateral edge equalities (`2.06e-7 m` max error). | [![Optical inspection carousel](metal/examples/assets/optical_inspection.gif)](metal/examples/optical_inspection.md)<br>**[Optical Inspection Carousel](metal/examples/optical_inspection.md)** — Perspective & orthographic `32 × 24` GPU rangefinder depth cameras imaging rotating parts. |
| [![Tide jellyfish](metal/examples/assets/tide_jellyfish.gif)](metal/examples/tide_jellyfish.md)<br>**[Tide Jellyfish](metal/examples/tide_jellyfish.md)** — Filter-driven flapping fins in ellipsoid fluid drag, added mass, and Kutta/Magnus lift. | [![Pinball inspection table](metal/examples/assets/pinball_table.gif)](metal/examples/pinball_table.md)<br>**[Pinball Inspection Table](metal/examples/pinball_table.md)** — Live `POS`/`VEL`/`ACC` touch pads, IMU accelerometers, RNE wrenches, and rangefinders. |
| [![Friction carousel](metal/examples/assets/friction_carousel.gif)](metal/examples/friction_carousel.md)<br>**[Friction Carousel](metal/examples/friction_carousel.md)** — Solver warmstarts, island solving, and `noslip` across high-grip stacks and low-grip spheres. | [![Robotic marble music machine](metal/examples/assets/marble_music_machine.gif)](metal/examples/marble_music_machine.md)<br>**[Robotic Marble Music Machine](metal/examples/marble_music_machine.md)** — Selector gates, tendons, resonant chime bars, fluid drag, and contacts in one coupled solve. |

### More Runnable Demos Included in `metal/examples/`

- **Manipulation & Tendons:** [Magnetic Crane](metal/examples/magnetic_crane.md) (mocap + runtime weld release) · [Latch-and-Release Cargo Bridge](metal/examples/cargo_bridge.md) (connect/weld unlatching) · [Suspension Platform](metal/examples/suspension_platform.md) (tendon limits + ball joints) · [Crossed-Cable Plotter](metal/examples/cable_plotter.md) (XY tendon servos)
- **Collisions & Geometry:** [Gravity Assembly Puzzle](metal/examples/assembly_puzzle.md) (imported convex hulls) · [Eccentric Roller Workshop](metal/examples/eccentric_roller.md) (analytic cylinders & ellipsoids) · [Scalable Marble Factory](metal/examples/scalable_marble_factory.md) (90-DOF multi-lane CSR contacts) · [Marble Plinko](metal/examples/marble_plinko.md) (broadphase pruning & compaction) · [Marble Cascade](metal/examples/marble_cascade.md)
- **Friction & Mechanisms:** [Spin-and-Grip Arcade](metal/examples/spin_and_grip.md) (`condim` `3/4/6` torsional & rolling friction) · [Friction Laboratory](metal/examples/friction_laboratory.md) (sliding-to-rolling transitions) · [Clockwork Automaton](metal/examples/clockwork_automaton.md) (polynomial gear equalities & pawl)
- **Integrators, Dynamics & Sensors:** [Mechanical Wave Lattice](metal/examples/wave_lattice.md) (`implicitfast` chain) · [Off-Center Balance Workshop](metal/examples/offcenter_balance.md) (free-body midpoint integration) · [Tumbling Toys](metal/examples/tumbling_toys.md) (quaternion `RK4`) · [Current-Driven Bodies](metal/examples/fluid_buoys.md) (inertia-box fluid current) · [Spring Flower](metal/examples/kinetic_sculpture.md) (passive springs & gravity comp) · [Spacecraft Approach](metal/examples/space_docking.md) · [Sensor Scanning Rig](metal/examples/scanning_rig.md) · [Chaotic Pendulum](metal/examples/README.md)

Explore every scene, capability tag, and launch command in the [Demo Gallery](metal/examples/demo_gallery.md).

---

## Scope, Architecture & Contributing

- **Target stack:** macOS `arm64` (Apple Silicon), Python `3.12`, MuJoCo `3.10.0`, and PyTorch `2.9.1` (`mps` backend with `PYTORCH_ENABLE_MPS_FALLBACK=0`).
- **Explicit GPU entry points:** `MetalSimulation` and its stage APIs run natively on Metal without intercepting CPU `mujoco.mj_step`, so you can run CPU MuJoCo and GPU Metal side-by-side in the same process. Models select explicit profiles (`integrated_scalable_v1`, `integrated_euler_v1`, etc.) with upfront capacity validation; see [metal/COVERAGE.md](metal/COVERAGE.md) and [metal/API.md](metal/API.md).
- **Visualization:** Interactive viewing and GIF recording use MuJoCo's OpenGL renderer (launch interactive viewers with `mjpython` on macOS; see [metal/FAQ.md](metal/FAQ.md)).
- **Contribute:** Benchmarks on M1–M5 chips, RL/MPC integrations, numerical edge cases, and pull requests are very welcome! See [CONTRIBUTING.md](CONTRIBUTING.md), upstream PRs ([#3626](https://github.com/google-deepmind/mujoco/pull/3626), [#3624](https://github.com/google-deepmind/mujoco/pull/3624)), and [MuJoCo issue #95](https://github.com/google-deepmind/mujoco/issues/95).

---

## Upstream MuJoCo, Citation & License

<h1>
  <a href="https://github.com/google-deepmind/mujoco"><img alt="MuJoCo" src="banner.png" width="100%"/></a>
</h1>

This repository builds upon **MuJoCo** (**Mu**lti-**Jo**int dynamics with **Co**ntact), maintained by [Google DeepMind](https://www.deepmind.com/). Upstream documentation, C/Python API guides, and tutorials are available at [mujoco.readthedocs.io](https://mujoco.readthedocs.io).

If you use MuJoCo in published research, please cite:

```bibtex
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

### License and Disclaimer

- Source code is licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE); Metal backend notices in [metal/NOTICE](metal/NOTICE)).
- Upstream MuJoCo is Copyright 2021 DeepMind Technologies Limited; box collision code (`engine_collision_box.c`) is Copyright 2016 Svetoslav Kolev; `doc/` assets are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
- MuJoCo Mac Metal is an independent community project and is not an officially supported Google DeepMind product.
