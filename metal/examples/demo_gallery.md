# Explore the Mac physics demos

Each demo introduces a different physical capability. These are actual
simulations with CPU MuJoCo reference checks; the clips are not benchmarks.

| Demo | What to watch | Native capability |
|---|---|---|
| **[Humanoid workcell showcase](humanoid_workcell.md)** | **Humanoid cranks a `20 cm` golden SDF gear `~140°` with its right hand while holding a cord-tethered scanner in its left hand as a PID shuttle wakes and feeds a workpiece under a live `16 × 12` depth camera** | **Flagship all-milestone (`005`–`020`) showcase: `nv = 64` CSR + component mass, SDF/mesh/hfield/elliptic `Newton`, `mujoco.pid` + `filterexact` + `touch_grid`, contact sleep/wake, tethered 1D `flexcomp`, split-step `mj_step1`/`mj_step2` + `mj_inverse`/`mj_rnePostConstraint`, `4.03e-7` max `qpos` error, bitwise replay** |
| [Spacecraft approach](space_docking.md) | Three craft chase moving markers with different damping | Applied generalized forces and Euler damping |
| [Spring flower](kinetic_sculpture.md) | Four petals fold and respond to a breeze | Springs, damping, gravity compensation and Cartesian forces |
| [Tumbling toys](tumbling_toys.md) | Colorful asymmetric objects spin around three different axes | Quaternion-aware RK4 |
| [Marble cascade](marble_cascade.md) | Three marbles collide on a tilted plane | Normal plane–sphere and sphere–sphere contact |
| [Friction laboratory](friction_laboratory.md) | Low, medium, and high friction turn sliding into rolling at different rates | Pyramidal condim-3 contact |
| [Spin-and-Grip arcade](spin_and_grip.md) | A rolling sphere slows, a spinning sphere loses spin, and an actuated press holds and releases a sliding block | Integrated elliptic condim-4/6 torsional and rolling friction; condim-3 press contact |
| [Sensor scanning rig](scanning_rig.md) | A pan/tilt scanner plots its measured pose and direction | Current-state frame, gyro and velocity sensors |
| [Optical inspection carousel](optical_inspection.md) | Rotating parts pass under perspective and orthographic `32 × 24` rangefinder cameras | Native camera ray grids, stored step-stage optical depth sensors (`3.41e-5 m` max depth error) and GIF |
| [Haptic calligraphy](haptic_calligraphy.md) | A two-link arm follows a moving pen target while showing measured position, velocity and force | Native site-feedback FORCE extension and Jacobian-transpose wrench projection |
| [Cable plotter](cable_plotter.md) | Crossed tendons guide an XY pen around a figure eight | Fixed-joint tendon servos |
| [Clockwork automaton](clockwork_automaton.md) | Counter-rotating gears and a sequenced pawl | Polynomial joint equality, limits and dry joint friction |
| [Current-driven bodies](fluid_buoys.md) | Colorful shapes drift and rotate in a current | MuJoCo inertia-box fluid drag and viscosity |
| [Mechanical wave lattice](wave_lattice.md) | A motor drives a chain of colored articulated links | Bounded implicitfast integration |
| [Off-center balance workshop](offcenter_balance.md) | L-shaped tools spin around stationary centers of mass with measured orbit plots | Free-body implicitfast midpoint, including offset COMs |
| [Robotic marble music machine](marble_music_machine.md) | Dual selector gates and resonant chime bars struck by descending marbles | Integrated Euler pipeline: coupled constraints, contacts, limits, equality, tendons, actuation, fluid, and sensors |
| [Clockwork parcel sorter](clockwork_parcel_sorter.md) | Real box parcels, capsule rollers, and swinging diverter gates routing parcels to bins | Complete primitive collisions: multi-contact manifolds across planes, spheres, capsules, boxes, coupled Euler solve |
| [Eccentric roller workshop](eccentric_roller.md) | Cylinders and ellipsoids sort themselves rolling and sliding down a tilted railed table into catch bins | Qualified analytic cylinder/ellipsoid contacts, full 900-step comparison, loaded replay and bounded native Mac viewer |
| [Latch-and-release cargo bridge](cargo_bridge.md) | Two connected deck sections unlatch a weld brace and land on a solid stop with their payload | Connect/weld equalities with per-environment activation, coupled contact solve |
| [Assembly puzzle](assembly_puzzle.md) | Procedural convex hulls drop and settle into a walled tray | Qualified pinned convex mesh manifolds and full original settling/stacking, loaded replay and Mac viewer |
| [Rock-garden axle cart](terrain_rover.md) | A passive two-wheel cart rolls across a rock garden and stops at a berm | Heightfield collision: per-prism terrain witnesses vs spheres |
| [SDF screw chute](sdf_chute.md) | Three balls traverse a helical SDF chute to the floor | SDF collision: Halton/descent witnesses vs spheres |
| [Friction carousel](friction_carousel.md) | A high-grip box stack rides a turntable while a low-grip sphere slips and rolls off | Solver completion: warm starts, convergence history, no-slip subsumption across grip stations |
| [Tide jellyfish](tide_jellyfish.md) | Filter-driven fins flap in modeled fluid while a passive sphere drifts with the current | Integrators/passive: geom ellipsoid fluid + lift, stateful actuation, Euler trajectory parity |
| [Pinball inspection table](pinball_table.md) | Two free balls drop onto force pads while motor-driven flippers sweep beneath a rangefinder array | Qualified POS/VEL/ACC sensors: touch, IMU accelerometer, RNE wrench, rangefinder dist/normal, loaded replay |
| [Scalable marble feed](scalable_marble_factory.md) | Fifteen isolated marble lanes roll simultaneously through three-sided chutes | Qualified scalable execution: 90 DOFs, 45 pairs/slots, 270 active elliptic rows, CSR Jacobian, bitwise replay |
| [Marble plinko factory](marble_plinko.md) | A marble drops through a 25-peg field with broadphase pruning | Qualified broadphase pruning and candidate compaction above legacy pair/slot ceilings |
| [Magnetic crane](magnetic_crane.md) | A mocap hook carries a welded cargo box to a bin and releases it | Per-environment mocap inputs, weld attach/release, keyframe reset |
| [Muscle-powered gripper](muscle_gripper.md) | Parallel jaws with supporting ledges, bin delivery and pedestal placement | Stateful actuation and contact-rich manipulation |
| [Cable drawbridge](cable_drawbridge.md) | A routed cable hauls, goes slack and re-tensions a loaded deck | Spatial tendon wrapping, pulley division and spring/damping forces |
| [Suspension platform](suspension_platform.md) | A suspended platform and payload | Tendon constraints and ball-joint limits |
| [Deformable cable cradle](deformable_cable_cradle.md) | A flexible suspended cable swings through a wide arc under gravity | Qualified deformable flexcomp kinematics, mjEQ_FLEX edge equalities, 300-step comparison (`2.06e-7 m` max `qpos` error) and GIF |
| [Chaotic pendulum](README.md) | Four connected arms swing and tumble | Generalized rigid-body mass and bias |

Use current `main` and the [demo/source setup](../INSTALL.md#development-source).
Spin-and-Grip, the parcel sorter and the marble music machine require the source
physics package; the published 0.4.0 wheel does not include integrated Euler.
Demo scripts, XML models and GIFs live in the repository.
Follow the command in each guide. Most new demos produce numerical reports
and optional GIFs; an interactive viewer is available only where documented. Rendering currently uses MuJoCo OpenGL.
