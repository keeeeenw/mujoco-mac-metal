# Native Metal API and state contracts

These APIs include experimental development paths. Consult [status](STATUS.md)
and [qualification](QUALIFICATION.md) before treating an admitted path as qualified.

For installation, see [INSTALL.md](INSTALL.md). For all 0.4.0 profiles and their
limits, see [DEVELOPMENT.md](DEVELOPMENT.md). The default profile described below
is intentionally narrower than the complete set of opt-in profiles.

## Inspection and computation primitives

`MetalSimulation` owns a copy of its compiled model. `sim.model` returns a fresh
host inspection copy; edits to that copy or the constructor's input do not alter
live device constants or stepping options. Use `sim.apply_lifecycle(model_or_lifecycle)`
to validate and atomically adopt model changes across the batch. This rebuild is
an explicit host preparation operation, outside the device stepping loop.

Run `python -m mujoco_metal preflight --model path/to/model.xml --json --inventory` to inspect runtime version, model dimensions, package and every bundled shader's path/hash, capability boundaries, and the versioned feature/API inventory. The overall `gpu_qualified` field remains false because the full backend is not qualified. Inventory completeness is explicitly false because the captured enum and Python binding inventory is not exhaustive.

`load_model(xml_or_path)` returns an immutable, dimension-derived descriptor. `descriptor.forward_kinematics(qpos)` is a CPU reference for body, inertial, geom, site, and joint-anchor/axis world poses across hinge, slide, ball, and free joints. `MetalKinematics(descriptor).run(qpos_batch)` computes the same pose fields through the batched native Metal kinematics kernel. GPU checks have passed on an Apple M1 for empty and fixed worlds, mixed hinge/slide/ball/free models with off-center joints and multiple free roots, world-attached sites/geoms, and a 32-DOF chain. This is a narrow correctness qualification, not a general model-support or performance claim. Constructing `MetalKinematics` initializes MPS and compiles the bundled shader.

`smooth_dynamics(descriptor, qpos, qvel)` is the CPU reference returning a dense joint-space mass matrix and inertial/gravity bias forces. `MetalSmoothDynamics(descriptor).run(qpos_batch, qvel_batch)` accepts host NumPy state batches and returns those two outputs as MPS tensors. Native GPU checks have passed on an Apple M1 across empty/fixed, mixed-joint, rotated-inertia, massless-ancestor, disabled-gravity, and 32-DOF-chain fixtures. `MetalDenseSolve(nv, batch_size, nrhs=1).run_device(mass, rhs)` performs a dimension-derived dense Cholesky factorization and one or multiple right-hand-side solves. `MetalEulerIntegration(descriptor, batch_size, timestep).run_device(qpos, qvel, qacc, time, solve_status)` updates hinge, slide, ball, and free coordinates on MPS. Both primitives have narrow GPU correctness qualifications against synthetic systems or MuJoCo 3.10; neither alone establishes unrestricted dynamics support. These device primitives require contiguous float32 MPS tensors; their outputs are borrowed reusable views, overwritten by the next call.

For persistent GPU inputs, construct `MetalKinematics` or `MetalSmoothDynamics`
with `batch_size=B`, then call `run_device` with contiguous float32 MPS tensors.
The host-array `run` methods remain available for reference comparisons and tools.
`MetalSimulation` uses the device methods internally, without a per-step host
state transfer. Device outputs are borrowed and overwritten by later calls; copy
results when retaining them beyond the next invocation.

`ModelLifecycle` performs transactional CPU body-mass updates through MuJoCo `mj_setConst`. `BatchedConstants` maintains per-environment body masses and derived `body_invweight0` rows with atomic recomputation/restore and seeded mass randomization. `KinematicsBatchState` tracks explicit environment rows with generation-based FK cache invalidation, snapshots, restore, and tangent-space joint randomization. These are CPU lifecycle utilities and do not advance physics.

`MetalSimulation(model, batch_size=1, qpos=None, qvel=None)` connects persistent MPS state, smooth dynamics, the native dense solve, and semi-implicit Euler for the bounded `contact_free_euler_v1` profile. A local Apple M1 GPU qualification passed on four rigid-body fixtures, three initial states, 1,000-step 1 ms rollouts, and reset/restore resume. This remains a narrow qualification, not general model support. The model must explicitly disable contacts and use Euler integration. The profile supports gravity and joint armature, assumes zero applied generalized force, and rejects actuators, tendons, limits, friction loss, passive/fluid forces, sensors, equality constraints, flexes, plugins, damping, springs, callbacks, mocap, and non-Euler integrators. A model may be accepted for kinematics or mass/bias queries and still be rejected for stepping. Construction validates the profile before initializing MPS.

`simulation.step()` returns a borrowed MPS status vector. Solver and integration failures are per-world; a failed world keeps its state and its first nonzero status remains sticky until reset or restore. State views are copies; snapshots and resets cross the host/device boundary and belong outside the hot step loop. Public position, velocity and acceleration tensors and simulation time use float32 on device. Development source additionally owns two residual words for persistent position and velocity, propagates them through FK and Euler/RK4 position updates, and retains accepted acceleration corrections during integration. In particular, time's representable increment gets coarser as elapsed time grows.

Selected collision and frame calculations retain source-rounded values as three
float32 words. Power-of-two scaling preserves intermediate product residuals and
the original collision threshold branches at small and large geometric scales.
This is not a general binary64 storage type: a result requiring bits below the
smallest float32 subnormal cannot retain all 53 source significand bits. The
scalar checks distinguish exact representable results from this storage floor;
they do not establish physics qualification for arbitrary model scales. Public
simulation tensors remain float32 projections, while position and velocity residuals
are separate owned state. Time remains float32. Continuous trajectory qualification
is separate from arithmetic or same-state contact comparisons.

Development `StateSnapshot` schema 7 carries immutable `precision_words` with
per-world planes in the order position low, position tail, velocity low, velocity
tail. Schemas 1–6 restore zero residuals. Restore validates all planes before
committing any row; selected reset, restore, copying and masked recovery preserve
unselected words. Direct tensor writes invalidate changed rows on device, even
when the writer does not advance a Torch mutation counter. Replacement inputs
begin a new high-only state; controlled integration commits explicitly retain
matching residuals. An explicit packed-state API write also supersedes the old
residuals, including when the new high bits match. Resetting from host arrays
preserves their representable source words; comparing another engine with only
the public high projection therefore requires explicitly matching starting
inputs. These development contracts are not present in the released 0.4.0 wheel.

Run the opt-in GPU correctness tests only on an available Apple GPU with the pinned Torch extra installed: `MUJOCO_METAL_RUN_GPU=1 PYTORCH_ENABLE_MPS_FALLBACK=0 python -m pytest -m gpu`. CPU reference tests may require Torch on the host; disabling the opt-in flag alone is not a universal GPU exclusion for every historical test. Use an explicitly CPU-only test environment or availability guard for CPU-only qualification. `preflight` remains CPU-only: shader hashes and stage labels are inventory, not a device probe. The overall GPU-qualified field stays false because full-library physics coverage remains incomplete. The standalone source tree carries the Apache 2.0 license and notices.


The development `MetalSmoothDynamics` stage also exposes `mass_matrix_low` or
`mass_blocks_low`. Compiled simple rows retain a float32 residual of their
source `dof_M0` constants; generic CRBA rows currently have zero residuals.
`mass_matrix_pair(qpos_batch)` returns owned dense high/low matrices at an
explicit query boundary. Retained position contexts own both planes. Component
smooth-force solves, discrete inverse mass operations and fresh/cached coupled
PGS, CG and Newton operators consume these words. The coupled device APIs accept
optional contiguous float32 MPS `mass_low` of shape `[batch,nv,nv]` on the dense
route, or `mass_blocks_low` and `tendon_armature_blocks_low` of shape
`[batch,component_nnz]` on the component route. Metadata is validated before
residual staging; selected operator words are copied into owned, admitted debug
storage without adding a shader buffer binding. Component exact-impedance row
solves also accept these residual inputs. Dense exact-impedance row solves,
effective implicit operators and general articulated CRBA still need precision
integration. A residual-bearing output is not a claim of complete binary64
physics parity or full solver/contact composition. See
[producing revisions and qualification](QUALIFICATION.md).

Development primal line evaluation retains regularizer and anisotropic friction
coefficient pairs through scalar and elliptic costs, slopes and curvature. The
unilateral entering-zone polynomial includes its constant term. Initial
cold/warm selection compares represented original-operator paired objectives;
joint/connect/weld regularizers retain compiled inverse-weight residuals in
existing constant bindings. Huber force-zone predicates and the remaining complete
solver/integrator compositions retain their later milestone owners.

Native heightfield prism EPA preserves computed witness words through world
transformation and contact publication. Scoped gates compare retained cylinder/
box positions, normals and distances at `2e-12`. Both terrain CCD algorithms
consume those retained words in constraint assembly; scoped dense/component
gates also compare the actual Jacobians, regularizers and reference accelerations.
The native-CCD cylinder and box rollouts pass their original trajectory/restore
gates. The complete rigid-heightfield Milestone 012 acceptance scope now passes under
the [accepted shared collision convention](QUALIFICATION.md#sequential-heightfield-qualification-012--2026-10-22).
This retains strict geometry, physical force and replay bounds; it does not
establish unrestricted binary64 equality or later solver/integrator compositions.


## Applied forces, damping and basic motors

Select a profile explicitly; the original `contact_free_euler_v1` remains the
unforced baseline. These three Euler profiles require contacts disabled. Version 0.4.0 also
provides additional profiles listed in [development coverage](DEVELOPMENT.md).

| Profile | Additional supported behavior |
| --- | --- |
| `contact_free_forces_euler_v1` | Per-call generalized forces and nonnegative linear joint damping. |
| `contact_free_motor_euler_v1` | The force profile plus stateless, fixed-gain, no-bias motors transmitted to hinge/slide joints. |

```python
simulation = MetalSimulation(model, batch_size=B,
                             profile="contact_free_motor_euler_v1")
simulation.step(ctrl=controls, qfrc_applied=forces)
```

Controls have shape `[B, nu]`; generalized forces have shape `[B, nv]`. Supply
finite host arrays or contiguous float32 MPS tensors. Inputs are held across
`step(steps=N, ...)` and expire at the next call; omitted values mean zero.
Inputs are copied and never modified. Host input validation/upload occurs before
the device loop; device inputs avoid host readback. Active invalid device inputs
propagate to per-world failure handling. Reset/restore clears sticky failures.

Damping follows MuJoCo's implicit Euler effective-mass solve, including the
`DAMPER` and `EULERDAMP` disable flags. Stored `qacc` remains physical acceleration;
Euler uses its separate effective acceleration to advance state. Motors support
control/actuator force clipping, summed moments and global/group disable. Other
transmissions, activation dynamics, non-fixed gains/biases, nonzero actuator
armature/damping and joint-level actuator-force limits are rejected.

Independent M1 checks covered 36 force/damping and 15 motor trajectories of
1,000 steps against CPU MuJoCo. Maximum observed qpos/qvel/physical-qacc errors
were approximately 4.83e-6 / 8.75e-6 / 2.54e-4 for force/damping, and
2.48e-6 / 5.15e-6 / 1.69e-5 for motors. These are fixture-specific results, not
universal error bounds. Public regressions cover malformed inputs, row failures,
reset/restore, changing inputs and the device-only stepping path.

Smooth M/bias queries can now accept models with actuators only if their actuator
armature is zero; they still do not compute actuator forces. Simulation validates the selected profile and actuator family; the published
motor profile remains limited to fixed-gain scalar motors. This distinction prevents unsupported inertia
terms from silently disappearing.

## Integrated Euler physics pipeline

The `integrated_euler_v1` stepping profile composes the native Metal Euler physics features into one unified pipeline:
- **Actuation:** Stateless scalar motors, servos, and affine gain/bias transmissions.
- **Fixed-joint tendons:** Multi-joint fixed wrap tendons with stiffness, damping, and armature.
- **Passive forces:** Rigid joint springs, linear and polynomial joint damping, body gravity compensation, and applied body wrenches (`xfrc_applied`).
- **Fluid forces:** Inertia-box body fluid drag plus per-geom ellipsoid fluid (added-mass, Magnus/Kutta lift, blunt/slender/angular viscous terms) with pinned body/geom selection, fluid viscosity, and wind.
- **Sensors:** Stateless current-state sensor queries (`sim.sensor_values()`) evaluated on GPU.
- **Unified coupled constraint solve:** Combines complete primitive collision manifolds across all 9 valid pairs among planes, spheres, capsules, and boxes, scalar joint limits, dry frictionloss, and joint/connect/weld equality constraints in one coupled Delassus system $W = J M^{-1} J^T + R$. Joint equality reserves 1 row, connect reserves 3 rows, and weld reserves 6 rows per equality, in arbitrary mixed order with deterministic row mapping (`eq_rowadr`/`eq_rownum`, total equality rows `n_eq_rows`). Body-body, body-world (world body 0) and site-site forms are supported for connect and weld, including transformed local anchors/sites, nontrivial weld relative poses and `torquescale` (zero torque scale reserves 6 rows with zero rotational rows). In the current source checkout, integrated Euler lowers condim 1/3/4/6 for pyramidal and elliptic cones, with anisotropic sliding, torsional and rolling friction. Pyramidal cone rows are expanded by dimension; elliptic contact blocks are solved together with their normal row. Both use contact-frame rotational Jacobians and reconstruct physical contact force/torque. This independently qualified subset is available from source on main; it is not in the released 0.4.0 wheel.
- Contact friction lowering expands MuJoCo geom friction `[slide, torsion, rolling]` to per-axis `[slide1, slide2, torsion, roll1, roll2]`; `<pair>` overrides retain their five coefficients. Standard geom mixing and pair priority are applied before lowering. `solreffriction` is honored for elliptic cones; MuJoCo defines it as ineffective for pyramidal cones. Unsupported dimensions and capacity overflow fail during construction.
- Solver development source contains distinct PGS, CG and Newton paths and a separate no-slip stage. Their complete option/contact/integrator composition is still under qualification. This is not a promise that selecting a solver merely aliases another algorithm, or that contact refinement substitutes for the pinned no-slip stage. `solver_diagnostics[0]` reports the final retained-system projected dual residual after no-slip, while `[1]` reports executed iterations. `solver_history` contains coarse samples of the optimizer's stopping metric, which can differ from the final dual certificate. `assembled_system()` exposes retained row data for independent checks. Warm-start state and rollback are owned by the simulation. The component-block sparse route contains PGS, CG and Newton operators. Scoped native gates cover the retained mass solve, accepted acceleration and generalized-force publication; complete sparse solver/contact/integrator composition remains under qualification.
- **Full primitive collision support:** Real multi-contact manifolds generated entirely on GPU via Separating Axis Theorem (SAT 15 candidate axes), Sutherland-Hodgman polygon clipping, and closest segment points. Box-box produces up to 8 contact points, plane-box up to 4, capsule-box / capsule-capsule / plane-capsule up to 2, and sphere pairs 1 point. Both $(A, B)$ and $(B, A)$ geometry orderings, explicit `<pair>`, `<exclude>`, and parent/welded body filtering are fully respected.
- **Generic convex collision and multiCCD:** the default `mjc_Convex` route uses source-precision GJK/EPA, including box/mesh face manifolds. Disabling `NATIVECCD` selects the separate libccd MPR implementation for generic rigid convex pairs, with the pinned analytic `mjc_fixNormal` refinement. The immutable model option specializes the shader before compilation. Curved pairs obtain extra witnesses by rotating both geometries in opposite directions about the primary contact point, tangent axes, $\pm 10^{-3}$ rad, then re-solving with distinctness tolerance $10^{-3}\min(\text{rbound})$; accepted extra witnesses inherit the primary penetration. Extra contacts are skipped with `MULTICCD` disabled and for sphere/ellipsoid involvement. Rigid alternate-path tests cover both orders, 16/32-vertex compiled mesh graphs, friction dimensions 1/3/4/6, trajectories and checkpoint replay. Milestone 012 separately qualifies the admitted alternate rigid-heightfield route. Deformable collision remains a later milestone.

Solving contact and joint constraints in one coupled Delassus system prevents the numerical divergence (exceeding 15% error) that occurs when constraints are solved sequentially or decoupled.

```python
sim = MetalSimulation(model, batch_size=B, profile="integrated_euler_v1")
sim.step(steps=N, ctrl=controls, qfrc_applied=forces, xfrc_applied=wrenches)
sensor_data = sim.sensor_values()
```

### Capacity limits and guards

Development `CapacityLimits()` defaults are `max_nv=32`, `max_pairs=32`,
`max_slots=50`, `max_rows=640`, `max_batch=16`, and a 1 GiB memory budget.
The 50 contact slots accommodate the pinned `mjMAXCONPAIR` manifold capacity.
Limits are admission budgets; they do not alter the model's solver iteration
count or tolerance. Callers can retain smaller budgets explicitly, including
`CapacityLimits(max_slots=48, max_rows=96)`.

- The dense row route applies when `nr <= 96` and `nv <= 32`. The larger
  block-row route and component mass storage use their selected layout's
  estimate. `integrated_scalable_v1` supplies defaults of `max_pairs=64`,
  `max_slots=64`, `max_rows=256` and the model's velocity count when no explicit
  limits are provided. Explicit limits remain authoritative. Every physical
  backing allocation must fit signed 32-bit indexing and the memory budget;
  overflow raises `CapacityOverflow` before GPU allocation.
- Contact row counts depend on cone and `condim`: pyramidal dimensions1/3/4/6
  require1/4/6/10 rows; elliptic dimensions1/3/4/6 require1/3/4/6 rows. Compaction
  reports active candidates separately from allocated capacity.
- Compiled joint, connect, weld, tendon, flex edge, flex vertex and flex strain
  equality row inventories are admitted. Flex and integrated implicit
  combinations remain under broader qualification; admission is not a claim
  of complete trajectory parity.
- Rigid collision lowering admits plane, sphere, capsule, box, cylinder,
  ellipsoid, compiled convex mesh hulls and heightfields. A concave source mesh
  uses its compiler-produced convex collision hull; original triangle surfaces
  remain separate for ray and mesh-SDF queries. Mesh bounds are64 compiled hull
  vertices per geom,256 total hull vertices and256 total hull faces.
  Heightfields retain at most64 rows/columns,4,096 data samples and8 geom
  instances. Mesh-heightfield uses the pinned common-CCD prism pipeline with
  up to50 contact witnesses. Heightfield-heightfield remains rejected.
- SDF lowering admits plugin-free compiled octrees and the five pinned bundled
  bolt/bowl/gear/nut/torus descriptors, including Plane-SDF (three manifold
  slots), analytic-SDF, mesh-SDF and SDF-SDF producers within their configured
  node and initpoint budgets, while HField-SDF reserves zero contact slots with
  the pinned unsupported warning. Third-party SDF plugin classes remain
  rejected. Milestone 013 qualifies the rigid integrated-Euler SDF scope;
  deformable flex-SDF and custom extension compositions retain Milestones 018
  and 019.
- Spatial tendon paths, limits, friction and equality are admitted by the
  integrated profiles, with source/compiler guards on unsupported armature
  combinations. Built-in USER actuator defaults and registered device-native
  USER extensions are admitted. Host Python numerical actuator callbacks are
  a separate unsupported route.
- Native force, actuator and sensor extensions execute their device-stage
  contracts within `MetalSimulation`; init/reset/snapshot/restore ownership is
  explicit. Full extension and deformable/contact/integrator composition
  qualification remains open.
- Mocap bodies follow the pinned compiler restriction: jointless direct
  children of world. Prescribed per-environment poses use `sim.set_mocap`.

These are development-source admission and API contracts. They do not change
published wheel contents or establish complete physics coverage.

### Subtree angular momentum query

Development `api.mj_angmomMat(sim, body)` returns an owned float32 MPS matrix
`[batch,3,nv]`. Its world-axis rows map generalized velocity to angular momentum
about the selected body's subtree center of mass (kg m²/s). The query combines
rotated principal inertia with the moment of body linear momentum; it preserves
simulation state and does not advance time. An optional validated `dynamics`
record follows the other spatial queries' batched contract.

Focused native tests pass for dense and component profiles across free, ball,
hinge, slide and welded bodies, off-center/rotated inertia, two environments and
state mutation. Independent CPU matrix and physical momentum-sum tests also
cover world subtrees and fixed zero-DOF models. These checks do not establish
complete flex, extension, solver or distribution qualification.

Development `api.mj_subtreeVel(sim)` also returns owned `[batch,nbody,3]`
`subtree_linvel` (m/s) and `subtree_angmom` (kg m²/s), in world axes. It evaluates
all supplied body motion without changing stored sensors or sleep scheduling.
This differs explicitly from upstream's persistent, sleep-filtered subtree sensor
cache update. Independent CPU comparisons and native dense/component tests pass
for the same mixed-joint cases, including state mutation and output ownership.
The package surface catalogue records this query contract separately from exact
C/Python signature compatibility.

Development `api.mj_local2Global(sim, pos, quat, body, sameframe=0)` returns
owned world position `[batch,3]` and rotation `[batch,3,3]` arrays without
stepping or changing the supplied state. All five pinned `mjtSameFrame`
alignments are covered: rotation-only alignment still transforms position
through the regular body frame. Local quaternion inputs are used as supplied,
without normalization. A `None` input omits its corresponding output, matching
the pinned C null-pointer behavior (the upstream Python binding requires arrays).
CPU oracle tests cover every alignment and optional-output combination;
native dense/component tests cover distinct worlds, articulated and fixed
bodies, state mutation/restoration and output ownership. These focused checks
do not qualify the remaining solver, flex or distribution work.

### Terrain manifold and compiled-grid storage

Terrain collision reserves the pinned fifty-contact bound per candidate pair
for sphere, capsule, ellipsoid, cylinder, box and compiled mesh hulls. Explicit
budgets must cover every reserved contact and its friction rows. The rover
example declares a two-pair budget rather than truncating each wheel manifold.
Grid dimensions and sample counts determine the terrain upload allocation;
there is no eight-geometry, 64-square or 4096-sample allocation ceiling. Signed
addressing and explicit memory budgets still constrain admission.

A native two-world 80×96 grid check passes both CCD choices, including contacts,
forces, nonzero steps and exact checkpoint replay. Host checks preserve every
sample and descriptor with nine terrain geometries. These scoped checks do not
qualify every terrain/integrator combination. Milestone 012 now qualifies its
complete rigid-heightfield scope using the accepted shared reference convention;
earlier stock-pinned branch-sensitive failures remain compatibility history.
State integration remains float32. Heightfield–heightfield collision is absent from the pinned dispatcher;
plane–heightfield emits no contacts.

### Native stages and state APIs

Development integrators distinguish the forward acceleration from the temporary
acceleration used to advance velocity. As in MuJoCo 3.10, implicit flex stiffness
correction changes the integration solve without replacing the public `qacc` or
its next-step warm start. Stored acceleration sensors sample the forward stage.
Eligible implicitfast midpoint DOFs are the explicit exception: MuJoCo overwrites
their final acceleration from the velocity increment. This is the intended state
contract; complete flex trajectory and restore qualification is still in progress.

- Development stage entry points: `mj_fwdPosition`, `mj_fwdVelocity`, `mj_fwdActuation`, `mj_fwdAcceleration` (unconstrained acceleration), and `mj_fwdConstraint` (coupled acceleration) consume generation-scoped prepared records. `mj_forward` and `mj_forwardSkip` orchestrate those stages. CPU checks cover publication order, control/applied-force overrides, foreign records and input mutation. Selected native prepared-chain tests pass; broader model and integrator compositions remain open. These functions have explicit batched return values and are not signature-compatible replacements for upstream functions.
- Development inverse dynamics: `mj_inverse` runs the complete prepared inverse stages; `mj_inverseSkip` can reuse a validated POS/VEL prefix. Both compute $M qacc + qfrc\_bias - qfrc\_passive - qfrc\_constraint$, with integrator-specific acceleration conversion when `INVDISCRETE` is enabled. The result is the generalized force required to produce the supplied acceleration; current actuator force is not subtracted. Explicit inverse queries preserve borrowed forward-stage storage and cache records, including on failure, using device snapshots. This incurs allocation overhead at the query boundary. `mj_inverseSkip(return_details=True)` also returns owned status and numerical intermediates, excluding the transient stage record. `mj_compareFwdInv` returns owned `[batch,2]` residuals from a validated constraint-stage record. Selected native legacy/integrated inverse rows, component implicit conversion and query restoration tests pass; full solver, flex and extension compositions remain open.
- Native state selectors: `mj_getState` and `mj_setState` conform to pinned `mjtState` bitmasks (TIME=1, QPOS=2, QVEL=4, ACT=8, HISTORY=16, WARMSTART=32, CTRL=64, QFRC_APPLIED=128, XFRC_APPLIED=256, EQ_ACTIVE=512, MOCAP_POS=1024, MOCAP_QUAT=2048, USERDATA=4096, PLUGIN=8192; groups PHYSICS=30, USER=8128, FULLPHYSICS=8223, INTEGRATION=16383) with atomic validation and per-world selection.

For a split evaluation in development source:

```python
from mujoco_metal import native_api as api
record = api.mj_fwdPosition(sim, return_record=True)
dynamics = api.mj_fwdVelocity(sim, record=record)
force = api.mj_fwdActuation(sim, record=record)
acceleration, status = api.mj_fwdAcceleration(sim, record=record)
acceleration, status, dynamics = api.mj_fwdConstraint(sim, record=record)
```

Each output is borrowed unless otherwise documented. A new position stage, reset,
restore or relevant input mutation invalidates cached reuse. Device input tensors
must identify captured storage; repeated host arrays are checked for matching
values at the explicit boundary. `mj_fwdConstraint` requires a published ACC;
it consumes that acceleration without another unconstrained solve. The selected
native chain test verifies this sequence; it does not qualify every model or
integrator combination.

`sim.assembled_system(recompute=True)` is a producer: it rebuilds borrowed
forward/solver workspaces and updates the retained multiplier buffer. Supplied
controls and applied forces become held inputs. For an observation that leaves
trajectory state intact, use
`sim.query_assembled_system(ctrl=controls, qfrc_applied=forces)`. This returns
owned device tensors for the current-state system and restores checkpoints,
held inputs, solver seeds, pending records and borrowed storage on success or
exception. It uses native physics and temporary device copies at this explicit
query boundary. These copies are not added to ordinary stepping. Returned
systems describe a new current-state forward evaluation, not the previous
accepted integration step; use `sim.accepted_step` for that stored result.

`api.mj_maxContact(model, geom1, geom2, has_margin=-1)` is a host model-only
utility for an upstream compiled `mujoco.MjModel`. It implements the pinned
3.10.0 per-pair contact-count bound without accessing simulation state or
dispatching collision/physics. Both geometry IDs must be in range; IDs and
`has_margin` accept signed int32 integers and reject booleans. Negative margins
select model precedence (global override, explicit pair, then geom margins);
zero selects no margin and positive values select a margin. All pinned geometry
types, both pair orders, multiccd/nativeccd flags and SDF seed counts are
included. This allocation query is distinct from the backend's manifold-specific
`pair_max_contacts` and total batch capacity, and does not qualify a collider.

Development split stepping is available as `api.mj_step1(sim)` followed by
`api.mj_step2(sim, ctrl=controls)`. Step1 evaluates POS/VEL, their sensors and
enabled energy diagnostics; step2 evaluates ACT/ACC/constraints and advances
one time step. Controls and applied forces may be installed between them.
Inputs are explicitly batched: controls `[batch,nu]`, generalized applied forces
`[batch,nv]`, and body wrenches `[batch,nbody,6]`. An invalid input rejects before
producer writes. Replacing POS or resetting/restoring state invalidates a pending
prefix. As in upstream split stepping, RK4 models use Euler for step2; implicit
models keep implicit integration.

`mj_step1(control_callback=...)` is an optional host extension. A Python callback
runs after the POS/VEL prefix and may return controls for step2; it is not GPU
native code. With `mjENBL_ENERGY` enabled, development `sim.energy` returns owned
`[batch,2]` potential/kinetic samples from the latest evaluated stages. Selected
native split-step and energy tests pass; broad integrator-composition
qualification remains pending. Full simulation copies and checkpoints carry
stored energy with the same rows as state and sensor samples. Restoring full
or selected rows preserves their stored samples without recomputing physics.
Malformed energy is rejected before state writes or extension callbacks. Older
simulation schema-1 checkpoints without the optional `energy` key clear the
selected stored energy rows; the next forward evaluation computes fresh values.
Without automatic energy, energy sensors or explicit energy evaluation,
diagnostics carry `energy=None`. Full simulation restore rejects an empty
environment selection before mutation.

`api.mj_energyPos(sim, record=None, *, env_ids=None)` and
`api.mj_energyVel(sim, record=None, *, env_ids=None)` evaluate potential and
kinetic energy from a coherent prepared POS or VEL record. Omitting `record`
uses the current published record. Both work with automatic ENERGY disabled,
update only their selected column/worlds, and return an owned `[batch]` MPS
tensor. They reuse prepared geometry/mass without rerunning forward physics.
Invalid/stale records, selections and memory admission reject before writes;
producer/publication failures restore diagnostics and scratch.

Explicit samples and energy-sensor storage are carried by full/selected
checkpoints and simulation copies. Owned `sim.flg_energypos` and
`sim.flg_energyvel` tensors expose each world's lazy computation flags.
Checkpoints carry these as the optional `[batch,2]` `energy_computed` field;
older checkpoints without it restore flags as zero. Reset clears the selected
flags, and compatible model rebuilds preserve samples while invalidating the
flags and rebuilding energy constants. A disabled full forward with no computed
potential-energy sensor clears both samples, matching pinned MuJoCo; an
explicit energy call does not enable automatic sampling. Current-state sensor
queries refresh flex geometry from current inputs and preserve stored step
diagnostics, prepared mass/geometry buffers and record validity, including on
exceptions. These explicit queries allocate rollback storage; they are not an
allocation-free stepping path.

Energy sensors use prepared mass and the pinned lazy-energy stage ordering,
apply cutoff before sensor history, and preserve pinned RK4 delayed sampling
with last-substage geometry and restored starting inputs. The development
energy/forward/sensor/capacity selections and later metadata/current-flex-query
correction gates pass at separately recorded revisions. See
[qualification evidence](QUALIFICATION.md#prepared-energy-apis-and-sensor-storage)
for exact counts and scope. Selected sleep and pulley/armature cases are tested;
complete retained-precision/lifecycle compositions, the full native suite,
clean-wheel execution and final demos remain open. These checks do not close a
milestone.

Explicit inverse queries also preserve pending split-step records, sleep
scheduling, stored sensor status and plugin device state. Registered plugins
must implement device snapshot/restore methods for this rollback contract;
host snapshots are not used as an implicit fallback.

Development standalone inverse stages are also available:

```python
record = api.mj_invPosition(sim, return_record=True)
dynamics = api.mj_invVelocity(sim, record=record)
forces = api.mj_invConstraint(sim, qacc=requested_acceleration, record=record)
```

The first two calls publish borrowed POS/VEL stages and replace or extend the
current prepared record. They skip sensors, do not advance state and do not run
actuation or a forward constraint optimizer. The pinned engine uses the same
velocity computations for forward and inverse dynamics. `mj_invConstraint`
returns owned `[batch,nv]` generalized constraint forces from the cached cost
gradient; `return_details=True` also returns an owned status. This primitive
uses the supplied continuous acceleration directly. Integrator-specific
`INVDISCRETE` conversion belongs to the complete `mj_inverse` pipeline.
Constraint-query scratch and borrowed stages are preserved even after a failed
reduction. Stale or mutated prefixes are rejected before physics writes.
Selected dense/component and legacy native stage comparisons, both contact cone
types, both equality/friction force signs, ownership, sensor preservation and
failure recovery pass in [`test_native_inverse_split_019.py`](tests/test_native_inverse_split_019.py).
This is development source; complete flex, sleep and plugin combinations still
require qualification.

Independent development checks now pass 41 native cases covering the prepared
forward chain, legacy and integrated inverse rows, all tested contact cone
dimensions, both equality-force signs, mocap input ownership, split stepping,
energy and forward/inverse comparisons. See
[`test_native_inverse_stages.py`](tests/test_native_inverse_stages.py) and
[`test_forward_stages_019.py`](tests/test_forward_stages_019.py) for the exact
fixtures and tolerances. This qualifies those cases on the pinned MuJoCo 3.10.0
target; broad integrator, solver and extension compositions remain open.

### Custom native forces

`NativePlugin` force callbacks consume the current native smooth stage through
the `dynamics` argument. `PluginType.FORCE` contributes to the passive force
bucket; `PluginType.ACTUATOR` contributes to the actuator bucket. Each contributes
once to the forward force sum. Prepared and ordinary forward paths use the same
classification. This protocol is separate from upstream bundled plugins.

`CustomMagneticForcePlugin(charge=..., b_field=(Bx, By, Bz), body=...)` applies
the Cartesian Lorentz force at a body's inertial COM and projects it through
the translational Jacobian. The field uses world axes; `body` may be a compiled
ID, body name, or `None` for all non-world bodies. The plugin requires a complete
VEL-stage `dynamics` record. It does not reinterpret angular or slide joint
coordinates as Cartesian velocity. Initialization prepares model topology;
runtime force evaluation uses device tensors without CPU physics or readback.
Its native projection, two-world 20-step trajectory and exact checkpoint replay
checks pass in [`test_magnetic_force_projection_019.py`](tests/test_magnetic_force_projection_019.py).
The optional `run_host` route requires explicit host-callback opt-in and uses
upstream COM velocity and force projection; it is a host route.

### Device-native MuJoCo USER actuator callbacks

`NativeActuatorUserPlugin` implements the `mjDYN_USER`, `mjGAIN_USER`, and
`mjBIAS_USER` callback slots without invoking Python numerical callbacks from
the simulation. Register an unbound subclass with `default_registry`; declare
the compiled actuator IDs it owns in its `dynamics`, `gain`, and `bias`
bindings. Its `run_user_actuator_device` method writes only those output slots
into borrowed device tensors: activation derivatives have shape
`[batch, max(na, 1)]`, and gain and bias each have shape
`[batch, max(nu, 1)]`. Dynamics values use activation-units per second; gain
and bias use the actuator-force units defined by MuJoCo. `compute_mask` is a
boolean device vector selecting worlds whose rows must be overwritten on this
evaluation. The callback is a pure ACT-stage evaluator and must not advance
persistent state because it can run repeatedly at RK stages or during a
velocity query. Use `advance_user_actuator_device` once per accepted step for
stateful logic. Declare additional persistent device storage with
`device_workspace_bytes`, which participates in Simulation capacity preflight.

The implicit actuator velocity derivative follows pinned MuJoCo 3.10 behavior:
its USER gain/bias derivative contribution is zero, even when the registered
force callback reads actuator velocity. The callback protocol does not accept
derivative planes and does not claim an exact implicit Jacobian for a custom
velocity-dependent USER law. Other supported built-in actuator families keep
their pinned derivatives.

An unregistered USER dynamics slot keeps MuJoCo's zero-derivative behavior;
unregistered USER gain and bias slots use unit gain and zero bias. Registrations
are checked against compiled actuator types and IDs before device initialization.
This Python oracle/contract is exercised in
[`test_actuator_user_callbacks_019.py`](tests/test_actuator_user_callbacks_019.py);
the registered native callback subset has passed its selected Apple MPS
qualification matrix (activation dimensions 1/2/3, Euler/RK4/implicit, defaults,
replay and accepted-world failure isolation). This does not translate arbitrary
Python callbacks or qualify every custom plugin composition.

### Mass queries in development source

`mj_fullM` returns an owned `[batch,nv,nv]` mass including joint/tendon armature;
this explicitly requested conversion may expand component storage. `mj_mulM`
applies dense or component mass to `[batch,nv]` or `[batch,nrhs,nv]` without
expanding sparse mass. `mj_mulM2`, `mj_solveM`, and `mj_solveM2` return owned
`(value,status)` tensors. Status is `[batch]` int32; non-SPD/nonfinite/overflow
worlds report 2 and return zero. The factor convention is pinned descending
$M=L^T D L$: `mj_mulM2` applies $\sqrt D L$, and `mj_solveM2` applies
$\sqrt{D^{-1}}L^{-T}$. These are not symmetric principal matrix square roots.
Queries preserve borrowed stage storage, with allocation at the query boundary.
`mj_factorM(sim, *, dynamics=None)` returns owned factors without modifying
the simulation's prepared mass factor or stages. Its result contains `nv`,
`status`, and `blocks`; each block has device `dof_ids`, unit lower-triangular
`L`, diagonal `D`, and `Dinv`. Component input retains local blocks, including
tendon armature, without expanding a global dense matrix. A failure in any
component zeros every factor block for that world and reports status 2;
healthy worlds remain independent. This backend counterpart returns explicit
factors rather than writing upstream `MjData.qLD`.
Pinned CPU fixtures cover multiple worlds, free/ball/hinge/slide chains,
independent components, tendon armature and several RHS. Selected dense and
component native query checks now pass, including the public query's stage
preservation and pinned armature mass. Broader compositions remain under
qualification; these additions are not in the published wheel.
The factor query is checked against the pinned engine's actual CSR `qLD`
and `qLDiagInv`, including multiple worlds, component-local storage, and owned
output mutation. The focused mass-query packet passes 16 cases (nine CPU,
seven native MPS), including both public dense/component stage-preservation
fixtures, native failure isolation, zero DOFs and empty RHS batches. This does
not qualify every sleep, contact or plugin composition.

### Spatial queries in development source

The following device query implementations are available from
`mujoco_metal.native_api` in development source. Pinned CPU comparisons cover
free/ball/hinge/slide chains, welded/static bodies, world/local frames and all
five camera modes. Selected native smooth-stage Jacobian and Jacobian-dot
checks now pass, including distinct worlds and indexed MPS buffers under the
default MPS device. Remaining compositions are under qualification; this is
not an additional claim for the published 0.4.0 wheel.

- `mj_jac`, `mj_jacDot`, `mj_jacBody`, `mj_jacBodyCom`, `mj_jacGeom`,
  `mj_jacSite`: return owned translation/rotation Jacobians, each `[batch,3,nv]`,
  in world axes. Body origin and inertial COM are distinct. `mj_jacSubtreeCom`
  returns the mass-weighted subtree COM translation Jacobian.
- `mj_jacPointAxis(sim, point, axis, body)` returns owned point and axis
  Jacobians `[batch,3,nv]`. Both inputs use world coordinates; the axis is not
  normalized. Each axis column is the angular Jacobian column crossed with
  that vector. Focused CPU and native checks cover all joint families, static
  bodies, zero and nonunit axes, independent tangent differences, and prepared
  simulation preservation.
- `mj_contactForce(sim, contact_id, record=None)`: consumes a completed coherent
  native forward record and returns owned `[batch,6]` force/torque in the contact
  frame. The integer selects a native candidate slot; CPU compact contact indices
  have a different ordering. Invalid slots, inactive contacts and failed worlds
  return zero. Both coupled cone outputs and legacy condim 1/3 pyramidal outputs
  are handled on the device. This query does not detect contacts or run a solver.
  CPU ownership/source-decode checks and ten native public forward fixtures pass,
  covering both cones, condim 1/3/4/6 and the two legacy contact profiles. Broader
  flex, sparse-runtime and release-wheel compositions remain under qualification.
  Reset, restore or mutation invalidates a prepared record.
- `mj_objectVelocity`, `mj_objectAcceleration`: return owned `[batch,6]` values
  in angular-then-linear order, centered on a body inertial/regular frame,
  geom, site or camera. `flg_local=0` uses world axes; `1` uses object axes.
  Acceleration uses current velocity and supplied/owned `qacc`, the pinned RNE
  gravity convention and rotating-frame correction; it does not solve forward
  constraints. Supply matching `qvel`/`qacc` when querying an explicit stage.
- `mj_applyFT(sim, force, torque, point, body)`: returns the generalized wrench
  contribution `[batch,nv]`; it does not mutate held applied forces. Force and
  torque are world vectors `[batch,3]`, and either may be `None` for zero.

Queries evaluate current smooth state by default. An optional `dynamics=` stage
avoids that evaluation; its borrowed inputs must still describe the requested
state. Host arrays are staged at the explicit input boundary. Math remains on
the simulation device, and temporary forward storage is restored after queries.

### Contact sensors in development source

The current source CONTACT evaluator supports all compiled output slots and the
`found`, `force`, `torque`, `dist`, `pos`, `normal` and `tangent` fields. It follows
the pinned engine's object filters and `none`, `mindist`, `maxforce` and
`netforce` reductions. Detected contacts without active solver rows contribute
to the found count and geometry outputs, with zero force. Net force and torque
are reduced in world coordinates about the force-weighted contact centroid.
Empty and broadphase-rejected candidate slots publish empty records.

Native query gates cover 30 matching contacts, four output slots, all fields
and reductions, both cones, condim 1/3/6, inactive gap contacts and selected
world preservation against pinned CPU contact data. Original spatial sensor
trajectory and tactile gates also pass. These are scoped source checks, not
complete sensor/contact/integrator qualification or released-wheel evidence.

### Spatial sensors across integrated profiles

Development source evaluates touch, contact and joint/tendon limit-force
sensors under integrated Euler, scalable Euler, RK4, implicitfast and implicit.
Native source-oracle gates exercise independently active joint and tendon limits,
an inactive world, physical touch/contact responses, stored pre-integration
samples, current-state reads, nonzero motion and exact checkpoint replay.

An additional 30-case native matrix covers both CCD options and every integrated
profile with compiled mesh, mesh-SDF and heightfield assets. It checks all six
rangefinder output fields and source-ordered mesh/SDF distance, normal and
endpoint queries, stored samples and replay. Heightfield distance **sensors**
are rejected by pinned MuJoCo itself; heightfield rangefinders are covered.
Physical collision masks remain separate from query eligibility. These scoped
checks remove the old Euler-only spatial/force-sensor admission guards; they do
not qualify all sensor/extension/sleep/history compositions or a released wheel.

### Global scene rays in development source

`native_api.mj_ray` accepts one origin/direction `[B,3]` per world;
`mj_multiRay` accepts origins `[B,3]` and directions `[B,N,3]`.
Both return an owned dictionary of MPS tensors: `distance`, `geomid`, `normal`
and `status`. Missing hits have distance/ID `-1` and zero normal. Status `1`
marks a nonfinite ray/pose or near-zero direction; status `2` marks invalid
SDF arithmetic. Failure is per ray and does not advance simulation state.
The signatures and returned tensors differ from upstream output pointers.
The direction thresholds preserve MuJoCo 3.10's distinction: `mj_ray` checks
norm against `mjMINVAL` (`1e-15`), while `mj_multiRay` checks squared norm.
Primitive quadratic intersections also use `mjMINVAL` for their coefficient
test. Scaling a direction can therefore change eligibility, not only the
returned ray parameter.

The scene includes visual geoms even when their collision masks are zero.
Six-entry `geomgroup`, `flg_static`, body exclusion and material/geom visibility
follow the pinned engine filters. `mj_multiRay`'s optional `cutoff` eliminates
geom bounding spheres; it is not a maximum intersection distance. Directions
need not be unit. The pinned SDF march normalizes its direction internally and
returns physical distance, while analytic intersections retain ray parameters.
`mj_rayMesh` and `mj_rayHfield` query a specific asset without visual filters.
`mju_rayGeom(sim, pos, mat, size, pnt, vec, geomtype)` queries explicit primitive
poses independently of scene and forward-stage storage. Inputs are `[B,3]`
except row-major matrices `[B,3,3]`; one plane, sphere, capsule, ellipsoid,
cylinder or box type applies to the batch. It returns owned `distance`,
`normal` and `status` tensors, with per-world invalid-input isolation.

`ray_queries.MetalRayQueries` is also usable with compiled model assets and
device poses independently of the stepping profile. Triangle/heightfield assets
are packed dynamically; non-convex mesh rays do not require convex contact
hulls. Model compilation and asset preprocessing remain host operations.
The constructor captures model constants; rebuild it after model edits. Runtime
rays and nearest-hit decisions execute on Metal without CPU physics fallback.
Site rangefinder sensors use the same scene intersections and filters,
including bundled and plugin-free SDFs, non-convex meshes and dynamically
packed heightfields. Their output fields and selected-world writes follow the
stored sensor contract.
Plugin-free SDF meshes retain all three compiled octree word planes in the
shared decoder layout, with one captured block for each shared mesh asset.
The query memory budget covers its captured assets, owned outputs and shader
parameter bindings. Caller inputs, simulation storage and temporary saved
forward workspaces are additional memory. Source gates compare default and
provided-stage queries, asset/filter behavior, non-convex mesh holes, SDFs,
small directions, plugin-free octree hits and misses, heightfield side hits and capacity rejection with the pinned
CPU engine; they also check prepared-stage and state preservation.
These development APIs require source qualification separately from release
wheel coverage. They do not add a Metal renderer.

### Camera rangefinders in development source

`<rangefinder camera="eye" data="dist dir origin point normal depth"/>`
evaluates a depth image on Metal. Pixels use the camera's compiled resolution
and appear in row-major order, with row zero at the top and rays through pixel
centers. Each pixel stores the selected fields consecutively. Perspective
cameras support either `fovy` or intrinsic focal/principal-point parameters;
orthographic cameras produce parallel rays with different origins.

The current source computes fixed, track, track-COM, target-body and
target-body-COM camera frames from the prepared body poses and masses. Runtime
camera poses, pixel rays, intersections and optical depth execute on the GPU.
`dist` is distance along the ray, while camera `depth` projects the hit onto
the optical axis. Missing hits have distance/depth `-1`, zero direction, point
and normal, and retain their ray origin. This is geometric sensing, not image
rendering or an RGB camera.

Independent native gates compare all five camera modes, perspective and
orthographic projections, intrinsic lenses, every output field, selected
worlds, mixed site/camera sensors, stored step samples, interval sampling,
delayed linear interpolation and exact checkpoint replay with pinned MuJoCo.
The allocation inventory includes pixel topology, captured camera constants
and the scene assets. These checks do not close all sensor/geometry/solver
combinations or qualify a released wheel.

The [optical inspection carousel](examples/optical_inspection.md) demonstrates
stored perspective and orthographic depth images with independent CPU checks.

`CAMPROJECTION` projects a site into a camera's pixel coordinates and shares
the same native camera-frame construction, including every tracking mode.
It reproduces pinned MuJoCo's `cam_project`: this function uses focal length
and image center, ignores principal-point offsets, and applies its perspective
projection formula even for a camera marked orthographic. These semantics
are distinct from the camera RANGEFINDER lens model. Multiple-camera record
layout, mount rotations, selected worlds, stored steps and checkpoint replay
have separate native checks.

### Flex and skin rays in development source

`mj_rayFlex(sim, flex_layer, flg_vert, flg_edge, flg_face, flg_skin, flexid,
pnt, vec)` queries one compiled flex at the current simulation state. Origins
and directions are `[B,3]`. The position pipeline and ray intersections execute
on device while saved prepared stages and accepted simulation state are
preserved. Vertex spheres, edge capsules and triangle/tetrahedron faces follow
the pinned visibility flags and tetrahedron layer selection. Nearest vertex IDs
are local to the selected flex; source face order and hit/vertex tie rules are
retained. This query does not imply qualification of deformable collision or
complete deformable dynamics.

`mju_raySkin(sim, face, vert, pnt, vec)` takes explicit host integer topology
`face[nface,3]` and current float32 world positions `vert[B,nvert,3]`; the counts
are derived from their shapes. This utility queries supplied geometry without
evaluating skin animation or advancing physics. Both APIs return owned MPS
`distance`, `vertid`, `normal` and `status`; the normal is an additional output
compared with upstream `mju_raySkin`. Misses have distance/vertex ID `-1` and
zero normal. Status `1` isolates invalid rays/nonfinite vertices; `2` isolates
invalid arithmetic. Empty skin topology returns an ordinary miss.

`MetalRaySurface` also accepts immutable topology from `lower_ray_flex` or
`lower_ray_skin` and explicit contiguous MPS vertex positions. Its budget
covers captured topology, owned outputs and shader bindings; caller vertices,
saved simulation workspaces and other query objects are additional memory.
Topology and radius are captured constants: rebuild the program after model
edits. Tests compare all visibility flag combinations, deformed batched inputs,
tetrahedron layers, normals, local vertex selection, empty/degenerate faces,
invalid-world isolation and prepared-state preservation against MuJoCo 3.10.

### Position manifold utilities in development source

`mj_integratePos(sim, qpos, qvel, dt)`,
`mj_differentiatePos(sim, qpos1, qpos2, dt)` and
`mj_normalizeQuat(sim, qpos)` execute joint-coordinate mathematics on Metal.
Positions are `[B,nq]` and tangent velocities are `[B,nv]`; host arguments are
explicitly staged as float32 MPS tensors. Every call returns an owned `qpos`
or `qvel` tensor and an int32 `status[B]`. Unlike upstream in-place output
pointers, these APIs preserve caller tensors, accepted simulation state and
prepared forward records. They also work through `MetalPositionQueries`
without constructing a simulation or invoking CPU physics.

Free-joint translation, hinge/slide scalars and ball/free local quaternion
rotations follow MuJoCo 3.10. Quaternion signs are preserved by normalization;
zero or sub-`mjMINVAL` quaternions become identity. Finite float32 `dt` may be
negative. Integration accepts zero `dt` and still normalizes quaternions;
differentiation requires a nonzero value and chooses the source shortest signed
rotation. Nonfinite inputs produce status `1`; arithmetic overflow produces
status `2`. Failed position rows preserve the input and failed velocity rows
return zero. Invalid shapes, devices and nonrepresentable `dt` are rejected
before dispatch. The query memory budget covers static joint metadata,
dispatch bindings and one result/status allocation; retained results and
caller/simulation storage are additional memory.

### Finite-difference derivatives in development source

`native_api.mjd_stepFD(sim, eps=1e-6, flg_centered=False)` returns owned
device tensors `DyDq/DyDv/DyDa/DyDu` and `DsDq/DsDv/DsDa/DsDu`, plus
`status[B]`. Step Jacobians are transposed by input coordinate: state outputs
have trailing size `2*nv+na`, and sensor outputs have trailing size
`nsensordata`. The first dimension is the batch, so a result such as
`DyDq[b, i]` is the next-state derivative for tangent DOF `i` in world `b`.
Position inputs are perturbed in joint tangent coordinates, including free and
ball-joint quaternions. Controls use the pinned range-aware forward/backward
stencil independently per world; other inputs use forward differences by
default or centered differences when requested. Epsilon is rounded to
float32 for the native backend. The pinned CPU engine uses binary64, so small
epsilon values can amplify native output rounding; the derivative precision
contract and cross-feature qualification are still under review. `mjd_stepFD`
is a package API corresponding to the source's internal step derivative
routine; it is not a same-named upstream Python binding.

`native_api.mjd_transitionFD(sim, eps=1e-6, flg_centered=False)` returns
control-theory `A[B,nx,nx]`, `B[B,nx,nu]`, `C[B,nsensordata,nx]` and
`D[B,nsensordata,nu]`, where `nx=2*nv+na`, plus `status[B]`.
`native_api.mjd_inverseFD(sim, eps=1e-6, flg_actuation=False)` returns
transposed force derivatives `DfDq/DfDv/DfDa[B,nv,nv]`, sensor derivatives
`DsDq/DsDv/DsDa[B,nv,nsensordata]`, the source packed mass derivative
`DmDq[B,nv,nM]`, and `status[B]`. The packed mass output follows MuJoCo's
`qM` diagonal-then-ancestor order. `flg_actuation=True` subtracts the native
ACT-stage generalized force before differentiating.

Every perturbation restarts from the same full device checkpoint. State,
held controls/forces, histories, warm starts, sensors, sleep state, plugin
state, mutable NumPy bookkeeping, cache contents and prepared-record identity
are rolled back after success and exceptions. Plugin extensions must supply
`device_snapshot()`, `device_snapshot_bytes()` and `restore_device(payload)`
hooks for derivatives. The byte bound must cover the complete rollback payload
before snapshot allocation. Stateless extensions inherit the zero-byte contract.
Failed worlds receive zero derivative rows and retain a nonzero status; healthy
worlds continue. The query budget is checked for owned derivative outputs,
perturbation buffers and reusable rollback storage before those allocations.
These source APIs perform no CPU MuJoCo physics or device-value readback in the
finite-difference loop. As in the pinned engine, `mjd_stepFD` permits RK4 but
rejects actuator history; `mjd_transitionFD` also rejects RK4;
`mjd_inverseFD` rejects RK4 and noslip iterations.
They remain development APIs requiring native qualification and do not add
release-wheel coverage.

### Analytical quaternion derivatives in development source

`mjd_subQuat(qa, qb)` accepts contiguous float32 MPS tensors `[B,4]` and returns
owned `Da` and `Db` matrices `[B,3,3]` for local rotational perturbations.
`mjd_quatIntegrate(vel, scale)` accepts `[B,3]` angular velocities and a finite
float32 scalar and returns owned `Dquat`, `Dvel` `[B,3,3]` and `Dscale` `[B,3]`.
Following MuJoCo 3.10, `Dvel` differentiates **scaled** velocity; multiply by
`scale` to differentiate the original velocity. These analytical Metal kernels
operate independently of a simulation and do not call CPU physics.

Both utilities return int32 `status[B]`: `0` success, `1` nonfinite inputs,
`2` arithmetic overflow. Failed rows contain zero derivatives. Public tensor
admission and memory-budget checks precede device allocation; inputs are not
mutated. The budget covers program bindings plus one result/status allocation;
caller inputs and previously retained results are additional memory. Native
qualification is still in progress. These functions do not establish complete
transition or inverse finite-difference analysis support.

### Equality activation, reset, snapshots and failure

`mj_copyState(src, dst, spec=StateSpec.ALL, *, src_env_ids=None,
dst_env_ids=None)` copies selected state components between simulations with
identical compiled models on the same device. This is a batched backend
signature, rather than upstream's model/data argument list. Selections pair in
supplied order, may use different batch sizes, and must contain unique valid
world IDs with equal lengths. Omitted selections mean all worlds. Overlapping
same-simulation copies stage every source row before writing any destination.

All pinned state bits and composite masks are supported. Position and velocity
also copy their retained precision words; a source component changed directly
or replaced is privately reconciled without modifying its owner or shadow.
Values are copied literally, including signed zero, nonfinite values and
unnormalized mocap quaternions. This operation does not validate values for a
subsequent physics step. Zero masks and zero-width components leave state and
prepared records unchanged. Invalid masks, layouts, selections and memory
budgets fail before writes. Immutable inference tensors are rejected as
destination backings before any writes; inference source tensors remain valid.

Unselected components/worlds, acceleration, stored sensors/energy, solver
workspace views and plugin callbacks are untouched. Successful nonempty copies
invalidate destination prepared records and lower-level position contexts;
these are rebuilt on demand. A post-write exception restores destination data,
precision, epochs and previously coherent records. No FK, collision, solve,
history callback, CPU physics or numerical device readback is evaluated by the
copy operation. It returns `None`. Full simulation checkpoints and copies carry
additional derived storage and extension state; selected state copying is not
an alias for `mj_copyData`.

`mj_stateSize(model, sig)` computes the flat vector width from compiled model
metadata. `mj_extractState(model, source, srcsig, dstsig)` extracts an owned
batched tensor with pinned upstream field ordering, including history, equality
activity, mocap and plugin-state widths. These two utilities use upstream
`mjtState` masks. They are distinct from the backend dictionary interface and
its `StateSpec` masks in `mj_getState`/`mj_setState`. Extraction copies even
nonfinite values and does not admit them as simulation state. CPU tests compare
every valid mask's size and individual/composite extraction with pinned MuJoCo;
native extraction passes its selected batched ownership and device checks.
Broader state/API composition remains under qualification.

```python
sim.set_equality_active(values, env_ids=None)  # persistent per-env, per-equality booleans
sim.set_mocap(pos, quat=None, env_ids=None)  # prescribed per-env mocap poses
sim.reset(env_ids=None, qpos=None, qvel=None, eq_active=None, mocap_pos=None, mocap_quat=None)
sim.reset_to_keyframe(key_id, env_ids=None)  # pinned mj_resetDataKeyframe semantics
sim.copy_environment(src, dst)
state_rows = sim.state.snapshot()  # narrow device-state snapshot
sim.state.restore(state_rows)
checkpoint = sim.snapshot()  # full trajectory checkpoint, including solver seeds
sim.restore(checkpoint)
```

- `set_equality_active` accepts host boolean/integer arrays of shape `(neq,)` (broadcast to the selected worlds) or `(len(env_ids), neq)`, or contiguous int32/bool MPS tensors of the same shapes. Device tensors are copied, never borrowed or modified. `env_ids=None` selects all worlds. Validation is atomic: malformed input leaves every world unchanged. Changes take effect on the next step or assembly, invalidate cached assembly/diagnostics, and never clear sticky per-world failure status. Releasing an equality clears its stale rows, multipliers and generalized force on recomputation; reattaching reuses the compiled reference anchors/poses.
- `reset` with `eq_active=None` restores compiled `eq_active0` defaults for the selected worlds; an explicit `eq_active` array overrides them. `mocap_pos`/`mocap_quat=None` restore compiled reference frames; explicit arrays override. Unselected worlds are untouched. Reset clears sticky failure status for the selected worlds only. `sim.reset` additionally clears held per-call inputs (`ctrl`, `qfrc_applied`, `xfrc_applied`) for the selected worlds and invalidates cached assembly.
- `set_mocap` accepts host arrays or contiguous float32 MPS tensors: `(nmocap, 3/4)` broadcast to the selected worlds or `(len(env_ids), nmocap, 3/4)` per world, or a single `(…, nmocap, 7)` posquat array with `quat=None`. Inputs are copied, validation is atomic, sticky failure is preserved, changes take effect on the next step/assembly.
- `reset_to_keyframe` mirrors pinned `mj_resetDataKeyframe`: time to `key_time`, qpos/qvel/mocap to the key values, qacc/status cleared, equality activity to compiled defaults, held controls to `key_ctrl` for the selected worlds. Invalid key ids fail atomically.
- `copy_environment` copies every state row (qpos/qvel/qacc/time/status/eq/mocap) src to dst and bumps generation.
- `DeviceState.snapshot()` captures device-state rows and is not a full trajectory checkpoint. Use `MetalSimulation.snapshot()` and `restore()` for exact replay: they also carry acceleration and constraint warm starts, held inputs, stored energy, sensor/history storage, delay rings and extension state. Restoring only kinematic rows cannot reproduce the rounding of a later solve with different retained seeds.
- Development device-state snapshots use schema version 7, including canonical residual words for position and velocity, warning statistics and reset epochs, plus equality/mocap/activation fields when present. Older schemas remain validated on restore: a version-1 snapshot cannot restore a model with equalities, versions below 3 cannot restore mocap bodies, and versions below 4 cannot restore activation storage. Schemas below 7 initialize zero position/velocity residual words; schema-7 words must preserve the float32 projection and canonical residual representation. Schemas below 5 restore zero warning history and schemas below 6 restore legacy reset epochs. Model/profile/dimension mismatches are rejected before writes. Simulation-level snapshots have their own schema and include the nested device-state snapshot.
- Model changes are shared by the batch, not per environment: `ModelLifecycle.recompute_body_masses` (via `mj_setConst`) and `update_geom_contact` (friction/solref/solimp/margin/gap) are host preparation utilities with transactional validation; reference body/geom/site poses have a validated `update_reference_frames` route; geometry shapes/types and structural changes require a recompiled model. `recompute_body_inertias` updates diagonal inertia and inertial quaternions, rejecting changes that alter the compiled sparse inertia layout. `MetalSimulation.apply_lifecycle` adopts a rebuilt lifecycle/model into a live simulation atomically (structural-count compatibility required): device stages are rebuilt and swapped, live state and held inputs preserved, fingerprints/generation advance, caches invalidate. On any failure the simulation is untouched and keeps stepping. Development device state owns activation, history, userdata, warm-start acceleration, controls and applied forces. Registered extensions must provide the documented lifecycle and device rollback hooks; this does not imply support for arbitrary upstream plugins. Explicit state/query boundaries may synchronize for validation. Profile/model admission and source qualification remain separate from state storage.
- A failed physics step rolls back physical state/time for that world and stays sticky until reset/restore; an accepted activity change is persistent input state, not a partially applied step.

Try the [magnetic crane demo](examples/magnetic_crane.md), the [latch-and-release cargo bridge demo](examples/cargo_bridge.md), the [clockwork parcel sorter demo](examples/clockwork_parcel_sorter.md), the [robotic marble music machine demo](examples/marble_music_machine.md) or the [spacecraft force-control demo](examples/space_docking.md), or use the
[installation and diagnostic guide](INSTALL.md) for `pip install mujoco-mac-metal`
and `mujoco-metal doctor --gpu`. Install version 0.4.0 for the additional bounded profiles.

### Sparse query boundaries in development source

`mj_kinematics`, `mj_comPos` and `mj_comVel` expose owned, batched current-state
Cartesian fields from the native smooth pipeline. Kinematics returns body,
inertial, geom and site positions/rotation matrices, body quaternions and joint
anchors/axes. `mj_comPos` returns `subtree_com[B,nbody,3]`, spatial inertia
`cinert[B,nbody,10]` and motion DOFs `cdof[B,nv,6]`; zero-mass subtrees use the
pinned inertial-position fallback. `mj_comVel` returns `cvel[B,nbody,6]` and
`cdof_dot[B,nv,6]` in rotation:translation convention. These full-state queries
preserve simulation state and prepared records rather than updating upstream
sleep-filtered caches. A validated `dynamics=` smooth stage may be supplied.
Additional output/scratch and rollback storage is checked against the query
memory budget before allocation. CPU oracle checks and native public queries
pass selected dense/component fixtures with CPU fallback forbidden, prepared
records preserved and output retention through reset. These checks do not
establish full sleep, mocap or model-lifecycle composition qualification.

`mj_transmission(sim)` returns owned `actuator_length[B,nu]`, dense
`actuator_moment[B,nu,nv]` and `status[B]` from the production native POS stage.
The dense moment representation expands MuJoCo's packed moment rows; actuator
velocity belongs to VEL and is not returned by this query. The active profile
must admit the model's transmission family. Outputs survive reset and subsequent
queries. Prepared stage owners, plugin state and workspaces are restored on
success and exception. Preflight accounts for rollback storage, temporary POS
contexts and owned outputs. Focused native CPU-oracle checks pass the admitted
integrated transmission families, the legacy scalar motor profile, empty
outputs, reset/restore, prepared-owner retention and failed-plugin rollback.
These checks cover the query contract and selected fixtures, separately from
full transmission/solver/integrator composition qualification.

The native runtime check implementations mirror `mj_checkPos`, `mj_checkVel`
and `mj_checkAcc`: they report the first bad coordinate per world, update
warning counts and last-info indices, filter velocity/acceleration checks to
awake DOFs, and apply `mjDSBL_AUTORESET` on device. A mixed-world reset carries
an explicit row-valid mask through recovery producers and prepared ACC and
CONSTRAINT consumers; invalid cached rows return status 3 and zero numerical
outputs, while healthy rows retain their borrowed stage owners. `mj_checkAcc`
records the warning before its selected-world forward recovery. CPU source and
contract tests pass. Native MPS mixed-world checks for dense, component and
legacy contact routes are pending independent qualification; this is not yet a
full physics-closure claim.

`mj_rnePostConstraint(sim, forward_result=None, qacc=None)` returns owned
`cacc`, `cfrc_ext`, `cfrc_int` `[B,nbody,6]`, `subtree_com[B,nbody,3]`,
`qacc[B,nv]` and `status[B]` from native post-constraint RNE. A supplied
forward bundle must be coherent and belong to this simulation. Without one,
native forward stages are evaluated inside a transaction that restores state,
prepared records and plugin workspaces. A float32 MPS acceleration override
isolates post-stage math from the forward solver and omits its low residual.
Failed worlds return zero fields with their status. Budget admission covers
rollback, query scratch, output and peak temporary storage. Sensor-free models
allocate a query-local RNE workspace.

External spatial forces follow pinned MuJoCo: applied body wrenches, rigid
geom contacts and connect/weld equality forces. The upstream routine skips flex
contacts and joint/tendon/flex equality contributions to `cfrc_ext`; their
dynamical effects still enter the acceleration and internal force calculation.
Selected native post-stage, legacy contact, sleep and rollback checks pass.
Full end-to-end constraint-solver composition remains under qualification;
a shared-acceleration oracle does not establish forward-solver correctness.

`mj_rne(sim, flg_acc=1, qvel=None, qacc=None, dynamics=None)` returns owned
batched rigid-body recursive Newton–Euler generalized forces. It includes
gravity and Coriolis terms; `flg_acc=0` omits acceleration. As in pinned MuJoCo,
joint/tendon armature and applied, passive, actuation and constraint forces are
excluded. This full-state query evaluates every body without updating upstream's
sleep-filtered persistent output. CPU oracle checks cover free, ball, hinge and
slide chains with rotated inertia and gravity disabled. Native dense/component
query fixtures pass with CPU physics forbidden and prepared state preserved;
this interface does not establish full dynamics coverage.

Prepared `mj_mulJacVec` and `mj_mulJacTVec` consume a coherent CONSTRAINT
record. Inputs have explicit batched dimensions; outputs own their storage.
The row dimension uses the backend's reserved canonical rows, rather than the
CPU engine's compact active rows. Inactive rows and failed worlds contribute
zero. State changes invalidate the prepared record. These queries consume
packed CSR directly when supplied; they do not assemble rows or rerun the
forward solver. Native dense fixtures qualify both cones and condim1/3/4/6.
Integrated sparse producers and their full physics composition remain under
qualification.

The component-block profile uses `mass_blocks`, immutable
`mass_block_layout` metadata and, when nonzero, `tendon_armature_blocks`.
Explicit inverse queries multiply these blocks directly; they do not reconstruct
a global dense mass matrix. Fixed and spatial tendon Jacobians are prepared
before armature projection. Supplied stage dictionaries must match the compiled
model layout, device, dtype, shape and finite-value contract. Supplying both
`poses` and `dynamics` requires their position-record identity to match.

Inverse constraint queries assemble canonical rows without running the forward
optimizer. Reserved inactive rows contribute no inverse force even if their
impedance storage is positive. Pinned CPU tests cover bilateral activity and
pyramidal/elliptic contact cost gradients for condim3/4/6, including all three
elliptic cost regions. Selected native inverse row and producer checks now
pass; complete solver, integrator and flex compositions remain open.
These changes describe development source and do not change the published wheel.

### Development standalone geometry distance

`native_api.mj_geomDistance(sim, geom1, geom2, distmax)` returns independent
MPS tensors: `distance[B]`, `distance_low[B]`, `distance_tail[B]`,
`fromto[B,6]` and int32 `status[B]`. The two geom IDs and bound are host
configuration; a finite bound is rounded to the float32 query input, and
negative bounds are accepted. The witnesses follow the caller's geom order;
no witness returns zero endpoints and the bound. The query uses the same
compiled scene operands and source CCD/SDF callback pipeline as geometry
sensors, independently of physical masks and the sensor-disable flag.

A dedicated retained-precision FK owner prevents distance calls from
overwriting borrowed stepping transforms, mass/constraint stages, stored
sensors, warm starts or histories. Optional `dynamics=` consumes a validated
native smooth-stage record. All query/FK backings and the returned output
are counted before allocation; aggregate package-owned memory is checked at
the public boundary. Query configuration changes replace a single cache at
a host boundary; the replacement peak includes its existing backing.
This is a batched backend counterpart, not the upstream pointer signature.


### Public canonical history APIs in development source

`mj_readCtrl(sim, actuator_id, time, interp=-1)` returns an owned MPS `[B]`
control tensor; `mj_readSensor(sim, sensor_id, time, interp=-1)` returns owned
`[B, sensor_dim]` samples. They read the compiled canonical ring at `time-delay`
without recording samples or running physics. `-1` selects compiled
interpolation; `0`, `1`, `2` select zero-order hold, linear or endpoint-clamped
cubic interpolation. With no ring, they return held controls or stored sensor
samples, respectively. A sensor read does not recompute current-state sensors.
Host times are scalar or `[B]` finite float32-representable numbers with a
retained low query word; device times are contiguous float32 MPS scalar or `[B]`.

`mj_initCtrlHistory(sim, actuator_id, times=None, values=None, env_ids=None)`
and `mj_initSensorHistory(sim, sensor_id, times=None, values=None, phase=0,
env_ids=None)` atomically initialize existing compiled rings. For `K` selected
worlds and `n` compiled samples, times are `[n]` or `[K,n]`, values are `[n,dim]`
or `[K,n,dim]`, and phase is scalar or `[K]`. Host arrays and contiguous float32
MPS tensors use owned canonical float32 storage. Inputs are copied, never
modified; nonfinite values, invalid IDs/selections, wrong shapes and unsorted
timestamps fail before changing state. `None` preserves **physical** timestamps
or samples; it does not reorder a rotated ring. Pinned MuJoCo likewise rejects
unsorted physical timestamps in this case. Control initialization retains the
ring's user word; sensor initialization writes phase. No-history initialization
is an error. A successful write invalidates prepared stages; reads do not.

Explicit API validation can synchronize at its input boundary. Reads interpolate
on Metal, and initialization copies device storage without invoking CPU physics.
Temporary allocation admission includes current owned backings and a conservative
named per-call workspace peak before device allocation. These backend signatures
and owned outputs differ from upstream pointer-returning APIs.

### Publish prepared sensor stages

Development `mj_sensorPos(sim, record=None, *, env_ids=None)`, `mj_sensorVel`
and `mj_sensorAcc` publish only the selected stage's sensor addresses and return
an owned float32 MPS `[B, nsensordata]` tensor. Other addresses, unselected worlds,
failed worlds and sleeping sensor samples retain their previous values. These
are batched backend counterparts, not upstream `MjData` signatures.

```python
from mujoco_metal import native_api as api

record = api.mj_forward(sim, skipsensor=True)["record"]
samples = api.mj_sensorAcc(sim, record, env_ids=[0])
```

POS requires a current POS record; VEL requires VEL; ACC requires the accepted
CONSTRAINT result, including solved forces and acceleration. POS also validates
an existing VEL bundle when it consumes that bundle's motion fields. The APIs
reject foreign/stale records, replaced or mutated inputs and invalid selections
before evaluation. Reset and checkpoint restoration invalidate records: prepare
a fresh prefix afterward. Validation still applies when sensors are disabled.

These calls do not redispatch forward physics, integrate, advance time or insert
history samples. Delayed/interval sensors read the existing canonical history.
Energy sensors retain pinned lazy computation semantics; standalone publication
does not perform the automatic energy finalization of a full forward call.
Registered device sensor adapters participate only in their declared stage, with
selected state changes and rollback. Arbitrary upstream host callbacks are not
converted into native device adapters.

Explicit publication preserves borrowed prepared buffers and previous diagnostic
views, admits its conservative transaction storage before allocation, and rolls
back real evaluation/publication/plugin failures. Its snapshot cost belongs to
this explicit API boundary, not the ordinary step loop. Input validation can
synchronize; numerical evaluation and history reads execute on Metal. Complete
sensor/extension/model composition and installed-wheel qualification remain open.

Development snapshots now include `sensor_diagnostics_version=1`, separate
`raw_sensordata` and `sensor_plugin_status`, in addition to stored samples and
history. Raw samples can differ from delayed/interpolated stored readings.
Restore validates complete payloads before extension callbacks, admits staging
and rollback storage, and publishes owned mutable diagnostic bindings. Legacy
snapshots initialize raw high samples from their saved stored samples and clear
adapter diagnostics; they never retain raw samples from a later trajectory.
An explicitly uninitialized raw buffer remains lazy on full restore; selected
restore clears only its selected rows and preserves the other worlds.

Cold reset, keyframe reset and full environment-row copying also cover raw
samples and adapter diagnostics. Restore failures after actual state writes or
diagnostic publication roll back physical state, storage identities, histories,
adapters and prepared caches. A valid old record remains valid after rollback;
an already stale record remains stale. These explicit lifecycle transactions
can serialize adapter state on the host, copy numerical storage on its owning
device and incur snapshot allocation cost. They do not run CPU physics or
belong in a per-step training loop. Broader lifecycle/extension combinations
remain under qualification.

Low-level contact sensor views require the canonical record layout exported by
`contact_precision.RECORD_WORDS`, with contiguous MPS arrays of the documented
shape and dtype. Invalid legacy record widths and payload shapes are rejected
before spatial scratch allocation or output writes. These trusted native views
are separate from the upstream host contact structure.

Registered USER/PLUGIN sensor adapters remain awake when their referenced body
sleeps, matching pinned MuJoCo's special sensor policy. Their declared stage,
selected-world and compiled adapter-history masks still apply. REAL and POSITIVE
cutoffs are applied after callback evaluation; axis/quaternion values are not
clipped. Upstream XML rejects a positive cutoff for those normalized datatypes;
the compiled-array runtime rule ignores it if that array is explicitly changed.
The device adapter history contract does not automatically reproduce arbitrary
upstream USER callback scheduling or convert host callback code.

Nonfinite adapter samples report per-world failure and retain the prior sample
and adapter state. Standalone publication rejects that world's complete stage
publication, including other channels, adapter state and energy changes; it
does not integrate or change the physical failure status. Ordinary stepping
retains complete failed-world raw/stored samples and adapter state, with an
admitted reusable raw rollback plane. Exceptions after actual sensor evaluation
also restore previously lazy or populated sample bindings.

Reset, keyframe reset and environment copying now enclose adapter and physical
commits in the admitted lifecycle transaction. A later state/diagnostic failure
rolls back the complete owned state and caches. Environment copies also carry
retained body pose words and current derived awake lists immediately. These
explicit API boundaries incur transaction snapshot cost and can serialize
adapter state on the host; they are separate from native numerical stepping.

Typed actuator callbacks validate both force and optional activation-derivative
rows before projection. Invalid payload rows return a failure status through
prepared ACT/ACC/constraint stages and ordinary/split stepping. Rejected callback
values do not enter the physics acceleration check or trigger physical reset;
failed worlds retain their prior state and adapter history. Finite forces that
produce genuinely excessive acceleration still follow the configured MuJoCo
warning/AUTORESET behavior. This is the explicit device extension contract,
not a claim about arbitrary C/Python plugin failure semantics. Callback
validation temporaries are included in conservative capacity admission.

### Component implicitfast midpoint and monolithic solver scaling

Eligible standalone free bodies use MuJoCo's midpoint position velocity after
either dense or component implicitfast velocity solves. Eligibility follows
current native island labels or the pinned structural masks when islands are
disabled, including packed Jacobian layouts. Constrained bodies retain ordinary
implicitfast advancement; fluid and inverse-discrete options disable the source
midpoint correction. Constants, outputs and reusable selection storage are
included in capacity admission before allocation.

Newton and CG use reciprocal island inertia for partitioned stopping tests.
With islands disabled they use `1 / (meaninertia * max(nv, 1))`, matching pinned
MuJoCo's monolithic solve. This changes neither the configured iteration limit
nor the requested physics acceptance bounds. Full solver/integrator/deformable
composition qualification remains open.

### Qualified state/model lifecycle boundary

Milestone 006 qualifies state and cache ownership for the admitted models and
profiles; it does not qualify every later actuator, collision, solver, flex or
sensor numerical composition. Model constants are shared by the simulation
batch. Per-environment mass utilities are host preparation tools and are not
live per-environment model randomization in `MetalSimulation`.

| Change | Validated route | Boundary |
|---|---|---|
| Body mass | `ModelLifecycle.recompute_body_masses` | Selected body IDs; then atomic shared-model rebuild |
| Diagonal inertia / inertial quaternion | `recompute_body_inertias` | Reject incompatible sparse inertia layouts |
| Body / geom / site reference pose | `update_reference_frames` | Refresh compiler flags/constants; world-body pose immutable |
| Friction / solref / solimp / margin / gap | `update_geom_contact` | Finite validated compiled contact parameters |
| Other immutable constants / geometry shape or type | Fresh compiled model + `apply_lifecycle`, when compatible | Rebuild device stages; reject incompatible structural/state dimensions atomically |
| Structural or state-dimension changes | New simulation | No implicit remapping of existing state |

Full simulation checkpoints retain physical state, held inputs, warning/reset
bookkeeping, residual words, warm starts, enabled energy, raw/stored sensor data,
history/delay, sleep and registered extension state. Selected restore, reset,
keyframe and whole-environment copy preserve other worlds and roll back complete
transactions on failure. A narrow `DeviceState` checkpoint remains distinct
from a full simulation checkpoint. See [qualification](QUALIFICATION.md) for
the targeted source, native and complete crane evidence.
