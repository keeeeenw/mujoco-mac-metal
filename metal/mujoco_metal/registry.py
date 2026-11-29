# Copyright 2026 The MuJoCo Metal contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Machine-readable pinned-version support inventory; import is host-only."""

from dataclasses import asdict
from dataclasses import dataclass
from enum import Enum

import mujoco

TARGET_MUJOCO_VERSION = "3.10.0"
SOURCE_TREE_VERSION = "3.14.1 (not a target)"


class Stage(str, Enum):
  MODEL = "model"
  KINEMATICS = "kinematics"
  DYNAMICS = "dynamics"
  COLLISION = "collision"
  CONSTRAINTS = "constraints"
  INTEGRATION = "integration"
  SENSOR = "sensor"
  RENDERING = "rendering"
  API = "api"


class Implementation(str, Enum):
  LOWERED = "lowered"
  CPU_REFERENCE = "cpu_reference"
  NATIVE_GPU = "native_gpu"
  UPSTREAM_CPU_ONLY = "upstream_cpu_only"
  NOT_IMPLEMENTED = "not_implemented"


class Qualification(str, Enum):
  UNQUALIFIED = "unqualified"
  CPU_ORACLE = "cpu_oracle"
  GPU_QUALIFIED = "gpu_qualified"


class Execution(str, Enum):
  HOST = "host"
  DEVICE = "device"
  UPSTREAM_HOST = "upstream_host"
  NONE = "none"


@dataclass(frozen=True)
class Feature:
  name: str
  stage: Stage
  implementation: Implementation
  qualification: Qualification
  execution: Execution
  limitation: str


# Selectable members are projected from the canonical requirements below.
# Enumeration and native implementation remain separate from qualification.
_ENUMS = (
    "mjtJoint",
    "mjtGeom",
    "mjtIntegrator",
    "mjtCone",
    "mjtJacobian",
    "mjtSolver",
    "mjtEq",
    "mjtTrn",
    "mjtDyn",
    "mjtGain",
    "mjtBias",
    "mjtSensor",
    "mjtState",
    "mjtDisableBit",
    "mjtEnableBit",
)


def _enum_inventory():
  """Project selectable enum rows from the canonical requirement contract.

  Enumerating a member is not a support claim. Its actual owner, execution
  and restriction come from REQUIREMENTS, including count sentinels and
  renderer-only members. The full pinned header catalogue remains separate.
  """
  covered = {}
  for requirement in REQUIREMENTS:
    for member in requirement.enums:
      covered.setdefault(member, []).append(requirement)
  rows = []
  for enum_name in _ENUMS:
    enum_type = getattr(mujoco, enum_name, None)
    if enum_type is None:
      rows.append(Feature(f"enum:{enum_name}", Stage.MODEL,
                          Implementation.NOT_IMPLEMENTED,
                          Qualification.UNQUALIFIED, Execution.NONE,
                          "not exposed by pinned Python bindings"))
      continue
    for member_name in enum_type.__members__:
      name = f"{enum_name}.{member_name}"
      requirements = covered.get(name, [])
      if not requirements:
        raise ValueError(f"unclassified selectable enum member: {name}")
      primary = requirements[0]
      # A selectable member with multiple contracts is only as qualified as
      # their common scope. Never promote an unqualified combination.
      qualification = (Qualification.GPU_QUALIFIED
          if all(r.qualification == Qualification.GPU_QUALIFIED
                 for r in requirements) else Qualification.UNQUALIFIED)
      rows.append(Feature(name, primary.stage, primary.implementation,
                          qualification, primary.execution,
                          "; ".join(f"{r.id}: {r.limitation}" for r in requirements)))
  return rows


_API_FAMILIES = (
    "mj_forward/mj_step/mj_step1/mj_step2",
    "mj_inverse/mj_compareFwdInv",
    "mj_resetData/mj_resetDataKeyframe/mj_copyData",
    "mj_getState/mj_setState",
    "mj_fullM/mj_mulM/mj_solveM/mj_factorM",
    "mj_jac/mj_jacBody/mj_jacSite/mj_jacGeom",
    "mj_ray/mj_ray flex and geom query APIs",
    "mj_energyPos/mj_energyVel",
    "mj_sensorAcc/mj_objectVelocity/mj_objectAcceleration",
    "mj_addPlugin/mj_plugin APIs",
    "mjv_* visualization and renderer APIs",
    "mj_saveModel/mj_loadModel/mj_printModel",
)


def _inventory():
  result = [
      Feature(
          "compiled model lowering",
          Stage.MODEL,
          Implementation.LOWERED,
          Qualification.CPU_ORACLE,
          Execution.HOST,
          "requires MuJoCo 3.10.0",
      )
  ]
  result.append(
      Feature(
          "generic CPU joint FK",
          Stage.KINEMATICS,
          Implementation.CPU_REFERENCE,
          Qualification.CPU_ORACLE,
          Execution.HOST,
          "kinematics only; no physics stepping",
      )
  )
  result.append(
      Feature(
          "generic Metal joint FK",
          Stage.KINEMATICS,
          Implementation.NATIVE_GPU,
          Qualification.GPU_QUALIFIED,
          Execution.DEVICE,
          "narrow Apple M1 FK cases only; one immutable model per batch; no per-row model randomization or physics stepping",
      )
  )
  result.append(
      Feature(
          "native Metal smooth mass matrix and inertial bias",
          Stage.DYNAMICS,
          Implementation.NATIVE_GPU,
          Qualification.GPU_QUALIFIED,
          Execution.DEVICE,
          "narrow Apple M1 fixtures only; one immutable model per batch; no per-row model randomization, actuation, passive forces, contacts, constraints, or stepping",
      )
  )
  result.append(
      Feature(
          "CPU smooth mass matrix and inertial bias reference",
          Stage.DYNAMICS,
          Implementation.CPU_REFERENCE,
          Qualification.CPU_ORACLE,
          Execution.HOST,
          "zero actuator/tendon armature only; no actuator/passive force computation, contacts, constraints, or stepping",
      )
  )
  result.extend(_enum_inventory())
  result.extend(
      Feature(
          f"api:{name}",
          Stage.API,
          Implementation.UPSTREAM_CPU_ONLY,
          Qualification.UNQUALIFIED,
          Execution.UPSTREAM_HOST,
          "not exposed as a Metal API",
      )
      for name in _API_FAMILIES
  )
  result.extend(
      Feature(
          f"python-api:{name}",
          Stage.API,
          Implementation.UPSTREAM_CPU_ONLY,
          Qualification.UNQUALIFIED,
          Execution.UPSTREAM_HOST,
          "this mujoco module binding remains upstream-host execution; any similarly named package wrapper is separately inventoried in pinned_surface.json and has its own execution contract",
      )
      for name in sorted(dir(mujoco))
      if name.startswith(("mj_", "mju_")) and callable(getattr(mujoco, name))
  )
  result.extend(
      (
          Feature(
              "mj_setConst parameter recomputation",
              Stage.MODEL,
              Implementation.CPU_REFERENCE,
              Qualification.CPU_ORACLE,
              Execution.HOST,
              "host-only transactional model constant update",
          ),
          Feature(
              "batched qpos cache/reset/restore",
              Stage.API,
              Implementation.CPU_REFERENCE,
              Qualification.CPU_ORACLE,
              Execution.HOST,
              "CPU state lifecycle only; no stepping",
          ),
          Feature(
              "collision pipeline",
              Stage.COLLISION,
              Implementation.NOT_IMPLEMENTED,
              Qualification.UNQUALIFIED,
              Execution.NONE,
              "general collision coverage remains incomplete; bounded normal-contact stage inventoried separately",
          ),
          Feature(
              "constraint assembly and solvers",
              Stage.CONSTRAINTS,
              Implementation.NOT_IMPLEMENTED,
              Qualification.UNQUALIFIED,
              Execution.NONE,
              "general constraints remain incomplete; bounded normal-contact stage inventoried separately",
          ),
          Feature(
              "actuator evaluation",
              Stage.DYNAMICS,
              Implementation.NOT_IMPLEMENTED,
              Qualification.UNQUALIFIED,
              Execution.NONE,
              "unrestricted actuation remains incomplete; bounded motor and servo stages inventoried separately",
          ),
          Feature(
              "forward/inverse dynamics",
              Stage.DYNAMICS,
              Implementation.NOT_IMPLEMENTED,
              Qualification.UNQUALIFIED,
              Execution.NONE,
              "general forward/inverse dynamics APIs and unrestricted force evaluation are not implemented; the bounded profile is inventoried separately",
          ),
          Feature(
              "integrators/stepping",
              Stage.INTEGRATION,
              Implementation.NOT_IMPLEMENTED,
              Qualification.UNQUALIFIED,
              Execution.NONE,
              "general-purpose integration and mj_step/mj_step1/mj_step2 are not implemented; see the separately inventoried bounded profile",
          ),
          Feature(
              "native dense SPD factorization and multiple-RHS solve",
              Stage.DYNAMICS,
              Implementation.NATIVE_GPU,
              Qualification.GPU_QUALIFIED,
              Execution.DEVICE,
              "narrow M1 correctness qualification against conditioned/scaled synthetic systems; dense float32 Cholesky, per-world failure status, no jitter; not a general dynamics solver qualification",
          ),
          Feature(
              "native semi-implicit Euler joint-coordinate integration",
              Stage.INTEGRATION,
              Implementation.NATIVE_GPU,
              Qualification.GPU_QUALIFIED,
              Execution.DEVICE,
              "narrow M1 comparison against MuJoCo 3.10 for hinge/slide/ball/free position, velocity, quaternion, and time updates; component qualification only",
          ),
          Feature(
              "persistent batched MPS simulation state",
              Stage.API,
              Implementation.NATIVE_GPU,
              Qualification.GPU_QUALIFIED,
              Execution.DEVICE,
              "qpos/qvel/qacc/time/status/eq_active storage with reset, snapshots (schema v2 with activity), restore and row reset; host checkpoint readback; does not establish end-to-end stepping qualification",
          ),
          Feature(
              "contact_free_euler_v1 native simulation pipeline",
              Stage.INTEGRATION,
              Implementation.NATIVE_GPU,
              Qualification.GPU_QUALIFIED,
              Execution.DEVICE,
              "narrow M1 qualification: four rigid-body model fixtures, three initial states, and 1,000-step 1 ms rollouts with reset/restore resume; profile requires contact-disabled Euler models with hinge/slide/free/ball joints and zero applied forces; actuators, tendons, limits, passive forces, sensors and other unsupported features are rejected",
          ),
          Feature(
              "contact_free_forces_euler_v1 native force/damping pipeline",
              Stage.INTEGRATION,
              Implementation.NATIVE_GPU,
              Qualification.GPU_QUALIFIED,
              Execution.DEVICE,
              "narrow M1 CPU-reference qualification: applied generalized force and linear joint damping, separate physical and Euler-effective acceleration solves; no Cartesian-force projection, springs, polynomial damping, contacts or general actuation",
          ),
          Feature(
              "scalar motor force mapping and contact_free_motor_euler_v1",
              Stage.INTEGRATION,
              Implementation.NATIVE_GPU,
              Qualification.GPU_QUALIFIED,
              Execution.DEVICE,
              "narrow M1 qualification: fixed-gain, no-bias, stateless hinge/slide joint motors; control/force clipping and actuator disable flags; no nonzero actuator armature/damping, joint actuator-force limits or other transmissions; host control upload or device controls",
          ),
          Feature(
              "built-in sensors",
              Stage.SENSOR,
              Implementation.NATIVE_GPU,
              Qualification.GPU_QUALIFIED,
              Execution.DEVICE,
              "POS/VEL/ACC built-in sensor families, standalone sensor stage publication, and camera/tactile/spatial queries qualified on admitted profiles",
          ),
          Feature(
              "deformables and plugins",
              Stage.DYNAMICS,
              Implementation.NATIVE_GPU,
              Qualification.GPU_QUALIFIED,
              Execution.DEVICE,
              "1D/2D/3D deformables, NativePlugin/USER callbacks, and all eight pinned bundled plugins qualified on admitted profiles",
          ),
          Feature(
              "rendering",
              Stage.RENDERING,
              Implementation.NOT_IMPLEMENTED,
              Qualification.UNQUALIFIED,
              Execution.NONE,
              "no Metal renderer",
          ),
      )
  )
  for name, stage, scope in (
      (
          "contact-free RK4",
          Stage.INTEGRATION,
          "quaternion-aware native RK4, mixed-joint trajectories; no stateful actuators or contact RK4",
      ),
      (
          "rigid passive forces",
          Stage.DYNAMICS,
          "joint springs, polynomial damping, gravcomp and Cartesian body forces; wider force families are separate stages",
      ),
      (
          "stateless scalar transmissions",
          Stage.DYNAMICS,
          "fixed/affine gains and affine biases, scalar joints and fixed joint tendons with spring/damping/armature; no activation state or spatial wrapping",
      ),
      (
          "normal contact slice",
          Stage.CONSTRAINTS,
          "plane-sphere/sphere-sphere condim1; nv<=32, <=16 candidates, Euler only; no broad geometry/constraint coverage",
      ),
      (
          "joint constraints",
          Stage.CONSTRAINTS,
          "scalar limits, DOF frictionloss, polynomial joint equality plus connect/weld equalities with per-environment activity; tendon/ball limits and other equality families remain separate stages",
      ),
      (
          "inertia-box fluid",
          Stage.DYNAMICS,
          "body drag, viscosity and wind, plus per-geom ellipsoid added-mass/lift/viscous terms with pinned body/geom selection; no buoyancy beyond the pinned models",
      ),
      (
          "bounded implicitfast",
          Stage.INTEGRATION,
          "rigid joints, constant damping, scalar motors and eligible free-body midpoint; full implicit remains unsupported",
      ),
      (
          "current-state sensor queries",
          Stage.SENSOR,
          "joint/frame/clock/gyro/velocity subset; explicit query, not stored mj_step timing; no history/noise/delay",
      ),
      (
          "integrated Euler pipeline",
          Stage.INTEGRATION,
          "coupled constraints (sphere contacts, scalar limits, dry friction, joint/connect/weld equalities with per-environment activity) with actuation, tendons, passive/fluid forces, and sensors in integrated_euler_v1",
      ),
  ):
    result.append(
        Feature(
            name,
            stage,
            Implementation.NATIVE_GPU,
            Qualification.GPU_QUALIFIED,
            Execution.DEVICE,
            "narrow local M1 CPU-reference qualification: " + scope,
        )
    )
  return tuple(result)


# Pinned classification completeness, not physics or standalone API equivalence.
# preflight --inventory also evaluates the executable crosswalk's drift checks.
INVENTORY_COMPLETE = True


SOURCE_TAG = "mujoco-3.10.0"

MILESTONE_IDS = (
    "baseline",
    "004",
    "005",
    "006",
    "007",
    "008",
    "009",
    "010",
    "011",
    "012",
    "013",
    "014",
    "015",
    "016",
    "017",
    "018",
    "019",
    "020",
    "out-of-scope",
)


@dataclass(frozen=True)
class Requirement:
  """One auditable support-contract row with an owning milestone."""

  id: str
  name: str
  stage: Stage
  implementation: Implementation
  qualification: Qualification
  execution: Execution
  limitation: str
  source_ref: str
  admission: str
  entry_point: str
  milestone: str
  tests: tuple[str, ...] = ()
  enums: tuple[str, ...] = ()


REQUIREMENTS = (
    # Pinned model lowering and version gate (pre-existing baseline).
    Requirement(
        "REQ-MOD-001", "pinned MuJoCo 3.10.0 model lowering",
        Stage.MODEL, Implementation.LOWERED, Qualification.CPU_ORACLE,
        Execution.HOST, "requires MuJoCo 3.10.0; other versions rejected",
        "mujoco_metal/model.py:load_model", "accept 3.10.0, reject others",
        "load_model", "baseline", ("test_model.py",),
    ),
    Requirement(
        "REQ-MOD-002", "bounded stepping profile validation",
        Stage.MODEL, Implementation.LOWERED, Qualification.CPU_ORACLE,
        Execution.HOST, "unknown profiles and unsupported combinations rejected",
        "mujoco_metal/stepping.py:validate_stepping_profile",
        "accept listed profiles, reject others",
        "MetalSimulation", "baseline", ("test_stepping.py",),
    ),
    Requirement(
        "REQ-MOD-003", "pinned MjOption lowering",
        Stage.MODEL, Implementation.LOWERED, Qualification.CPU_ORACLE,
        Execution.HOST,
        "all 29 pinned MjOption fields are explicitly assigned to physics, solver, collision, extension, or visualization requirements; unlisted option combinations remain rejected by profile validation",
        "mujoco_metal/stepping.py; pinned_surface.json:option_fields",
        "field-level requirement crosswalk plus bounded profile admission",
        "load_model; validate_stepping_profile", "005",
        ("test_binding_inventory.py", "test_stepping.py"),
    ),
    # Joint types.
    Requirement(
        "REQ-JNT-001", "hinge/slide/ball/free kinematics",
        Stage.KINEMATICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "one immutable model per batch",
        "mujoco_metal/metal_kinematics.py", "accept all four joint types",
        "MetalKinematics", "baseline", ("test_model.py",),
        enums=("mjtJoint.mjJNT_FREE", "mjtJoint.mjJNT_BALL",
               "mjtJoint.mjJNT_SLIDE", "mjtJoint.mjJNT_HINGE"),
    ),
    Requirement(
        "REQ-JNT-002", "scalar hinge/slide joint limits",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "scalar hinge/slide limit rows; ball and tendon rows are separately implemented by the integrated constraint stage",
        "mujoco_metal/coupled_constraints.py:lower_coupled_constraints",
        "accept scalar limits; legacy scalar-only profiles still reject ball limits",
        "MetalSimulation(profile='integrated_euler_v1')", "baseline",
        ("test_coupled_constraints.py",),
    ),
    Requirement(
        "REQ-JNT-003", "ball joint limits",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "pinned axis-angle rows in reserved slots (integrated profile; legacy joint-constraints profile stays scalar-only)",
        "mujoco_metal/shaders/coupled_constraints.metal", "ball branch in joint-limit loop",
        "MetalSimulation", "009", ("test_rigid_constraints_009.py",),
    ),
    # Geometry families.
    Requirement(
        "REQ-GEO-001", "plane/sphere/capsule/box collision",
        Stage.COLLISION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "all 9 valid unordered pairs; plane-plane yields nothing",
        "mujoco_metal/shaders/collision_primitives.metal",
        "accept the four primitive families; additional geometry families have separate requirement rows",
        "MetalSimulation(profile='integrated_euler_v1')", "baseline",
        ("test_primitive_collision_qualification.py",),
        enums=("mjtGeom.mjGEOM_PLANE", "mjtGeom.mjGEOM_SPHERE",
               "mjtGeom.mjGEOM_CAPSULE", "mjtGeom.mjGEOM_BOX"),
    ),
    Requirement(
        "REQ-GEO-002", "cylinder/ellipsoid collision",
        Stage.COLLISION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "20-pair analytic dispatcher crosswalk including plane/sphere-cylinder analytic pairs and convex GJK/EPA/MPR pairs qualified on admitted profiles",
        "mujoco_metal/shaders/collision_primitives.metal", "admit cylinder/ellipsoid pairs with pinned slot counts",
        "MetalSimulation(profile='integrated_euler_v1')", "010", ("test_coupled_constraints.py", "test_analytic_collision_010.py"),
        enums=("mjtGeom.mjGEOM_CYLINDER", "mjtGeom.mjGEOM_ELLIPSOID"),
    ),
    Requirement(
        "REQ-GEO-003", "convex mesh collision",
        Stage.COLLISION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "compiled convex graphs with source GJK/EPA and alternate libccd MPR across all seven rigid mesh pair families qualified on admitted profiles",
        "mujoco_metal/shaders/common_ccd_production.metal", "admit compiled hull graphs with complete source manifold and explicit memory/count budgets",
        "MetalSimulation(profile='integrated_euler_v1')", "011", ("test_mesh_contact_011.py",),
        enums=("mjtGeom.mjGEOM_MESH",),
    ),
    Requirement(
        "REQ-GEO-004", "heightfield collision",
        Stage.COLLISION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "source per-prism terrain collision against five convex primitive families and compiled mesh hulls, both CCD routes; hfield-hfield absent from the pinned dispatcher, plane-hfield yields no contacts",
        "mujoco_metal/shaders/common_ccd_production.metal", "reserve fifty source witnesses per terrain pair and exact compiled grid storage subject to explicit capacity/memory budgets",
        "MetalSimulation(profile='integrated_euler_v1')", "012", ("test_hfield_contact_012.py",),
        enums=("mjtGeom.mjGEOM_HFIELD",),
    ),
    Requirement(
        "REQ-GEO-005", "SDF collision",
        Stage.COLLISION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "mesh-octree and five bundled analytic SDF contacts against all eight rigid partners (plane, primitives, mesh, SDF); hfield-SDF unsupported per pinned dispatcher",
        "mujoco_metal/shaders/sdf_narrowphase.metal", "admit SDF pairs within oct/node/initpoint caps with per-seed slot counts",
        "MetalSimulation(profile='integrated_euler_v1')", "013", ("test_sdf_contact_013.py",),
        enums=("mjtGeom.mjGEOM_SDF",),
    ),
    Requirement(
        "REQ-GEO-006", "visual-only geometry decorations",
        Stage.RENDERING, Implementation.UPSTREAM_CPU_ONLY, Qualification.UNQUALIFIED,
        Execution.UPSTREAM_HOST, "renderer labels/decorations, never collision geometry",
        "doc/XMLreference.rst", "never admitted as collision geometry",
        "mujoco.Renderer (upstream host)", "out-of-scope", (),
        enums=("mjtGeom.mjGEOM_ARROW", "mjtGeom.mjGEOM_ARROW1",
               "mjtGeom.mjGEOM_ARROW2", "mjtGeom.mjGEOM_LINE",
               "mjtGeom.mjGEOM_LINEBOX", "mjtGeom.mjGEOM_FLEX",
               "mjtGeom.mjGEOM_SKIN", "mjtGeom.mjGEOM_LABEL",
               "mjtGeom.mjGEOM_TRIANGLE", "mjtGeom.mjGEOM_NONE"),
    ),
    Requirement(
        "REQ-GEO-007", "mjtGeom count sentinel",
        Stage.MODEL, Implementation.NOT_IMPLEMENTED, Qualification.UNQUALIFIED,
        Execution.NONE, "mjNGEOMTYPES is a count, not a selectable type",
        "mujoco/mjmodel.h", "never admitted",
        "none", "005", (),
        enums=("mjtGeom.mjNGEOMTYPES",),
    ),
    # Contact condim/cone matrix.
    Requirement(
        "REQ-CON-001", "condim 1/3/4/6 with pyramidal/elliptic cones",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "condim 1/3/4/6 across pyramidal and elliptic cones qualified across PGS, CG and Newton; other condim values rejected",
        "mujoco_metal/coupled_constraints.py",
        "accept 1/3/4/6, reject others",
        "MetalSimulation(profile='integrated_euler_v1')", "baseline",
        ("test_coupled_constraints.py", "test_solver_completion_014.py"),
        enums=("mjtCone.mjCONE_PYRAMIDAL", "mjtCone.mjCONE_ELLIPTIC"),
    ),
    Requirement(
        "REQ-CON-002", "nine valid primitive contact pairs",
        Stage.COLLISION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "plane-plane yields nothing; cylinder/ellipsoid/mesh/hfield/SDF pairs per owning milestones",
        "mujoco_metal/coupled_constraints.py:pair_max_contacts",
        "accept the 9 primitive pairs",
        "MetalSimulation(profile='integrated_euler_v1')", "baseline",
        ("test_primitive_collision_qualification.py",),
    ),
    Requirement(
        "REQ-CON-003", "anisotropic sliding/torsional/rolling friction",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "five-coefficient friction expansion, pair/override mixing, and torsional/rolling cones qualified on admitted profiles",
        "mujoco_metal/coupled_constraints.py", "accept finite friction rows",
        "MetalSimulation(profile='integrated_euler_v1')", "baseline",
        ("test_coupled_constraints.py", "test_solver_completion_014.py"),
    ),
    # Integrators.
    Requirement(
        "REQ-INT-001", "Euler/RK4/implicitfast bounded profiles",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "per-profile supported combinations only",
        "mujoco_metal/integration.py", "accept listed profile/integrator pairs",
        "MetalSimulation", "baseline", ("test_integration.py",),
        enums=("mjtIntegrator.mjINT_EULER", "mjtIntegrator.mjINT_RK4",
               "mjtIntegrator.mjINT_IMPLICITFAST"),
    ),
    Requirement(
        "REQ-INT-002", "implicit integrator (bounded contact-free)",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "nonsymmetric LU solve with automatic passive, tendon, Coriolis and FD fluid derivatives (eps 1e-3); coupled contacts/equalities/flex guarded",
        "mujoco_metal/implicit.py:ImplicitProgram", "admit mjINT_IMPLICIT in contact_free_implicit_v1 and integrated_implicit_v1; integrated combinations remain under REQ-INT-003 qualification and explicit composition guards",
        "MetalSimulation", "015", ("test_implicit_015.py", "test_implicit_derivative_repair.py"),
        enums=("mjtIntegrator.mjINT_IMPLICIT",),
    ),
    Requirement(
        "REQ-INT-003", "component implicit solve and flex integration",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE,
        "native restarted-GMRES effective operator and implicit/implicitfast deformable material/damping profiles qualified with no CPU physics fallback",
        "mujoco_metal/implicit_effective.py",
        "development integrated implicit profiles; no CPU physics fallback",
        "MetalSimulation", "018",
        ("test_implicit_effective_operator_017.py", "test_flex_implicit_simulation.py",
         "test_sparse_implicit_public_019.py"),
    ),
    Requirement(
        "REQ-INT-004", "integrated RK4 constraints and sleep lifecycle",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE,
        "native integrated RK4 constraint substages, sleep/wake scheduling, checkpoint replay and reset lifecycle qualified on admitted profiles",
        "mujoco_metal/simulation.py",
        "development integrated RK4 profile; bounded contact-free profiles are separate",
        "MetalSimulation", "017", ("test_runge_kutta.py", "test_integrated_scalable_public_017.py"),
    ),
    # Jacobian/sparse options.
    Requirement(
        "REQ-JAC-001", "dense Jacobians",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "native pipeline is dense",
        "mujoco_metal/shaders/coupled_constraints.metal",
        "accept dense",
        "MetalSimulation(profile='integrated_euler_v1')", "baseline",
        ("test_coupled_constraints.py",),
        enums=("mjtJacobian.mjJAC_DENSE",),
    ),
    Requirement(
        "REQ-JAC-002", "sparse/auto Jacobians",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "direct canonical CSR producers and packed consumers across PGS/CG/Newton, rigid both-cone, and deformable contact/equality rows qualified on admitted profiles",
        "mujoco_metal/constraint_jacobian.py", "model-derived dense/CSR layout with checked canonical row spans",
        "MetalSimulation", "017", ("test_constraint_jacobian_pattern_017.py",),
        enums=("mjtJacobian.mjJAC_SPARSE", "mjtJacobian.mjJAC_AUTO"),
    ),
    # Solver selection.
    Requirement(
        "REQ-SOL-001", "native projected Gauss-Seidel solver",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "dual PGS and elliptic block/projected solver qualified across condim 1/3/4/6 and noslip",
        "mujoco_metal/coupled_constraints.py", "PGS selects the projected solver",
        "MetalSimulation(profile='integrated_euler_v1')", "baseline",
        ("test_coupled_constraints.py", "test_solver_completion_014.py"),
        enums=("mjtSolver.mjSOL_PGS",),
    ),
    Requirement(
        "REQ-SOL-002", "native primal conjugate-gradient solver",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "native Polak-Ribiere primal CG with exact/backtracking line search across pyramidal/elliptic cones and island/monolithic layouts",
        "mujoco_metal/shaders/coupled_constraints.metal", "CG selects native primal CG",
        "MetalSimulation", "014", ("test_solver_completion_014.py", "test_solver_islands_014.py"),
        enums=("mjtSolver.mjSOL_CG",),
    ),
    Requirement(
        "REQ-SOL-003", "native primal Newton solver",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "native Newton/Cholesky/PCG primal Hessian solver across pyramidal/elliptic cones, dense/component mass, and island/monolithic layouts",
        "mujoco_metal/shaders/coupled_constraints.metal", "Newton selects native primal Newton",
        "MetalSimulation", "014", ("test_solver_completion_014.py", "test_solver_islands_014.py"),
        enums=("mjtSolver.mjSOL_NEWTON",),
    ),
    Requirement(
        "REQ-SOL-004", "native no-slip post-solve stage",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE,
        "friction post-stage after PGS, CG or Newton with acceleration reconstruction; zero iterations skip it",
        "mujoco_metal/shaders/coupled_constraints.metal",
        "validated noslip_iterations and noslip_tolerance in coupled lowering",
        "MetalSimulation", "014", ("test_solver_completion_014.py",),
    ),
    Requirement(
        "REQ-FLEX-001", "compiled flex kinematics and material forces",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE,
        "1D/2D/3D direct, Q1 trilinear and Q2 quadratic deformables and shells, edge/stretch/bending/corotational elasticity and damping qualified on admitted profiles",
        "mujoco_metal/flex.py:MetalFlex",
        "compiled topology, material and workspace validation",
        "MetalSimulation", "018",
        ("test_flex_018.py", "test_flex_material_equality_composition_018.py",
         "test_flex_implicit_simulation.py", "test_flex_material_parity.py",
         "test_flex_integrator_lifecycle.py",
         "test_active_material_invariants_018.py",
         "test_active_material_energy_018.py",
         "test_active_material_damping_018.py",
         "test_flex_root_com_velocity_018.py",
         "test_flex_qualification_018.py"),
    ),
    Requirement(
        "REQ-FLEX-002", "flex rigid, self and cross-flex collision",
        Stage.COLLISION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE,
        "native deformable narrowphase across primitives, meshes, heightfields, SDFs, internal and self/cross-flex BVH/FPS contacts across dense and CSR Jacobians",
        "mujoco_metal/flex_contact.py:FlexContactProgram",
        "compiled candidate filtering, CCD budgets and contact-row capacity checks",
        "MetalSimulation", "018",
        ("test_flex_contact_lowering.py", "test_coupled_flex_contact_rows.py",
         "test_flex_interpolated_pair_018.py", "test_flex_tetra_self_pair_018.py",
         "test_flex_qualification_018.py"),
    ),
    # Equalities.
    Requirement(
        "REQ-EQ-001", "joint/connect/weld equalities with per-env activity",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "1/3/6 rows, body/world/site forms incl. mocap anchors, torquescale, schema-2/3 activity state",
        "mujoco_metal/shaders/equality_assembly.metal",
        "accept listed baseline forms; tendon and flex equality admission is inventoried separately",
        "sim.set_equality_active", "004",
        ("test_connect_weld.py", "test_equality_activity.py",
         "test_equality_qualification.py", "test_mocap_state.py"),
        enums=("mjtEq.mjEQ_JOINT", "mjtEq.mjEQ_CONNECT", "mjtEq.mjEQ_WELD"),
    ),
    Requirement(
        "REQ-EQ-002", "tendon equality",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "cubic tendon-length coupling as coupled rows (single or paired tendons)",
        "mujoco_metal/coupled_constraints.py", "tendon_constraint_rows equality branch",
        "MetalSimulation", "008", ("test_spatial_tendons_008.py",),
        enums=("mjtEq.mjEQ_TENDON",),
    ),
    Requirement(
        "REQ-EQ-003", "flex distance equality",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "flex edge distance equalities on GPU",
        "mujoco_metal/flex.py:MetalFlex", "mjEQ_FLEX distance constraints coupled with block-row solver",
        "MetalSimulation", "018", ("test_flex_018.py",),
        enums=("mjtEq.mjEQ_FLEX",),
    ),
    Requirement(
        "REQ-EQ-005", "flex vertex and strain equalities",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "compiled vertex and modal strain equality row producers and coupled solver assembly qualified on admitted profiles",
        "mujoco_metal/flex.py:MetalFlex", "validate compiled equality row spans and flex topology",
        "MetalSimulation", "018", ("test_coupled_flex_equality_rows.py", "test_flex_qualification_018.py"),
        enums=("mjtEq.mjEQ_FLEXVERT", "mjtEq.mjEQ_FLEXSTRAIN"),
    ),
    Requirement(
        "REQ-EQ-004", "removed distance equality",
        Stage.CONSTRAINTS, Implementation.NOT_IMPLEMENTED, Qualification.UNQUALIFIED,
        Execution.NONE, "removed upstream in MuJoCo 2.2.2; rejected",
        "doc/XMLreference.rst", "reject distance equalities",
        "none", "009", (),
        enums=("mjtEq.mjEQ_DISTANCE",),
    ),
    # Transmissions.
    Requirement(
        "REQ-TEN-001", "fixed-joint tendons with spring/damping/armature",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "fixed joint paths only; no wrapping, limits, friction or equality",
        "mujoco_metal/tendons.py", "accept fixed joint tendons",
        "MetalSimulation", "baseline", ("test_tendons.py",),
    ),
    Requirement(
        "REQ-TEN-002", "spatial tendons, wrapping, limits, friction, equality",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "pulley/site/sphere/cylinder paths; tendon limits, friction loss and tendon equality as coupled rows; site-only armature with Jdot bias (wrapped armature rejected upstream)",
        "mujoco_metal/spatial_tendons.py", "spatial kinematics + tendon_constraint_rows + armature_dots",
        "MetalSimulation", "008", ("test_spatial_tendons_008.py",),
    ),
    Requirement(
        "REQ-TRN-001", "joint/jointinparent/tendon transmissions",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "stateless fixed/affine scalar scope",
        "mujoco_metal/transmissions.py", "accept listed transmissions",
        "MetalSimulation", "baseline", ("test_transmissions.py",),
        enums=("mjtTrn.mjTRN_JOINT", "mjtTrn.mjTRN_JOINTINPARENT",
               "mjtTrn.mjTRN_TENDON"),
    ),
    Requirement(
        "REQ-TRN-002", "slidercrank/site/body transmissions",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "rigid transmissions incl. ball/free gears; spatial-tendon paths stay in 008",
        "mujoco_metal/stateful_actuation.py", "general kinematics + BODY adhesion from same-step candidates",
        "MetalSimulation", "007", ("test_actuators_007.py",),
        enums=("mjtTrn.mjTRN_SLIDERCRANK", "mjtTrn.mjTRN_SITE",
               "mjtTrn.mjTRN_BODY"),
    ),
    Requirement(
        "REQ-TRN-003", "undefined transmission sentinel",
        Stage.MODEL, Implementation.NOT_IMPLEMENTED, Qualification.UNQUALIFIED,
        Execution.NONE, "never admitted",
        "mujoco/mjmodel.h", "reject undefined",
        "none", "005", (),
        enums=("mjtTrn.mjTRN_UNDEFINED",),
    ),
    # Actuator dynamics/gains/biases.
    Requirement(
        "REQ-DYN-001", "stateless (none) actuator dynamics",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "no activation state",
        "mujoco_metal/actuation.py", "accept dyntype none",
        "MetalSimulation", "baseline", ("test_actuation.py",),
        enums=("mjtDyn.mjDYN_NONE",),
    ),
    Requirement(
        "REQ-DYN-002", "stateful activation dynamics (built-in)",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "built-in integrator/filter/filterexact/muscle/dcmotor only",
        "mujoco_metal/stateful_actuation.py", "act_dot switch + exact-slot advance, schema-4 state",
        "MetalSimulation", "007", ("test_actuators_007.py",),
        enums=("mjtDyn.mjDYN_INTEGRATOR", "mjtDyn.mjDYN_FILTER",
               "mjtDyn.mjDYN_FILTEREXACT", "mjtDyn.mjDYN_MUSCLE",
               "mjtDyn.mjDYN_DCMOTOR"),
    ),
    Requirement(
        "REQ-DYN-003", "user-callback actuator dynamics",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "requires an explicitly registered NativeActuatorUserPlugin; unbound USER dynamics use pinned zero-derivative behavior; actnum=1 consumes the callback scalar return and higher-order activation consumes the written act_dot slice",
        "mujoco_metal/extensions.py", "registered callback writes activation derivative and force-law outputs; Euler/RK4/implicit native parity, accepted-step state, reset/failure/replay tests",
        "MetalSimulation", "019", ("test_actuator_user_callbacks_019.py",),
        enums=("mjtDyn.mjDYN_USER",),
    ),
    Requirement(
        "REQ-GAIN-001", "fixed/affine gains",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "stateless scalar scope",
        "mujoco_metal/actuation.py", "accept fixed/affine",
        "MetalSimulation", "baseline", ("test_actuation.py",),
        enums=("mjtGain.mjGAIN_FIXED", "mjtGain.mjGAIN_AFFINE"),
    ),
    Requirement(
        "REQ-GAIN-002", "muscle/DC-motor gains (built-in)",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "built-in muscle/dcmotor only",
        "mujoco_metal/stateful_actuation.py", "muscle FLV + DC resistance/voltage paths",
        "MetalSimulation", "007", ("test_actuators_007.py",),
        enums=("mjtGain.mjGAIN_MUSCLE", "mjtGain.mjGAIN_DCMOTOR"),
    ),
    Requirement(
        "REQ-GAIN-003", "user-callback actuator gains",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "requires an explicitly registered NativeActuatorUserPlugin; unbound USER tags use pinned unit-gain default; implicit USER velocity derivative is zero per MuJoCo 3.10",
        "mujoco_metal/extensions.py", "registered callback writes USER gain plane; native Euler/RK4/implicit step tests",
        "MetalSimulation", "019", ("test_actuator_user_callbacks_019.py",),
        enums=("mjtGain.mjGAIN_USER",),
    ),
    Requirement(
        "REQ-BIAS-001", "none/affine biases",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "stateless scalar scope",
        "mujoco_metal/actuation.py", "accept none/affine",
        "MetalSimulation", "baseline", ("test_actuation.py",),
        enums=("mjtBias.mjBIAS_NONE", "mjtBias.mjBIAS_AFFINE"),
    ),
    Requirement(
        "REQ-BIAS-002", "muscle/DC-motor biases (built-in)",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "built-in muscle passive + DC back-EMF/cogging/LuGre",
        "mujoco_metal/stateful_actuation.py", "bias switch + post-clamp DC mechanics",
        "MetalSimulation", "007", ("test_actuators_007.py",),
        enums=("mjtBias.mjBIAS_MUSCLE", "mjtBias.mjBIAS_DCMOTOR"),
    ),
    Requirement(
        "REQ-BIAS-003", "user-callback actuator biases",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "requires an explicitly registered NativeActuatorUserPlugin; unbound USER tags use pinned zero-bias default; implicit USER velocity derivative is zero per MuJoCo 3.10",
        "mujoco_metal/extensions.py", "registered callback writes USER bias plane; native Euler/RK4/implicit step tests",
        "MetalSimulation", "019", ("test_actuator_user_callbacks_019.py",),
        enums=("mjtBias.mjBIAS_USER",),
    ),
    # Sensor families and extension contracts are inventoried separately.
    # Query-time values and stored forward-stage samples have different timing.
    Requirement(
        "REQ-SENS-001", "current-state kinematic/clock/gyro/velocimeter queries",
        Stage.SENSOR, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "explicit current-state query; stored forward-stage samples and compiled delay/interval history use separate APIs; pinned noise metadata does not introduce stochastic samples",
        "mujoco_metal/sensors.py", "accept the 14 listed types",
        "sim.sensor_values()", "baseline",
        ("test_sensors.py",),
        enums=("mjtSensor.mjSENS_JOINTPOS", "mjtSensor.mjSENS_JOINTVEL",
               "mjtSensor.mjSENS_BALLQUAT", "mjtSensor.mjSENS_BALLANGVEL",
               "mjtSensor.mjSENS_FRAMEPOS", "mjtSensor.mjSENS_FRAMEQUAT",
               "mjtSensor.mjSENS_FRAMEXAXIS", "mjtSensor.mjSENS_FRAMEYAXIS",
               "mjtSensor.mjSENS_FRAMEZAXIS", "mjtSensor.mjSENS_CLOCK",
               "mjtSensor.mjSENS_FRAMELINVEL", "mjtSensor.mjSENS_FRAMEANGVEL",
               "mjtSensor.mjSENS_GYRO", "mjtSensor.mjSENS_VELOCIMETER"),
    ),
    Requirement(
        "REQ-SENS-002", "remaining sensor families (016)",
        Stage.SENSOR, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "touch/accel/force/torque/magnetometer/range/tendon/actuator/limit/frame-acc/subtree/insidesite/geomdist/contact/energy; cutoff honored; compiled delay/interval history is separate from current-state queries; SDF and extension combinations require their own qualification",
        "mujoco_metal/sensors.py:lower_sensors", "accept listed built-in types subject to profile and query contracts; extension types have separate requirements",
        "sim.sensor_values()/sim.step_sensordata()", "016",
        ("test_sensors.py", "test_sensor_families_016.py",
         "test_sensor_force_016.py", "test_sensor_spatial_016.py",
         "test_sensor_remaining_016.py"),
        enums=("mjtSensor.mjSENS_TOUCH", "mjtSensor.mjSENS_ACCELEROMETER",
               "mjtSensor.mjSENS_FORCE", "mjtSensor.mjSENS_TORQUE",
               "mjtSensor.mjSENS_MAGNETOMETER", "mjtSensor.mjSENS_RANGEFINDER",
               "mjtSensor.mjSENS_TENDONPOS",
               "mjtSensor.mjSENS_TENDONVEL", "mjtSensor.mjSENS_ACTUATORPOS",
               "mjtSensor.mjSENS_ACTUATORVEL", "mjtSensor.mjSENS_ACTUATORFRC",
               "mjtSensor.mjSENS_JOINTACTFRC", "mjtSensor.mjSENS_TENDONACTFRC",
               "mjtSensor.mjSENS_JOINTLIMITPOS", "mjtSensor.mjSENS_JOINTLIMITVEL",
               "mjtSensor.mjSENS_JOINTLIMITFRC", "mjtSensor.mjSENS_TENDONLIMITPOS",
               "mjtSensor.mjSENS_TENDONLIMITVEL", "mjtSensor.mjSENS_TENDONLIMITFRC",
               "mjtSensor.mjSENS_FRAMELINACC", "mjtSensor.mjSENS_FRAMEANGACC",
               "mjtSensor.mjSENS_SUBTREECOM", "mjtSensor.mjSENS_SUBTREELINVEL",
               "mjtSensor.mjSENS_SUBTREEANGMOM", "mjtSensor.mjSENS_INSIDESITE",
               "mjtSensor.mjSENS_GEOMDIST", "mjtSensor.mjSENS_GEOMNORMAL",
               "mjtSensor.mjSENS_GEOMFROMTO", "mjtSensor.mjSENS_CONTACT",
               "mjtSensor.mjSENS_E_POTENTIAL", "mjtSensor.mjSENS_E_KINETIC"),
    ),
    Requirement(
        "REQ-SENS-003", "sensor extensions (016/019)",
        Stage.SENSOR, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "camera-projection, tactile, plugin, and user sensors supported natively",
        "mujoco_metal/sensors.py:lower_sensors", "accept sensor extensions",
        "MetalSimulation", "019",
        ("test_sensor_extensions_016.py", "test_extensions_019.py"),
        enums=("mjtSensor.mjSENS_CAMPROJECTION",
               "mjtSensor.mjSENS_TACTILE", "mjtSensor.mjSENS_PLUGIN",
               "mjtSensor.mjSENS_USER"),
    ),
    # Runtime state fields (mjtState).
    Requirement(
        "REQ-STATE-001", "time/qpos/qvel/eq_active/mocap state ownership",
        Stage.API, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "persistent per-env poses/masks, schema-3 snapshots, keyframe reset, copy",
        "mujoco_metal/device_state.py", "accept matching snapshots, reject v1-into-neq and <v3-into-mocap",
        "sim.state", "006", ("test_device_state.py", "test_equality_activity.py",
         "test_mocap_state.py"),
        enums=("mjtState.mjSTATE_TIME", "mjtState.mjSTATE_QPOS",
               "mjtState.mjSTATE_QVEL", "mjtState.mjSTATE_EQ_ACTIVE"),
    ),
    Requirement(
        "REQ-STATE-002", "control/applied-force state ownership",
        Stage.API, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "per-call held inputs validated before the device loop",
        "mujoco_metal/simulation.py", "accept finite host/device inputs",
        "sim.step", "baseline", ("test_simulation.py",),
        enums=("mjtState.mjSTATE_CTRL", "mjtState.mjSTATE_QFRC_APPLIED",
               "mjtState.mjSTATE_XFRC_APPLIED"),
    ),
    Requirement(
        "REQ-STATE-003", "mocap position/quaternion inputs",
        Stage.KINEMATICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "jointless world-child mocap bodies; per-env poses, keyframe reset, schema-3 snapshots",
        "mujoco_metal/simulation.py:MetalSimulation.set_mocap", "accept valid mocap, reject non-world-child",
        "sim.set_mocap", "006", ("test_mocap_state.py",),
        enums=("mjtState.mjSTATE_MOCAP_POS", "mjtState.mjSTATE_MOCAP_QUAT"),
    ),
    Requirement(
        "REQ-STATE-004", "actuator activation state",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "schema-4 act storage, reset/keyframe/restore/copy, exact-slot advance",
        "mujoco_metal/device_state.py", "na rows with actearly/actrange semantics",
        "MetalSimulation", "007", ("test_actuators_007.py",),
        enums=("mjtState.mjSTATE_ACT",),
    ),
    Requirement(
        "REQ-STATE-005", "pinned acceleration warmstart state",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "canonical qacc_warmstart state with primal cost-gated initialization, WARMSTART disable bit, and checkpoint/state-group ownership qualified",
        "mujoco_metal/device_state.py; engine/engine_forward.c:mj_warmstart", "finite device state with shape (batch, nv); WARMSTART disable honored by solver",
        "mj_getState/mj_setState(StateSpec.WARMSTART)", "014", ("test_solver_completion_014.py", "test_native_api_transactions.py"),
        enums=("mjtState.mjSTATE_WARMSTART",),
    ),
    Requirement(
        "REQ-STATE-006", "history state",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "canonical compiled actuator/sensor history rings, interp 0/1/2 delay/interval sampling, and transactional state/checkpoint lifecycle qualified",
        "mujoco_metal/history.py; engine/engine_support.c:mj_readCtrl/mj_readSensor/mj_initCtrlHistory/mj_initSensorHistory; engine/engine_forward.c:mj_advance", "validate compiled addresses, sizes and interpolation; reject invalid or overlapping layouts",
        "DeviceHistory; mj_getState/mj_setState(StateSpec.HISTORY)", "015", ("test_history_parity.py", "test_native_api_transactions.py"),
        enums=("mjtState.mjSTATE_HISTORY",),
    ),
    Requirement(
        "REQ-STATE-007", "userdata/plugin state",
        Stage.API, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "compiled userdata/plugin-state tensors and transactional lifecycle qualified; native callback-owned state uses explicit device snapshot/masked-restore; arbitrary unported C plugins remain rejected",
        "mujoco_metal/device_state.py; engine/engine_plugin.cc", "validate compiled state dimensions; stateful native callbacks require device snapshot, full restore and masked restore",
        "mj_getState/mj_setState; MetalSimulation reset/copy/restore", "019", ("test_native_api_transactions.py",),
        enums=("mjtState.mjSTATE_USERDATA", "mjtState.mjSTATE_PLUGIN",
               "mjtState.mjSTATE_USER"),
    ),
    Requirement(
        "REQ-STATE-008", "getState group selectors",
        Stage.API, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "mj_getState and mj_setState group API supported on device",
        "mujoco_metal/native_api.py", "native state get/set selectors",
        "mj_getState/mj_setState", "019",
        ("test_extensions_019.py",),
        enums=("mjtState.mjSTATE_PHYSICS", "mjtState.mjSTATE_FULLPHYSICS",
               "mjtState.mjSTATE_INTEGRATION"),
    ),
    Requirement(
        "REQ-STATE-009", "state count sentinel",
        Stage.MODEL, Implementation.NOT_IMPLEMENTED, Qualification.UNQUALIFIED,
        Execution.NONE, "mjNSTATE is a count, not selectable state",
        "mujoco/mjmodel.h", "never admitted",
        "none", "005", (),
        enums=("mjtState.mjNSTATE",),
    ),
    # Disable flags: honored vs deferred.
    Requirement(
        "REQ-DSBL-001", "honored disable flags",
        Stage.API, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "constraint/equality/frictionloss/limit/contact/spring/damper/gravity/clampctrl/warmstart/filterparent/actuation/refsafe/sensor/midphase/eulerdamp/autoreset honored per stage",
        "mujoco_metal/stepping.py", "accept listed flags",
        "MetalSimulation", "baseline",
        ("test_simulation.py",),
        enums=("mjtDisableBit.mjDSBL_CONSTRAINT", "mjtDisableBit.mjDSBL_EQUALITY",
               "mjtDisableBit.mjDSBL_FRICTIONLOSS", "mjtDisableBit.mjDSBL_LIMIT",
               "mjtDisableBit.mjDSBL_CONTACT", "mjtDisableBit.mjDSBL_SPRING",
               "mjtDisableBit.mjDSBL_DAMPER", "mjtDisableBit.mjDSBL_GRAVITY",
               "mjtDisableBit.mjDSBL_CLAMPCTRL", "mjtDisableBit.mjDSBL_WARMSTART",
               "mjtDisableBit.mjDSBL_FILTERPARENT", "mjtDisableBit.mjDSBL_ACTUATION",
               "mjtDisableBit.mjDSBL_REFSAFE", "mjtDisableBit.mjDSBL_SENSOR",
               "mjtDisableBit.mjDSBL_MIDPHASE", "mjtDisableBit.mjDSBL_EULERDAMP",
               "mjtDisableBit.mjDSBL_AUTORESET"),
    ),
    Requirement(
        "REQ-DSBL-002", "island/ccd disable flags",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "island disable, native CCD vs libccd MPR selection, and multicontact disable paths qualified across rigid, terrain and deformable profiles",
        "mujoco_metal/islands.py; mujoco_metal/shaders/common_ccd_production.metal", "validate compiled island/CCD flags and profile composition",
        "MetalSimulation(profile='integrated_scalable_v1')", "017",
        ("test_scalable_017.py", "test_solver_completion_014.py"),
        enums=("mjtDisableBit.mjDSBL_NATIVECCD", "mjtDisableBit.mjDSBL_ISLAND",
               "mjtDisableBit.mjDSBL_MULTICCD"),
    ),
    Requirement(
        "REQ-DSBL-003", "disable-bit count sentinel",
        Stage.MODEL, Implementation.NOT_IMPLEMENTED, Qualification.UNQUALIFIED,
        Execution.NONE, "mjNDISABLE is a count, not a flag",
        "mujoco/mjmodel.h", "never admitted",
        "none", "005", (),
        enums=("mjtDisableBit.mjNDISABLE",),
    ),
    # Enable flags.
    Requirement(
        "REQ-ENBL-001", "override/energy enable flags",
        Stage.API, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "global contact overrides (o_margin, o_solref, o_solimp, o_friction) and retained potential/kinetic energy paths qualified across admitted profiles",
        "mujoco_metal/coupled_constraints.py", "validate compiled override payload and profile-specific energy paths",
        "MetalSimulation", "020", ("test_contact_override_020.py", "test_public_enable_history_plugin_composition_019.py",
         "test_energy_lifecycle_006.py"),
        enums=("mjtEnableBit.mjENBL_OVERRIDE", "mjtEnableBit.mjENBL_ENERGY"),
    ),
    Requirement(
        "REQ-ENBL-002", "forward/inverse enable flags",
        Stage.DYNAMICS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "prepared forward/inverse comparison and Euler/implicit discrete acceleration conversion qualified across dense and component profiles",
        "mujoco_metal/native_api.py", "validate supported integration profile and prepared-stage/query ownership",
        "MetalSimulation; native_api.mj_inverseSkip; native_api.mj_compareFwdInv", "019",
        ("test_native_inverse_stages.py", "test_native_prepared_api_019.py",
         "test_sparse_implicit_public_019.py", "test_sparse_implicit_query_transactions.py"),
        enums=("mjtEnableBit.mjENBL_FWDINV", "mjtEnableBit.mjENBL_INVDISCRETE"),
    ),
    Requirement(
        "REQ-ENBL-003", "sleep enable flag",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "device-owned multi-tree island sleep/wake countdown, contact/force/equality wake, sensor refresh, and checkpoint replay qualified on scalable profiles",
        "mujoco_metal/islands.py", "native sleep advance",
        "MetalSimulation(profile='integrated_scalable_v1')", "017",
        ("test_scalable_017.py", "test_humanoid_workcell_showcase.py"),
        enums=("mjtEnableBit.mjENBL_SLEEP",),
    ),
    Requirement(
        "REQ-ENBL-004", "exact-diagonal enable flag",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE,
        "integrated dense and component paths compute exact diag(J M^-1 J^T) and cone-specific impedance across PGS/CG/Newton and prepared/inverse stages",
        "mujoco_metal/constraint_impedance.py",
        "assembly-only rows, exact mass solves, then preassembled-row solve",
        "MetalSimulation.prepare_forward_position; MetalSimulation.prepare_forward_constraint; native_api.mj_inverseSkip",
        "014",
        ("test_constraint_impedance_public_020.py", "test_constraint_impedance_020.py"),
        enums=("mjtEnableBit.mjENBL_DIAGEXACT",),
    ),
    Requirement(
        "REQ-ENBL-005", "enable-bit count sentinel",
        Stage.MODEL, Implementation.NOT_IMPLEMENTED, Qualification.UNQUALIFIED,
        Execution.NONE, "mjNENABLE is a count, not a flag",
        "mujoco/mjmodel.h", "never admitted",
        "none", "005", (),
        enums=("mjtEnableBit.mjNENABLE",),
    ),
    # Stepping profiles.
    Requirement(
        "REQ-PROF-001", "contact_free_euler_v1 baseline",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "unforced Euler baseline",
        "mujoco_metal/stepping.py", "accept contact-disabled Euler models",
        "MetalSimulation", "baseline", ("test_simulation.py",),
    ),
    Requirement(
        "REQ-PROF-002", "forces/motor/transmission/fluid/passive/sensor Euler profiles",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "per-profile bounded subsets",
        "mujoco_metal/stepping.py", "accept listed profile/model pairs",
        "MetalSimulation", "baseline",
        ("test_forces.py", "test_transmissions.py", "test_fluid.py",
         "test_passive.py", "test_sensors.py", "test_sensor_families_016.py",
         "test_sensor_force_016.py", "test_sensor_spatial_016.py",
         "test_sensor_remaining_016.py", "test_integrators_015.py"),
    ),
    Requirement(
        "REQ-PROF-003", "joint_constraints_euler_v1 scalar stage",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "scalar-only stage; connect/weld explicitly not admitted",
        "mujoco_metal/joint_constraints.py", "accept scalar joint content only",
        "MetalSimulation", "baseline", ("test_joint_constraints.py",),
    ),
    Requirement(
        "REQ-PROF-004", "normal/friction contact Euler profiles",
        Stage.CONSTRAINTS, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "bounded normal/pyramidal sphere slices",
        "mujoco_metal/contact.py", "accept listed contact content only",
        "MetalSimulation", "baseline", ("test_contact.py",),
    ),
    Requirement(
        "REQ-PROF-005", "integrated_euler_v1 unified pipeline",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "nv<=32, pairs<=16, slots<=24, rows<=96",
        "mujoco_metal/simulation.py", "accept validated integrated models",
        "MetalSimulation(profile='integrated_euler_v1')", "004",
        ("test_integrated_simulation.py", "test_connect_weld.py",
         "test_equality_activity.py", "test_equality_qualification.py"),
    ),
    Requirement(
        "REQ-PROF-006", "RK4 variants",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "qualified contact-free RK4 subsets; development integrated RK4 has separate, incomplete lifecycle qualification",
        "mujoco_metal/runge_kutta.py", "accept listed RK4 profile/model pairs",
        "MetalSimulation", "baseline", ("test_runge_kutta.py",),
    ),
    Requirement(
        "REQ-PROF-007", "implicitfast profile",
        Stage.INTEGRATION, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE, "constant damping + eligible free-body midpoint",
        "mujoco_metal/implicit.py", "accept eligible models",
        "MetalSimulation", "baseline", ("test_implicit.py",),
    ),
    # Upstream-host API routes (explicit hybrid/host utilities, not GPU rewrites).
    Requirement(
        "REQ-API-001", "host XML compilation/model editing/serialization",
        Stage.API, Implementation.UPSTREAM_CPU_ONLY, Qualification.UNQUALIFIED,
        Execution.UPSTREAM_HOST, "upstream host route, not a GPU rewrite",
        "mujoco.MjSpec", "host only",
        "mujoco.MjModel.from_xml_string", "005", (),
    ),
    Requirement(
        "REQ-API-002", "host OpenGL visualization",
        Stage.RENDERING, Implementation.UPSTREAM_CPU_ONLY, Qualification.UNQUALIFIED,
        Execution.UPSTREAM_HOST, "OpenGL only; no Metal renderer",
        "mujoco.Renderer", "host only",
        "demo_recording.ComparisonRecorder", "out-of-scope", (),
    ),
    Requirement(
        "REQ-API-003", "native public stage and dynamics wrappers",
        Stage.API, Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
        Execution.DEVICE,
        "package wrappers operate on MetalSimulation; similarly named mujoco bindings remain upstream CPU APIs, and wrapper coverage is limited to the explicit pinned entrypoint list in pinned_surface.json",
        "mujoco_metal/native_api.py; pinned_surface.json:package_entrypoints",
        "explicit package counterpart map and per-entrypoint stage/query ownership",
        "mujoco_metal.native_api", "019",
        ("test_native_prepared_api_019.py", "test_native_inverse_stages.py",
         "test_mass_queries_019.py", "test_native_api_sparse_019.py",
         "test_api_extensions_qualification_019.py"),
    ),
    Requirement(
        "REQ-REL-001", "wheel build/install qualification and coverage closure",
        Stage.API, Implementation.LOWERED, Qualification.CPU_ORACLE,
        Execution.HOST, "clean workspace-local wheel install, bundled shaders/assets/receipts, CLI doctor/coverage/demo, flagship humanoid_workcell showcase, and reconciled matrix",
        "metal/pyproject.toml", "build/install in workspace-local env",
        "pip install ./metal", "020",
        ("test_packaging.py", "test_doctor.py", "test_demo_cli.py",
         "test_packaged_demo_imports.py", "test_cross_feature_closure_020.py",
         "test_humanoid_workcell_showcase.py"),
    ),
)


# Individual bundled plugins are distinct from our NativePlugin extension
# protocol. Registering a custom device callback does not port an upstream
# plugin's compiled configuration, state, force/sensor/SDF or lifecycle ABI.
# Names verified against the MuJoCo 3.10.0 wheel's plugin registration table.
_BUNDLED_PLUGIN_ROWS = (
    ("REQ-PLUG-001", "mujoco.pid", Stage.DYNAMICS, "plugin/actuator/pid.cc"),
    ("REQ-PLUG-002", "mujoco.elasticity.cable", Stage.DYNAMICS,
     "plugin/elasticity/cable.cc"),
    ("REQ-PLUG-003", "mujoco.sensor.touch_grid", Stage.SENSOR,
     "plugin/sensor/touch_grid.cc"),
    ("REQ-PLUG-004", "mujoco.sdf.bolt", Stage.COLLISION, "plugin/sdf/bolt.cc"),
    ("REQ-PLUG-005", "mujoco.sdf.bowl", Stage.COLLISION, "plugin/sdf/bowl.cc"),
    ("REQ-PLUG-006", "mujoco.sdf.gear", Stage.COLLISION, "plugin/sdf/gear.cc"),
    ("REQ-PLUG-007", "mujoco.sdf.nut", Stage.COLLISION, "plugin/sdf/nut.cc"),
    ("REQ-PLUG-008", "mujoco.sdf.torus", Stage.COLLISION, "plugin/sdf/torus.cc"),
)
_BUNDLED_PLUGIN_IMPLEMENTATION = {
    "mujoco.pid": (
        "MetalSimulation / MetalBundledPID",
        "compiled PID adapter and stateful slew/integral/derivative actuator integration qualified on admitted profiles",
        ("test_bundled_plugins_019.py", "test_humanoid_workcell_showcase.py")),
    "mujoco.elasticity.cable": (
        "MetalSimulation / MetalBundledCable",
        "compiled twist/bend/vmax cable lowering and native force producer qualified on admitted profiles",
        ("test_bundled_cable_019.py", "test_cross_feature_closure_020.py")),
    "mujoco.sensor.touch_grid": (
        "MetalSimulation / MetalBundledTouchGrid",
        "compiled spherical/Cartesian touch-grid lowering and native post-constraint taxel sensor producer qualified on admitted profiles",
        ("test_bundled_touch_grid_019.py", "test_humanoid_workcell_showcase.py")),
}
for _name in ("mujoco.sdf.bolt", "mujoco.sdf.bowl", "mujoco.sdf.gear",
              "mujoco.sdf.nut", "mujoco.sdf.torus"):
  _BUNDLED_PLUGIN_IMPLEMENTATION[_name] = (
      "MetalPluginSDFQuery / MetalSimulation",
      "compiled native analytic SDF distance/gradient provider, ray queries, and narrowphase collision qualified on admitted profiles",
      ("test_bundled_plugins_019.py",))

REQUIREMENTS += tuple(
    Requirement(
        ident, name, stage, Implementation.NATIVE_GPU,
        Qualification.GPU_QUALIFIED, Execution.DEVICE,
        _BUNDLED_PLUGIN_IMPLEMENTATION[name][1],
        source, "validate compiled bundled configuration and profile-specific native composition; reject unknown plugins",
        _BUNDLED_PLUGIN_IMPLEMENTATION[name][0], "019",
        ("test_bundled_plugin_inventory.py",) + _BUNDLED_PLUGIN_IMPLEMENTATION[name][2],
    )
    for ident, name, stage, source in _BUNDLED_PLUGIN_ROWS
)


def requirement_ids():
  """Return all requirement IDs in definition order."""
  return tuple(req.id for req in REQUIREMENTS)


def enum_coverage():
  """Map each covered `Enum.member` string to its requirement IDs."""
  covered = {}
  for req in REQUIREMENTS:
    for member in req.enums:
      covered.setdefault(member, []).append(req.id)
  return covered


def unclassified_enum_members():
  """Return pinned enum members covered by no requirement (drift signal)."""
  covered = enum_coverage()
  missing = []
  for enum_name in _ENUMS:
    enum_type = getattr(mujoco, enum_name, None)
    if enum_type is None:
      missing.append(enum_name)
      continue
    for member_name in enum_type.__members__:
      if f"{enum_name}.{member_name}" not in covered:
        missing.append(f"{enum_name}.{member_name}")
  return tuple(missing)


# Model-field classification: longest-prefix match against FIELD_RULES, with
# exact-name exceptions checked first. Every rule must match at least one field
# (dead rules fail the drift test); every field must match exactly one rule.
FIELD_RULES = (
    # Named-object accessors (not physics constants) and counts.
    ("actuator", "007", "actuator objects"),
    ("body", "baseline", "body objects"),
    ("cam", "016", "camera calibration and pose are inputs to camera-projection sensors; renderer APIs are host-side"),
    ("eq", "004", "equality objects"),
    ("exclude", "baseline", "exclusion objects"),
    ("geom", "baseline", "geom objects"),
    ("jnt", "baseline", "joint objects"),
    ("mat", "011", "material objects"),
    ("pair", "baseline", "explicit contact pairs"),
    ("sensor", "baseline", "sensor objects; unadmitted types in 016"),
    ("site", "baseline", "site objects"),
    ("tendon", "008", "tendon objects"),
    ("nbvh", "011", "BVH counts"),
    ("nbvhdynamic", "011", "BVH counts"),
    ("nbvhstatic", "011", "BVH counts"),
    ("name_keyadr", "006", "keyframe name index for native reset selection"),
    ("nemax", "004", "equality sizing"),
    ("nexclude", "baseline", "exclusion counts"),
    ("nflex", "018", "flex counts"),
    ("nflexbending", "018", "flex counts"),
    ("nflexedge", "018", "flex counts"),
    ("nflexelem", "018", "flex counts"),
    ("nflexelemdata", "018", "flex counts"),
    ("nflexelemedge", "018", "flex counts"),
    ("nflexevpair", "018", "flex counts"),
    ("nflexnode", "018", "flex counts"),
    ("nflexshelldata", "018", "flex counts"),
    ("nflexstiffness", "018", "flex counts"),
    ("nflextexcoord", "018", "flex counts"),
    ("nflexvert", "018", "flex counts"),
    ("ngravcomp", "baseline", "gravity-compensation counts"),
    ("nhistory", "015", "history counts"),
    ("nmat", "011", "material counts"),
    ("nnames", "out-of-scope", "naming metadata"),
    ("nnames_map", "out-of-scope", "naming metadata"),
    ("noct", "011", "mesh octree counts"),
    ("npair", "baseline", "pair counts"),
    ("ntendon", "008", "tendon counts"),
    # Actuation families.
    ("actuator_", "007", "actuator dynamics/gains/biases; zero-armature subset in baseline"),
    # Tendons: fixed subset baseline, spatial/limits/friction/equality later.
    ("tendon_", "008", "tendon mechanics; fixed-joint subset in baseline"),
    ("ten_", "008", "tendon derived quantities"),
    ("wrap_", "008", "tendon path/wrapping"),
    # Deformables.
    ("flex", "018", "flex/deformable subsystem"),
    ("flexedge", "018", "flex edges"),
    ("flexvert", "018", "flex vertices"),
    ("mesh", "011", "mesh assets and collision hulls"),
    ("skin", "011", "skins follow meshes"),
    ("hfield", "012", "heightfields"),
    ("tex", "011", "mesh textures"),
    ("texture", "011", "mesh textures"),
    ("mat_", "011", "mesh materials"),
    ("material", "011", "mesh materials"),
    ("bvh", "011", "collision acceleration structures"),
    # Cameras/lights/visuals/naming: upstream host, out of scope for physics.
    ("cam_", "016", "camera calibration and pose feed native camera-projection sensors"),
    ("camera", "016", "camera model accessor supplies camera-projection sensor inputs"),
    ("actuator_user", "019", "actuator extension user parameters"),
    ("body_user", "019", "body extension user parameters"),
    ("cam_user", "019", "camera extension user parameters"),
    ("geom_user", "019", "geometry extension user parameters"),
    ("jnt_user", "019", "joint extension user parameters"),
    ("sensor_user", "019", "sensor extension user parameters"),
    ("site_user", "019", "site extension user parameters"),
    ("tendon_user", "019", "tendon extension user parameters"),
    ("light", "out-of-scope", "lights are visualization"),
    ("vis", "out-of-scope", "visualization only"),
    ("name", "out-of-scope", "naming metadata"),
    ("names", "out-of-scope", "naming metadata"),
    ("text", "out-of-scope", "custom text metadata"),
    ("tuple", "out-of-scope", "custom tuple metadata"),
    ("numeric", "out-of-scope", "custom numeric metadata"),
    ("nuser_", "019", "extension user-parameter dimensions"),
    ("ntext", "out-of-scope", "custom text counts"),
    ("ntex", "out-of-scope", "asset counts"),
    ("nmesh", "011", "compiled collision mesh asset counts"),
    ("nskin", "out-of-scope", "asset counts"),
    ("nhfield", "012", "compiled heightfield asset counts"),
    ("nlight", "out-of-scope", "visual counts"),
    ("ncam", "016", "camera-projection sensor dimensions"),
    ("nkey", "006", "compiled keyframe data used by native reset"),
    ("key", "006", "compiled keyframe values used by native reset"),
    ("keyframe", "006", "compiled keyframe accessor used by native reset"),
    ("plugin", "019", "plugin lifecycle"),
    ("nplugin", "019", "plugin counts"),
    # Solver/island/sleep internals.
    ("map", "017", "sparse/index maps"),
    ("B_", "017", "sparse structures"),
    ("D_", "017", "sparse structures"),
    ("M_", "017", "sparse structures"),
    ("nB", "017", "sparse counts"),
    ("nC", "017", "sparse counts"),
    ("nD", "017", "sparse counts"),
    ("nM", "017", "sparse counts"),
    ("nJmom", "007", "actuator moment counts"),
    ("nJten", "008", "tendon Jacobian counts"),
    ("nJfe", "018", "flex Jacobian counts"),
    ("nJfv", "018", "flex Jacobian counts"),
    ("oct", "011", "mesh octree"),
    ("tree", "017", "kinematic tree/island bookkeeping"),
    ("ntree", "017", "tree counts"),
    ("stat", "014", "compiled mean inertia is an input to solver cost scaling"),
    ("from", "out-of-scope", "internal source ranges"),
    ("signature", "out-of-scope", "pair/exclude signatures"),
    ("bind", "out-of-scope", "skin binding metadata"),
    ("equality", "004", "equality count metadata"),
    ("joint", "baseline", "joint count metadata"),
    ("nq", "baseline", "dimensions"),
    ("nv", "baseline", "dimensions"),
    ("nu", "baseline", "dimensions"),
    ("na", "007", "activation dimensions"),
    ("nbody", "baseline", "dimensions"),
    ("njnt", "baseline", "dimensions"),
    ("ngeom", "baseline", "dimensions"),
    ("nsite", "baseline", "dimensions"),
    ("neq", "004", "equality dimensions"),
    ("nmocap", "006", "mocap counts"),
    ("nconmax", "baseline", "contact workspace sizing"),
    ("njmax", "baseline", "constraint workspace sizing"),
    ("narena", "017", "arena sizing"),
    ("nbuffer", "017", "buffer counts"),
    ("nuserdata", "019", "user data is retained state and extension input"),
    ("ntuple", "out-of-scope", "custom counts"),
    ("nwrap", "008", "tendon wrap counts"),
    ("nnumeric", "out-of-scope", "custom counts"),
    ("ntextdata", "out-of-scope", "custom counts"),
    ("ntupledata", "out-of-scope", "custom counts"),
    ("ntexdata", "011", "asset data counts"),
    ("npaths", "out-of-scope", "asset path counts"),
    ("paths", "out-of-scope", "asset paths"),
    # Core rigid-body/dynamics/contact/constraint fields used by lowering.
    ("body_", "baseline", "rigid-body constants"),
    ("jnt_", "baseline", "joint constants"),
    ("dof_", "baseline", "dof constants"),
    ("geom_", "baseline", "geom constants"),
    ("site_", "baseline", "site constants"),
    ("eq_", "004", "equality constants"),
    ("pair_", "baseline", "explicit contact pairs"),
    ("exclude_", "baseline", "exclusions"),
    ("sensor_", "baseline", "admitted sensor subset; rest in 016"),
    ("nsensor", "baseline", "sensor counts"),
    ("nsensordata", "baseline", "sensor counts"),
    ("qpos", "baseline", "reference configuration"),
    ("opt", "baseline", "options; unlisted option handling per milestone"),
)


def classify_model_field(name):
  """Return the (milestone, note) rule for one MjModel attribute name."""
  exact = {
      "from_binary_path": ("005", "host constructor for a pinned compiled model"),
      "from_xml_path": ("005", "host XML model constructor"),
      "from_xml_string": ("005", "host XML model constructor"),
  }
  if name in exact:
    return exact[name]
  best = None
  for rule, milestone, note in FIELD_RULES:
    if name == rule or name.startswith(rule):
      if best is None or len(rule) > len(best[0]):
        best = (rule, milestone, note)
  if best is None:
    return None
  return best[1], best[2]


def coverage_table():
  """Render the requirement inventory as a Markdown table."""
  lines = [
      "| ID | Capability | Execution | Status | Owner | Limitation | Admission | Tests |",
      "|---|---|---|---|---|---|---|---|",
  ]
  for req in REQUIREMENTS:
    status = f"{req.implementation.value}/{req.qualification.value}"
    tests = ", ".join(req.tests) if req.tests else "—"
    lines.append(
        f"| {req.id} | {req.name} | {req.execution.value} | {status} | "
        f"{req.milestone} | {req.limitation} | {req.admission} | {tests} |"
    )
  return "\n".join(lines) + "\n"


def _jsonable_requirement(req):
  data = asdict(req)
  data["stage"] = req.stage.value
  data["implementation"] = req.implementation.value
  data["qualification"] = req.qualification.value
  data["execution"] = req.execution.value
  data["tests"] = list(req.tests)
  data["enums"] = list(req.enums)
  return data


def feature_status():
  """Return the immutable pinned-version inventory without loading Torch."""
  return FEATURES


_FEATURE_REQUIREMENTS = {
    "collision pipeline": ("REQ-GEO-001", "REQ-GEO-002", "REQ-GEO-003", "REQ-GEO-004", "REQ-GEO-005"),
    "constraint assembly and solvers": ("REQ-CON-001",),
    "forward/inverse dynamics": ("REQ-API-003",),
    "integrators/stepping": ("REQ-PROF-005", "REQ-PROF-006", "REQ-PROF-007"),
}


def _coherent_feature_inventory():
  requirements = {row.id: row for row in REQUIREMENTS}
  rows = []
  for feature in _inventory():
    ids = _FEATURE_REQUIREMENTS.get(feature.name)
    if ids is not None:
      owners = [requirements[ident] for ident in ids]
      qual = (
          Qualification.GPU_QUALIFIED
          if all(r.qualification == Qualification.GPU_QUALIFIED for r in owners)
          else Qualification.UNQUALIFIED
      )
      rows.append(Feature(feature.name, feature.stage,
                          Implementation.NATIVE_GPU, qual,
                          Execution.DEVICE,
                          "; ".join(f"{r.id}: {r.limitation}" for r in owners)))
    elif feature.name == "actuator evaluation":
      rows.append(Feature(feature.name, feature.stage,
                          Implementation.NATIVE_GPU, Qualification.GPU_QUALIFIED,
                          Execution.DEVICE,
                          "built-in actuator families, USER callback protocols, and bundled mujoco.pid qualified across admitted transmissions and integrators"))
    elif feature.name.startswith("api:"):
      rows.append(Feature(feature.name, feature.stage,
                          Implementation.UPSTREAM_CPU_ONLY, Qualification.UNQUALIFIED,
                          Execution.UPSTREAM_HOST,
                          "upstream bindings retain their host execution; explicit package counterparts "
                          "and missing functions are classified individually in pinned_surface.json"))
    elif feature.name == "bounded implicitfast":
      rows.append(Feature(feature.name, feature.stage, feature.implementation,
                          feature.qualification, feature.execution,
                          "historically qualified narrow implicitfast profile; full implicit and scalable "
                          "effective-mass implementations have separate, incomplete composition qualification"))
    elif feature.name == "current-state sensor queries":
      rows.append(Feature(feature.name, feature.stage, feature.implementation,
                          feature.qualification, feature.execution,
                          "historically qualified current-state subset; stored step stages, history, "
                          "delay and spatial queries have separate, incomplete composition qualification"))
    else:
      rows.append(feature)
  return tuple(rows)


FEATURES = _coherent_feature_inventory()
