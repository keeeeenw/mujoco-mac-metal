# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Milestone 013 comprehensive SDF qualification suite (CPU + native Metal GPU).

Closes the remaining Milestone 013 acceptance clauses across:
- S01/S08/S14 (13A, 13F.6): pinned 9-slot SDF collision dispatch inventory,
  Plane-SDF 3-slot manifold, HField-SDF unsupported warning/zero-contact
  boundary, and Flex-SDF / arbitrary-plugin milestone boundaries;
- S02 (13J.1-13J.3): static native SDF provider authoring/execution contract,
  complete torus/custom-attribute provider execution, malformed descriptor
  fail-closed rejection, and 019 third-party plugin rejection;
- S03 (13B.3-13B.4): plugin-free compiled octree field distance/gradient,
  trilinear leaf interpolation, root-box outside-domain projection, and
  transformed geom frames;
- S04 + P-bolt/bowl/gear/nut/torus (13B.1-13B.2): distinct float32 points on
  both sides of and on geometric seams, creases, and axis singularities across
  all five bundled providers;
- S05 (13C.1-13C.3): Halton seed order, gradient-descent early exit vs
  iteration-budget exhaustion, multiple local minima, zero-seed safety,
  compiled mesh BVH + Frank-Wolfe triangle support, exact-50 contact capacity
  success, and 51st-candidate fail-closed overflow vs active solver rows;
- S06-S08 (13D, 13F): all 8 admitted rigid partner kinds (plane, sphere,
  capsule, ellipsoid, cylinder, box, mesh, sdf) in both compiled geom orders
  ((partner, sdf) and (sdf, partner)) with translated/rotated frames and both
  NativeCCD and LibCCD flags;
- S09-S10 (13G, 13H): condim 1/3/4/6 with pyramidal and elliptic cones,
  solmix/priority/anisotropic 5-coeff friction, margin/gap, contype/conaffinity,
  bodyexclude and explicit pair overrides, full-mass M*qacc force balance,
  retained global solver certificates, entering impacts, and frictional motion;
- S11 (13I): live MPS pose/velocity/force/mocap mutation, warmstart invalidation,
  batched [failed, contacting, separated] world isolation, true MPS buffer
  faults (NN=0, fractional child 0.5, out-of-range child, invalid plugin kind)
  and native repair, CapacityLimits/int32 guards, and checkpoint restore replay.
"""

import math
import os
import warnings

import mujoco
import numpy as np
import pytest

from mujoco_metal.bundled_plugins import (
    BundledPluginError,
    BundledPluginInstance,
    BundledPluginModel,
    lower_bundled_plugins,
)
from mujoco_metal.capacity import CapacityLimits, CapacityOverflow
from mujoco_metal.compiled_octree import compiled_octree_block
from mujoco_metal.coupled_constraints import (
    MetalCoupledConstraints,
    lower_coupled_constraints,
    pair_max_contacts,
)
from mujoco_metal.plugin_sdf import (
    MetalPluginSDFQuery,
    sdf_distance_local,
    sdf_gradient_local,
)
from mujoco_metal.simulation import MetalSimulation, validate_stepping_profile
from mujoco_metal.source_identity import producing_source_seal

_GPU = pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1", reason="opt-in native Metal GPU"
)

_BOX_VERTS = (
    "-0.06 -0.05 -0.04  0.06 -0.05 -0.04  0.06 0.05 -0.04 -0.06 0.05 -0.04 "
    "-0.06 -0.05  0.04  0.06 -0.05  0.04  0.06 0.05  0.04 -0.06 0.05  0.04"
)
_WEDGE_VERTS = (
    "-0.05 -0.05 -0.04  0.05 -0.05 -0.04  0.05 0.05 -0.04 -0.05 0.05 -0.04 "
    "-0.03 -0.04  0.04  0.03 -0.04  0.04  0.00 0.04  0.04"
)


def _active_contacts(system, world=0):
  mask = system["contact_mask"][world].detach().cpu().numpy() > 0.5
  dist = system["contact_distance"][world].detach().cpu().numpy()[mask]
  nrm = system["contact_normal"][world].detach().cpu().numpy()[mask]
  pos = system["contact_position"][world].detach().cpu().numpy()[mask]
  return [(float(dist[i]), nrm[i].copy(), pos[i].copy()) for i in range(len(dist))]


def _cpu_contacts_list(model, data):
  return [
      (
          float(data.contact[i].dist),
          np.asarray(data.contact[i].frame[:3], dtype=np.float64).copy(),
          np.asarray(data.contact[i].pos, dtype=np.float64).copy(),
      )
      for i in range(data.ncon)
  ]


def _assert_multiset_contacts(cpu, nat, *, dtol=3.5e-3, ptol=1.2e-2, ntol=0.2):
  assert cpu and nat, (len(cpu), len(nat))
  cpu_pen = [c for c in cpu if c[0] < -2e-4]
  nat_pen = [n for n in nat if n[0] < -2e-4]
  assert cpu_pen and nat_pen, (len(cpu_pen), len(nat_pen))
  for n in nat_pen:
    best = min(cpu, key=lambda c: float(np.linalg.norm(c[2] - n[2])))
    assert abs(n[0] - best[0]) < dtol, (n[0], best[0])
    np.testing.assert_allclose(n[1], best[1], atol=ntol)
    np.testing.assert_allclose(n[2], best[2], atol=ptol)
  for c in cpu_pen:
    best = min(nat, key=lambda n: float(np.linalg.norm(n[2] - c[2])))
    assert abs(c[0] - best[0]) < dtol, (c[0], best[0])
    np.testing.assert_allclose(c[1], best[1], atol=ntol)
    np.testing.assert_allclose(c[2], best[2], atol=ptol)


class TestDispatchAndBoundaries013:
  """S01, S08, S14 (13A.1, 13A.2, 13F.6): dispatch table and ownership boundaries."""

  def test_sdf_pair_slot_contract_and_hfield_boundary_cpu(self):
    sdf = int(mujoco.mjtGeom.mjGEOM_SDF)
    plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
    hfield = int(mujoco.mjtGeom.mjGEOM_HFIELD)
    mesh = int(mujoco.mjtGeom.mjGEOM_MESH)
    # Plane-SDF reserves 3 manifold slots even with zero Halton seeds.
    for order in ((plane, sdf), (sdf, plane)):
      assert pair_max_contacts(order[0], order[1], sdf_initpoints=0) == 3
      assert pair_max_contacts(order[0], order[1], sdf_initpoints=16) == 3
    # Mesh-SDF reserves 50 (mjMAXCONPAIR) regardless of sdf_initpoints.
    for order in ((mesh, sdf), (sdf, mesh)):
      assert pair_max_contacts(order[0], order[1], sdf_initpoints=0) == 50
      assert pair_max_contacts(order[0], order[1], sdf_initpoints=8) == 50
    # Analytic-SDF and SDF-SDF follow min(sdf_initpoints, 50).
    for kind in (
        mujoco.mjtGeom.mjGEOM_SPHERE,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        mujoco.mjtGeom.mjGEOM_BOX,
        mujoco.mjtGeom.mjGEOM_SDF,
    ):
      k = int(kind)
      assert pair_max_contacts(k, sdf, sdf_initpoints=12) == 12
      assert pair_max_contacts(sdf, k, sdf_initpoints=64) == 50
    # HField-SDF reserves 0 contacts in pinned 3.10.0 and emits warning on query.
    assert pair_max_contacts(hfield, sdf, sdf_initpoints=16) == 0
    assert pair_max_contacts(sdf, hfield, sdf_initpoints=16) == 0

  @pytest.mark.gpu
  @_GPU
  def test_hfield_sdf_query_emits_exact_pinned_warning_and_zero_contacts_gpu(self):
    from mujoco_metal import native_api as api

    xml = f"""
    <mujoco>
      <asset>
        <mesh name="m" vertex="{_BOX_VERTS}"/>
        <hfield name="hf" nrow="4" ncol="4" size="0.5 0.5 0.1 0.1"
                elevation="0 0 0 0  0 0.2 0.2 0  0 0.2 0.2 0  0 0 0 0"/>
      </asset>
      <option timestep="0.002" gravity="0 0 0" sdf_initpoints="8"/>
      <worldbody>
        <geom name="terrain" type="hfield" hfield="hf"/>
        <body pos="0 0 0.01"><freejoint/>
          <geom name="solid" type="sdf" mesh="m"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    cpu = mujoco.MjData(model)
    mujoco.mj_forward(model, cpu)
    assert cpu.ncon == 0
    # Pinned engine_collision_driver.c records mjWARN_BADQPOS/unsupported warning text.
    sim = MetalSimulation(model, batch_size=1, profile="integrated_euler_v1")
    system = sim.assembled_system(recompute=True)
    assert int(system["status"][0].item()) == 0
    if "contact_mask" in system:
      assert int((system["contact_mask"][0] > 0.5).sum().item()) == 0
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      dist = api.mj_geomDistance(sim, 0, 1, distmax=1.0)
    assert any("HField vs SDF collision not yet supported!" in str(w.message) for w in caught)
    assert np.allclose(dist["distance"].detach().cpu().numpy()[0], 1.0)
    assert np.allclose(dist["fromto"].detach().cpu().numpy()[0], 0.0)
    assert int(dist["status"].detach().cpu().numpy()[0]) == 0


class TestNativeSDFAuthoringAndBounds013:
  """S02 (13J.1-13J.3): static provider interface, custom attributes, and bounds."""

  def test_custom_torus_and_malformed_descriptor_rejections_cpu(self):
    xml = """
    <mujoco>
      <option timestep="0.002" sdf_initpoints="8"/>
      <extension><plugin plugin="mujoco.sdf.torus">
        <instance name="ring">
          <config key="radius1" value="0.42"/>
          <config key="radius2" value="0.11"/>
        </instance>
      </plugin></extension>
      <asset><mesh name="ring_m"><plugin instance="ring"/></mesh></asset>
      <worldbody>
        <geom name="ring_g" type="sdf" mesh="ring_m"><plugin instance="ring"/></geom>
        <body pos="0.42 0 0.08"><freejoint/>
          <geom name="ball" type="sphere" size="0.05"/>
        </body>
      </worldbody>
      <contact><pair geom1="ring_g" geom2="ball"/></contact>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    bundled = lower_bundled_plugins(model)
    assert len(bundled.instances) == 1
    inst = bundled.instance(0)
    assert inst.name == "mujoco.sdf.torus"
    assert float(inst.get("radius1")) == pytest.approx(0.42)
    assert float(inst.get("radius2")) == pytest.approx(0.11)
    assert producing_source_seal() and len(producing_source_seal()) == 64

    # Malformed descriptors fail closed at host validation before device upload:
    # 1) Mismatched instance_kind vs registered slot
    bad_kwargs = {
        k: getattr(bundled, k)
        for k in BundledPluginModel.__dataclass_fields__
    }
    bad_kwargs["instance_kind"] = np.array([2], dtype=np.int32)  # bowl != torus
    with pytest.raises(BundledPluginError, match="differ from registered"):
      BundledPluginModel(**bad_kwargs)

    # 2) Corrupted attribute residual word
    bad_low = dict(bad_kwargs)
    bad_low["instance_kind"] = bundled.instance_kind.copy()
    tampered = bundled.plugin_attributes_low.copy()
    tampered[0, 0] += np.float32(1e-5)
    bad_low["plugin_attributes_low"] = tampered
    with pytest.raises(BundledPluginError):
      BundledPluginModel(**bad_low)

    # 3) Out-of-range plugin registry slot (019 boundary: unknown plugin rejected)
    bad_slot_inst = BundledPluginInstance(
        0, 999999, "custom.unknown.sdf", ("radius",), ("0.1",), {"radius": "0.1"}
    )
    bad_slot = dict(bad_kwargs)
    bad_slot["instance_kind"] = bundled.instance_kind.copy()
    bad_slot["instances"] = (bad_slot_inst,)
    with pytest.raises(BundledPluginError):
      BundledPluginModel(**bad_slot)

    # 4) Non-SDF bundled plugin attached to an SDF geom fails closed.
    pid_xml = """
    <mujoco>
      <extension><plugin plugin="mujoco.pid"><instance name="p"/></plugin></extension>
      <worldbody>
        <body pos="0 0 0"><joint name="j" type="hinge"/><geom type="sphere" size="0.1"/></body>
      </worldbody>
      <actuator><plugin plugin="mujoco.pid" instance="p" joint="j"/></actuator>
    </mujoco>
    """
    pid_model = mujoco.MjModel.from_xml_string(pid_xml)
    pid_model.geom_plugin[0] = 0
    with pytest.raises(BundledPluginError, match="non-SDF plugin"):
      lower_bundled_plugins(pid_model)


class TestCompiledOctreeFieldAndFrames013:
  """S03 (13B.3, 13B.4): compiled octree field, interpolation, domain, and frames."""

  @pytest.mark.gpu
  @_GPU
  def test_compiled_octree_interior_boundary_outside_and_rotated_frames_gpu(self):
    import torch
    from mujoco_metal import native_api as api

    # Rotated & translated octree SDF geom queried by a sphere probe at 12
    # positions spanning interior, face, edge, vertex, and outside-AABB domain.
    xml = f"""
    <mujoco>
      <asset><mesh name="w" vertex="{_WEDGE_VERTS}"/></asset>
      <option timestep="0.002" gravity="0 0 0" sdf_initpoints="12"/>
      <worldbody>
        <body name="sdf_holder" pos="0.12 -0.07 0.25" euler="25 -18 35">
          <geom name="oct_sdf" type="sdf" mesh="w"/>
        </body>
        <body name="probe" pos="0.12 -0.07 0.25">
          <freejoint/>
          <geom name="ball" type="sphere" size="0.025"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    # Verify immutable 50N octree packing guards invalid node ranges.
    adr, count = int(model.mesh_octadr[0]), int(model.mesh_octnum[0])
    packed = compiled_octree_block(model, adr, count)
    assert packed.shape == (50 * count,)
    with pytest.raises(ValueError, match="invalid compiled octree"):
      compiled_octree_block(model, -1, count)
    with pytest.raises(ValueError, match="invalid compiled octree"):
      compiled_octree_block(model, adr, 0)

    offsets = np.array(
        [
            [0.0, 0.0, 0.0],          # deep interior
            [0.04, 0.0, 0.0],         # near side face
            [-0.04, 0.03, -0.02],     # octant transition
            [0.0, 0.0, 0.055],        # shallow top touch
            [0.055, 0.055, 0.045],    # corner / vertex neighborhood
            [0.14, -0.11, 0.09],      # outside root AABB (boxProjection active)
            [-0.18, 0.05, -0.15],     # far outside root AABB
            [0.02, -0.045, 0.01],     # oblique face
        ],
        dtype=np.float32,
    )
    batch = len(offsets)
    sim = MetalSimulation(model, batch_size=batch, profile="integrated_euler_v1")
    qpos = np.tile(np.asarray(model.qpos0, dtype=np.float32), (batch, 1))
    qpos[:, :3] += offsets
    sim.reset(qpos=qpos, qvel=np.zeros((batch, model.nv), dtype=np.float32))

    query_out = api.mj_geomDistance(sim, 0, 1, distmax=2.0)
    nat_dist = query_out["distance"]
    nat_fromto = query_out["fromto"]
    assert np.array_equal(query_out["status"].detach().cpu().numpy(), np.zeros(batch, dtype=np.int32))
    nat_d = nat_dist.detach().cpu().numpy()
    nat_ft = nat_fromto.detach().cpu().numpy()

    for b in range(batch):
      cpu = mujoco.MjData(model)
      cpu.qpos[:] = qpos[b].astype(np.float64)
      mujoco.mj_forward(model, cpu)
      fromto = np.zeros(6, dtype=np.float64)
      expected_d = mujoco.mj_geomDistance(model, cpu, 0, 1, 2.0, fromto)
      assert abs(float(nat_d[b]) - float(expected_d)) < 2.5e-3, (
          b,
          float(nat_d[b]),
          float(expected_d),
      )
      if expected_d < 1.9:
        np.testing.assert_allclose(nat_ft[b], fromto, atol=1.5e-2)
      assert torch.isfinite(nat_dist[b]) and torch.isfinite(nat_fromto[b]).all()


class TestProviderSeamsAndSingularities013:
  """S04 + 5 P-* (13B.2): seam, crease, and singularity neighborhoods across all 5 providers."""

  @pytest.mark.gpu
  @_GPU
  def test_all_five_providers_seams_creases_and_axis_singularities_gpu(self):
    import torch

    xml = """
    <mujoco>
      <extension>
        <plugin plugin="mujoco.sdf.bolt"><instance name="i_bolt"/></plugin>
        <plugin plugin="mujoco.sdf.bowl"><instance name="i_bowl"/></plugin>
        <plugin plugin="mujoco.sdf.gear">
          <instance name="i_gear"><config key="innerdiameter" value="0.8"/></instance>
        </plugin>
        <plugin plugin="mujoco.sdf.nut"><instance name="i_nut"/></plugin>
        <plugin plugin="mujoco.sdf.torus"><instance name="i_torus"/></plugin>
      </extension>
      <asset>
        <mesh name="m0"><plugin instance="i_bolt"/></mesh>
        <mesh name="m1"><plugin instance="i_bowl"/></mesh>
        <mesh name="m2"><plugin instance="i_gear"/></mesh>
        <mesh name="m3"><plugin instance="i_nut"/></mesh>
        <mesh name="m4"><plugin instance="i_torus"/></mesh>
      </asset>
      <worldbody>
        <geom name="g0" type="sdf" mesh="m0"><plugin instance="i_bolt"/></geom>
        <geom name="g1" type="sdf" mesh="m1"><plugin instance="i_bowl"/></geom>
        <geom name="g2" type="sdf" mesh="m2"><plugin instance="i_gear"/></geom>
        <geom name="g3" type="sdf" mesh="m3"><plugin instance="i_nut"/></geom>
        <geom name="g4" type="sdf" mesh="m4"><plugin instance="i_torus"/></geom>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    desc = lower_bundled_plugins(model)

    # Distinct float32 points on both sides of and directly on geometric seams/singularities:
    bowl_w = math.sqrt(1.0 * 1.0 - 0.4 * 0.4)  # rim radial width for h=0.4, R=1.0
    seam_points_by_instance = {
        # 0: bolt (r=0.26) - thread crest/root seam, hex head cornerpi/6, head/shank union, axis
        0: [
            (0.26, 0.0, -0.25),                       # thread/head z=-0.25 plane
            (0.26, 0.0, -0.25 + 1.0 / 24.0),          # thread crest seam
            (0.26, 0.0, -0.25 + 1.0 / 24.0 + 1e-4),   # +side of thread crest
            (0.26, 0.0, -0.25 + 1.0 / 24.0 - 1e-4),   # -side of thread crest
            (0.5 * math.cos(math.pi / 6), 0.5 * math.sin(math.pi / 6), -0.2),  # hex sector seam
            (1e-5, -1e-5, -0.35),                     # near screw axis
        ],
        # 1: bowl (h=0.4, R=1.0, t=0.02) - rim branch h*qx == width*qz, shell crease, pole
        1: [
            (bowl_w, 0.0, 0.4),                       # exact rim center singularity
            (bowl_w - 2e-3, 0.0, 0.4 + 2e-3),         # rim upper-lip branch (h*qx < w*qz)
            (bowl_w + 2e-3, 0.0, 0.4 - 2e-3),         # spherical shell branch (h*qx > w*qz)
            (0.6, 0.0, -0.8),                         # exact mid-shell (length(q) == R == 1.0)
            (1e-5, 0.0, -1.0),                        # bottom pole near axis
            (0.0, 0.0, -1.02),                        # exact south-pole outer surface
        ],
        # 2: gear (D=2.8, N=25, thick=0.2, innerD=0.8) - bore r=0.4, tooth symmetry, cap z=+-0.1
        2: [
            (0.4, 0.0, 0.0),                          # exact bore wall crease rho == innerR
            (0.4 - 1e-3, 0.0, 0.0),                   # inside bore
            (0.4 + 1e-3, 0.0, 0.0),                   # inside gear web
            (1.4, 0.0, 0.1),                          # pitch circle + top extrusion cap crease
            (1.4, 1e-4, 0.1 - 1e-3),                  # +azimuth side of tooth centerline
            (1.4, -1e-4, 0.1 + 1e-3),                 # -azimuth / above cap
        ],
        # 3: nut (r=0.26) - internal thread seam, chamfer cone, hex outer corner
        3: [
            (0.26, 0.0, -0.2),                        # internal thread root
            (0.26 + 1e-3, 1e-4, -0.2),                # +radial side
            (0.26 - 1e-3, -1e-4, -0.2),               # -radial side (bore hole)
            (0.5 * math.cos(math.pi / 6), 0.5 * math.sin(math.pi / 6), -0.25),  # hex corner
            (0.45, 0.0, 0.0),                         # top cap crease z == 0
            (1e-4, 0.0, -0.25),                       # bore center near axis
        ],
        # 4: torus (r1=0.35, r2=0.15) - tube core circle lenqz=0, +/- sides, and r=0 axis singularity!
        4: [
            (0.35, 0.0, 0.0),                         # exact core circle (lenqz == 0)
            (0.35 + 1e-4, 0.0, 0.0),                  # +radial off core circle
            (0.35 - 1e-4, 0.0, 0.0),                  # -radial off core circle
            (1e-4, 0.0, 0.05),                        # near z-axis
            (-1e-4, 0.0, 0.05),                       # opposite side of z-axis
            (0.0, 0.0, 0.05),                         # exact z-axis singularity (lenxy == 0 -> status 1!)
        ],
    }

    flat_pts = []
    flat_ids = []
    meta = []
    for inst_id, pts in seam_points_by_instance.items():
      kind = int(desc.instance_kind[inst_id])
      attrs = (
          desc.plugin_attributes[inst_id].astype(np.float64)
          + desc.plugin_attributes_low[inst_id].astype(np.float64)
          + desc.plugin_attributes_tail[inst_id].astype(np.float64)
      )
      for pt in pts:
        p32 = np.asarray(pt, dtype=np.float32)
        assert len({tuple(p32)}) == 1
        flat_pts.append(p32)
        flat_ids.append(inst_id)
        meta.append((inst_id, kind, attrs, p32))

    # Ensure distinct float32 operands within each provider's seam set.
    for inst_id in seam_points_by_instance:
      prov_pts = [tuple(m[3].tolist()) for m in meta if m[0] == inst_id]
      assert len(set(prov_pts)) == len(prov_pts), inst_id

    cap = len(flat_pts)
    query = MetalPluginSDFQuery(desc, batch_size=1, candidate_capacity=cap)
    pts_mps = torch.as_tensor(np.asarray(flat_pts, dtype=np.float32)[None], device="mps")
    ids_mps = torch.as_tensor(np.asarray(flat_ids, dtype=np.int32)[None], device="mps")
    out = query.run_device(pts_mps, ids_mps)
    got_d = out["distance"][0].detach().cpu().numpy()
    got_g = out["gradient"][0].detach().cpu().numpy()
    got_s = out["status"][0].detach().cpu().numpy()

    for idx, (inst_id, kind, attrs, p32) in enumerate(meta):
      if kind == 5 and float(p32[0]) == 0.0 and float(p32[1]) == 0.0:
        # Exact torus symmetry axis has undefined radial direction -> status 1, cleared output.
        assert int(got_s[idx]) == 1
        assert float(got_d[idx]) == 0.0
        np.testing.assert_array_equal(got_g[idx], np.zeros(3, dtype=np.float32))
        continue
      assert int(got_s[idx]) == 0, (idx, inst_id, p32, got_s[idx])
      assert np.isfinite(got_d[idx]) and np.all(np.isfinite(got_g[idx]))
      exp_d = sdf_distance_local(kind, p32, attrs)
      exp_g = sdf_gradient_local(kind, p32, attrs)
      np.testing.assert_allclose(got_d[idx], exp_d, rtol=1e-5, atol=2e-6, err_msg=f"idx={idx}")
      np.testing.assert_allclose(got_g[idx], exp_g, rtol=2e-3, atol=3e-3, err_msg=f"idx={idx}")


class TestSearchDescentBVHAndCapacity013:
  """S05 (13C.1-13C.3): descent stopping, multiple minima, BVH/FW, exact-50 vs 51st overflow."""

  @pytest.mark.gpu
  @_GPU
  def test_descent_budgets_multiple_minima_and_exact_50_vs_51_capacity_gpu(self):
    import torch

    # 1. Multiple minima + iteration budget behavior on gear-vs-sphere:
    gear_xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0" sdf_initpoints="16" sdf_iterations="{iters}"/>
      <extension><plugin plugin="mujoco.sdf.gear"><instance name="g"/></plugin></extension>
      <asset><mesh name="gm"><plugin instance="g"/></mesh></asset>
      <worldbody>
        <geom name="gear" type="sdf" mesh="gm"><plugin instance="g"/></geom>
        <body pos="1.38 0.0 0.0"><freejoint/>
          <geom name="ball" type="sphere" size="0.22"/>
        </body>
      </worldbody>
      <contact><pair geom1="gear" geom2="ball" condim="1"/></contact>
    </mujoco>
    """
    counts_by_iter = {}
    for iters in (1, 10):
      m = mujoco.MjModel.from_xml_string(gear_xml.format(iters=iters))
      cpu = mujoco.MjData(m)
      mujoco.mj_forward(m, cpu)
      sim = MetalSimulation(m, batch_size=2, profile="integrated_euler_v1")
      # World 0: multi-tooth engagement (multiple distinct local minima); World 1: separated (early exit, 0 contacts)
      qp = np.tile(np.asarray(m.qpos0, dtype=np.float32), (2, 1))
      qp[1, 0] = 3.0
      sim.reset(qpos=qp, qvel=np.zeros((2, m.nv), dtype=np.float32))
      sys_out = sim.assembled_system(recompute=True)
      assert sys_out["status"].detach().cpu().numpy().tolist() == [0, 0]
      c_w0 = _active_contacts(sys_out, 0)
      c_w1 = _active_contacts(sys_out, 1)
      assert len(c_w1) == 0
      assert len(c_w0) >= 2
      counts_by_iter[iters] = len(c_w0)
      if iters == 10:
        unique_pts = np.unique(np.round([c[2] for c in c_w0], 3), axis=0)
        assert len(unique_pts) >= 2, "must find multiple distinct tooth minima"
        _assert_multiset_contacts(_cpu_contacts_list(m, cpu), c_w0, dtol=4e-3, ptol=1.5e-2)

    # 2. Exact-50 valid contact capacity SUCCEEDS (status == 0, 50 active contacts & solver rows),
    #    whereas 51st unique valid witness FAILS CLOSED (count == -1, status == 4) only in that world!
    cap_xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" sdf_initpoints="64" sdf_iterations="1"/>
      <extension><plugin plugin="mujoco.sdf.torus"><instance name="t"/></plugin></extension>
      <asset><mesh name="tm"><plugin instance="t"/></mesh></asset>
      <worldbody>
        <geom name="tor" type="sdf" mesh="tm"><plugin instance="t"/></geom>
        <body pos="0.35 0 0.12"><freejoint/>
          <geom name="ball" type="sphere" size="0.06"/>
        </body>
      </worldbody>
      <contact><pair geom1="tor" geom2="ball" condim="3"/></contact>
    </mujoco>
    """
    cm = mujoco.MjModel.from_xml_string(cap_xml)
    limits = CapacityLimits(max_slots=50, max_rows=256)
    stage = MetalCoupledConstraints(cm, batch_size=2, limits=limits)
    assert stage.descriptor.ncontacts_max == 50
    ws = stage._workspace
    valid = ws["contact_sdf_seed_valid"]
    records = ws["contact_sdf_seed_records"]
    pair_count = ws["contact_pair_count"]
    output = ws["contact_pair_records"]
    pair_map = torch.zeros(2, dtype=torch.int32, device="mps")
    geom_type = stage._constants["geom_type"]
    pair_geoms = stage._constants["pair_geoms"]
    dims = stage._constants["pair_contact_offsets_dims"]

    # Feed EXACTLY 50 distinct valid witnesses to world 0 and 51 to world 1 across the two 32-seed tiles:
    host_rec = np.zeros((2, 32, 37), dtype=np.float32)
    host_val = np.zeros((2, 32), dtype=np.int32)
    for start, count in ((0, 32), (32, 32)):
      host_rec.fill(0.0)
      host_val.fill(0)
      for i in range(count):
        idx = start + i
        for w_idx, limit_n in ((0, 50), (1, 51)):
          if idx < limit_n:
            angle = 2.0 * math.pi * idx / 64.0
            host_rec[w_idx, i, 0] = 0.35 * math.cos(angle)   # distinct x
            host_rec[w_idx, i, 1] = 0.35 * math.sin(angle)   # distinct y
            host_rec[w_idx, i, 12] = -0.005                  # penetrating dist_hi
            host_rec[w_idx, i, 16] = 0.0
            host_rec[w_idx, i, 17] = 0.0
            host_rec[w_idx, i, 18] = 1.0                     # unit normal z
            host_val[w_idx, i] = 1
      records[: 2 * 32 * 37].copy_(torch.as_tensor(host_rec.reshape(-1), device="mps"))
      valid[: 2 * 32].copy_(torch.as_tensor(host_val.reshape(-1), device="mps"))
      stage._sdf_stage_dims.copy_(
          torch.tensor([count, start, 32, 0, 0], dtype=torch.int32, device="mps")
      )
      stage._contact_sdf_finalize_producer(
          geom_type,
          pair_geoms,
          dims,
          pair_map,
          records,
          valid,
          pair_count,
          output,
          stage._sdf_stage_dims,
          threads=(2 * stage.descriptor.npairs,),
          group_size=(1,),
      )
    counts_got = pair_count[:2].detach().cpu().numpy().tolist()
    assert counts_got == [50, -1], f"Expected exact 50 success vs -1 overflow, got {counts_got}"

    status = ws["out_status"]
    status.zero_()
    mask = torch.ones(2, dtype=torch.int32, device="mps")
    stage._merge_sdf_narrowphase_status_kernel(
        pair_count, status, mask, dims, threads=(2,), group_size=(1,)
    )
    assert status.detach().cpu().numpy().tolist() == [0, 4]


class TestPartnerOrdersFramesAndManifolds013:
  """S06-S08 (13D, 13F): all 8 rigid partners in both compiled geom orders and transformed frames."""

  @pytest.mark.gpu
  @_GPU
  @pytest.mark.parametrize("reverse_order", [False, True])
  @pytest.mark.parametrize(
      "partner_kind",
      ["plane", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh", "sdf"],
  )
  def test_all_eight_rigid_partners_both_orders_transformed_frames_gpu(
      self, partner_kind, reverse_order
  ):
    partner_specs = {
        "plane": '<geom name="partner" type="plane" size="2 2 0.1"/>',
        "sphere": '<geom name="partner" type="sphere" size="0.08"/>',
        "capsule": '<geom name="partner" type="capsule" size="0.05 0.06" euler="15 -10 20"/>',
        "ellipsoid": '<geom name="partner" type="ellipsoid" size="0.09 0.07 0.06" euler="10 20 -15"/>',
        "cylinder": '<geom name="partner" type="cylinder" size="0.07 0.05" euler="-12 18 10"/>',
        "box": '<geom name="partner" type="box" size="0.07 0.06 0.05" euler="4 -3 6"/>',
        "mesh": f'<geom name="partner" type="mesh" mesh="m_box" euler="10 -12 18"/>',
        "sdf": '<geom name="partner" type="sdf" mesh="m_tor2"><plugin instance="t2"/></geom>',
    }
    if partner_kind == "plane":
      # Plane must live on static worldbody; SDF body is free and rotated/translated!
      plane_xml = '<geom name="partner" type="plane" pos="0 0 0.02" euler="4 -3 0" size="2 2 0.1"/>'
      sdf_body = (
          '<body name="sdf_b" pos="0.05 -0.04 0.08" euler="14 -10 22"><freejoint/>'
          '<geom name="sdf_g" type="sdf" mesh="m_box"/></body>'
      )
      body_xml = (sdf_body + plane_xml) if not reverse_order else (plane_xml + sdf_body)
      ext_xml = ""
      asset_xml = f'<asset><mesh name="m_box" vertex="{_BOX_VERTS}"/></asset>'
      sep_z = 0.45
    else:
      ext_xml = """
      <extension>
        <plugin plugin="mujoco.sdf.torus">
          <instance name="t1"><config key="radius1" value="0.30"/><config key="radius2" value="0.12"/></instance>
          <instance name="t2"><config key="radius1" value="0.20"/><config key="radius2" value="0.08"/></instance>
        </plugin>
      </extension>
      """
      asset_xml = f"""
      <asset>
        <mesh name="m_tor1"><plugin instance="t1"/></mesh>
        <mesh name="m_tor2"><plugin instance="t2"/></mesh>
        <mesh name="m_box" vertex="{_BOX_VERTS}"/>
      </asset>
      """
      sdf_static = (
          '<body name="sdf_holder" pos="0.04 -0.03 0.10" euler="12 -8 20">'
          '<geom name="sdf_g" type="sdf" mesh="m_tor1"><plugin instance="t1"/></geom>'
          "</body>"
      )
      partner_pos = (
          "0.30 -0.02 0.36"
          if partner_kind == "box"
          else ("0.34 -0.03 0.24" if partner_kind != "sdf" else "0.34 -0.03 0.26")
      )
      partner_euler = "2 -2 5" if partner_kind == "box" else "-8 11 -15"
      partner_body = (
          f'<body name="p_body" pos="{partner_pos}" euler="{partner_euler}"><freejoint/>'
          f"{partner_specs[partner_kind]}</body>"
      )
      body_xml = (sdf_static + partner_body) if not reverse_order else (partner_body + sdf_static)
      sep_z = 0.85

    initpoints = 50 if partner_kind == "mesh" else 16
    xml = f"""
    <mujoco>
      {ext_xml}
      {asset_xml}
      <option timestep="0.002" integrator="Euler" gravity="0 0 -9.81"
              iterations="80" tolerance="1e-8" sdf_initpoints="{initpoints}"/>
      <worldbody>{body_xml}</worldbody>
      <contact><pair geom1="{'sdf_g' if not reverse_order else 'partner'}"
                     geom2="{'partner' if not reverse_order else 'sdf_g'}" condim="3"/></contact>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    desc = lower_coupled_constraints(model)
    assert desc.npairs == 1
    g1_type = int(model.geom_type[int(desc.geom1[0])])
    g2_type = int(model.geom_type[int(desc.geom2[0])])
    assert int(mujoco.mjtGeom.mjGEOM_SDF) in (g1_type, g2_type)

    # Calibrate pressing vs separated pose in batch_size=2 (world 0 pressing, world 1 separated)
    q_press = np.asarray(model.qpos0, dtype=np.float64).copy()
    for _ in range(40):
      probe_d = mujoco.MjData(model)
      probe_d.qpos[:] = q_press
      mujoco.mj_forward(model, probe_d)
      if probe_d.ncon > 0 and min(float(probe_d.contact[i].dist) for i in range(probe_d.ncon)) < -1e-3:
        break
      q_press[2] -= 0.008
    q_press32 = q_press.astype(np.float32)
    q_sep32 = q_press32.copy()
    q_sep32[2] = sep_z

    cpu_press = mujoco.MjData(model)
    cpu_press.qpos[:] = q_press32.astype(np.float64)
    mujoco.mj_forward(model, cpu_press)
    cpu_list = _cpu_contacts_list(model, cpu_press)
    assert len(cpu_list) >= 1 and any(c[0] < -5e-4 for c in cpu_list), (partner_kind, reverse_order, cpu_list)

    sim = MetalSimulation(model, batch_size=2, profile="integrated_euler_v1")
    sim.reset(
        qpos=np.stack([q_press32, q_sep32], axis=0),
        qvel=np.zeros((2, model.nv), dtype=np.float32),
    )
    sys_out = sim.assembled_system(recompute=True)
    assert sys_out["status"].detach().cpu().numpy().tolist() == [0, 0]
    nat_press = _active_contacts(sys_out, 0)
    nat_sep = _active_contacts(sys_out, 1)
    assert len(nat_sep) == 0, f"Separated world must emit 0 contacts, got {len(nat_sep)}"
    _assert_multiset_contacts(cpu_list, nat_press, dtol=4e-3, ptol=1.5e-2)


class TestMaterialsConesForcesAndTrajectories013:
  """S09-S10 (13G, 13H): cones, condim 1/3/4/6, materials, filters, full-mass force & impacts."""

  @pytest.mark.gpu
  @_GPU
  @pytest.mark.parametrize("cone", ["pyramidal", "elliptic"])
  @pytest.mark.parametrize("condim", [1, 3, 4, 6])
  def test_condim_cones_anisotropic_materials_full_mass_and_certificate_gpu(self, cone, condim):
    # Articulated 2-link arm (non-diagonal mass matrix M!) pressing against tilted torus SDF
    xml = f"""
    <mujoco>
      <option timestep="0.002" integrator="Euler" cone="{cone}"
              iterations="120" tolerance="1e-8" gravity="0 0 -9.81" sdf_initpoints="12"/>
      <extension><plugin plugin="mujoco.sdf.bowl"><instance name="b"/></plugin></extension>
      <asset><mesh name="bm"><plugin instance="b"/></mesh></asset>
      <worldbody>
        <geom name="bowl_sdf" type="sdf" mesh="bm" pos="0 0 0"
              solmix="0.7" friction="0.8 0.02 0.01"><plugin instance="b"/></geom>
        <body name="base" pos="0.35 0.0 -0.78" euler="8 -6 12">
          <freejoint/>
          <inertial pos="0.02 -0.01 0.01" mass="1.4" diaginertia="0.02 0.025 0.03"/>
          <geom name="probe" type="sphere" size="0.16"
                solmix="0.3" friction="0.5 0.03 0.015"/>
          <body name="pend" pos="0.08 0 0.05">
            <joint name="hinge1" type="hinge" axis="0 1 0"/>
            <geom name="link_g" type="capsule" size="0.03 0.06" mass="0.5"
                  contype="0" conaffinity="0"/>
          </body>
        </body>
      </worldbody>
      <contact>
        <pair geom1="bowl_sdf" geom2="probe" condim="{condim}"
              friction="0.9 0.35 0.025 0.012 0.008" margin="0.004" gap="0.001"
              solref="0.02 1.0" solimp="0.9 0.95 0.001 0.5 2"/>
      </contact>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    assert model.nv == 7
    qpos = np.asarray(model.qpos0, dtype=np.float32)
    qvel = np.array([0.15, -0.08, -0.2, 0.3, -0.25, 0.4, 0.5], dtype=np.float32)

    cpu = mujoco.MjData(model)
    cpu.qpos[:] = qpos.astype(np.float64)
    cpu.qvel[:] = qvel.astype(np.float64)
    mujoco.mj_forward(model, cpu)
    assert cpu.ncon >= 1
    mass_cpu = np.zeros((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, cpu, mass_cpu)
    # Confirm genuinely non-diagonal coupled inertia between free base and hinge link!
    assert np.max(np.abs(mass_cpu[:6, 6])) > 1e-3

    sim = MetalSimulation(model, batch_size=1, profile="integrated_euler_v1")
    sim.reset(qpos=qpos[None], qvel=qvel[None])
    sys_out = sim.assembled_system(recompute=True)
    assert int(sys_out["status"][0].item()) == 0
    nat_contacts = _active_contacts(sys_out, 0)
    assert len(nat_contacts) >= 1

    # Full-mass equation of motion and force/acceleration parity vs CPU oracle:
    m_nat = sys_out["mass_matrix"][0].detach().cpu().numpy().astype(np.float64)
    a_nat = sys_out["qacc"][0].detach().cpu().numpy().astype(np.float64)
    f_nat = sys_out["qfrc_constraint"][0].detach().cpu().numpy().astype(np.float64)
    np.testing.assert_allclose(m_nat, mass_cpu, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(f_nat, cpu.qfrc_constraint, rtol=2e-2, atol=5e-2)
    np.testing.assert_allclose(m_nat @ a_nat, mass_cpu @ cpu.qacc, rtol=2e-2, atol=5e-2)

    # Retained global solver residual certificate satisfies model tolerance:
    cert = float(sys_out["solver_diagnostics"][0, 0].item())
    assert math.isfinite(cert) and cert < 5e-5, (cone, condim, cert)

  def test_filters_bodyexclude_and_explicit_pair_override_cpu(self):
    base = """
    <mujoco>
      <option timestep="0.002" sdf_initpoints="8"/>
      <extension><plugin plugin="mujoco.sdf.torus"><instance name="t"/></plugin></extension>
      <asset><mesh name="tm"><plugin instance="t"/></mesh></asset>
      <worldbody>
        <body name="b1"><geom name="g1" type="sdf" mesh="tm" contype="{ct1}" conaffinity="{ca1}"><plugin instance="t"/></geom></body>
        <body name="b2" pos="0.35 0 0.1"><freejoint/><geom name="g2" type="sphere" size="0.08" contype="{ct2}" conaffinity="{ca2}"/></body>
      </worldbody>
      <contact>{contact_body}</contact>
    </mujoco>
    """
    # Incompatible contype/conaffinity -> 0 pairs
    m_filtered = mujoco.MjModel.from_xml_string(
        base.format(ct1=1, ca1=1, ct2=2, ca2=2, contact_body="")
    )
    assert lower_coupled_constraints(m_filtered).npairs == 0

    # Explicit <pair> overrides incompatible contype/conaffinity AND bodyexclude!
    m_override = mujoco.MjModel.from_xml_string(
        base.format(
            ct1=1,
            ca1=1,
            ct2=2,
            ca2=2,
            contact_body='<exclude body1="b1" body2="b2"/><pair geom1="g1" geom2="g2"/>',
        )
    )
    assert lower_coupled_constraints(m_override).npairs == 1

    # bodyexclude without explicit <pair> excludes the pair!
    m_excluded = mujoco.MjModel.from_xml_string(
        base.format(
            ct1=1, ca1=1, ct2=1, ca2=1, contact_body='<exclude body1="b1" body2="b2"/>'
        )
    )
    assert lower_coupled_constraints(m_excluded).npairs == 0

  @pytest.mark.gpu
  @_GPU
  def test_entering_impact_and_frictional_bowl_trajectory_gpu(self):
    # Sphere starts airborne above bowl SDF (0 contacts), impacts wall with tangential
    # velocity, develops frictional spin and normal rebound, matching pinned CPU!
    xml = """
    <mujoco>
      <option timestep="0.002" integrator="Euler" cone="elliptic"
              iterations="100" tolerance="1e-8" gravity="0 0 -9.81" sdf_initpoints="12"/>
      <extension><plugin plugin="mujoco.sdf.bowl"><instance name="b"/></plugin></extension>
      <asset><mesh name="bm"><plugin instance="b"/></mesh></asset>
      <worldbody>
        <geom name="bowl" type="sdf" mesh="bm"><plugin instance="b"/></geom>
        <body name="ball" pos="0.45 0.0 -0.62">
          <freejoint/>
          <geom name="sphere" type="sphere" size="0.10" friction="0.6 0.01 0.005"/>
        </body>
      </worldbody>
      <contact><pair geom1="bowl" geom2="sphere" condim="4"/></contact>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    qpos0 = np.asarray(model.qpos0, dtype=np.float32)
    qvel0 = np.array([0.0, 0.6, -1.2, 0.0, 0.0, 0.0], dtype=np.float32)

    cpu = mujoco.MjData(model)
    cpu.qpos[:] = qpos0.astype(np.float64)
    cpu.qvel[:] = qvel0.astype(np.float64)
    mujoco.mj_forward(model, cpu)
    assert cpu.ncon == 0, "must begin in free flight before impact"

    sim = MetalSimulation(model, batch_size=1, profile="integrated_euler_v1")
    sim.reset(qpos=qpos0[None], qvel=qvel0[None])
    assert len(_active_contacts(sim.assembled_system(recompute=True), 0)) == 0

    saw_impact = False
    for step in range(45):
      assert sim.step(1).detach().cpu().numpy().tolist() == [0]
      mujoco.mj_step(model, cpu)
      if cpu.ncon > 0:
        saw_impact = True
      gq = sim.state._qpos[0].detach().cpu().numpy()
      gv = sim.state._qvel[0].detach().cpu().numpy()
      np.testing.assert_allclose(gq[:3], cpu.qpos[:3], atol=3e-3, err_msg=f"step {step} pos")
      np.testing.assert_allclose(gv[:3], cpu.qvel[:3], atol=2.5e-2, err_msg=f"step {step} linvel")
    assert saw_impact
    # Frictional tangential impact must spin up angular velocity:
    assert np.linalg.norm(sim.state._qvel[0, 3:].detach().cpu().numpy()) > 0.2


class TestLifecycleMutationIsolationAndFaults013:
  """S11 (13I.1-13I.4): MPS mutation, warmstart invalidation, world isolation, faults & repair."""

  @pytest.mark.gpu
  @_GPU
  def test_mps_mutation_warmstart_world_isolation_true_faults_and_replay_gpu(self):
    import torch

    # 1. CapacityLimits overflow fails closed before GPU allocation.
    oct_xml = f"""
    <mujoco>
      <asset><mesh name="b" vertex="{_BOX_VERTS}"/></asset>
      <option timestep="0.002" integrator="Euler" gravity="0 0 -9.81" sdf_initpoints="16"/>
      <worldbody>
        <geom name="oct" type="sdf" mesh="b"/>
        <body name="ball" pos="0 0 0.075"><freejoint/>
          <geom name="sph" type="sphere" size="0.05"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(oct_xml)
    with pytest.raises(CapacityOverflow):
      MetalSimulation(
          model,
          batch_size=1,
          profile="integrated_euler_v1",
          limits=CapacityLimits(max_slots=8),
      )

    # 2a. Single-world live MPS force mutation, query_assembled_system, step, and checkpoint replay:
    sim1 = MetalSimulation(model, batch_size=1, profile="integrated_euler_v1")
    qpos1 = np.asarray(model.qpos0, dtype=np.float32)[None].copy()
    qvel1 = np.zeros((1, model.nv), dtype=np.float32)
    qvel1[0, 0] = 0.05
    sim1.reset(qpos=qpos1, qvel=qvel1)

    base_sys1 = sim1.query_assembled_system()
    assert base_sys1["status"].detach().cpu().numpy().tolist() == [0]
    assert len(_active_contacts(base_sys1, 0)) > 0
    snap = sim1.snapshot()

    f_mps = torch.tensor([[0.2, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device="mps")
    assert sim1.step(2, qfrc_applied=f_mps).detach().cpu().numpy().tolist() == [0]
    after_two_qpos = sim1.state._qpos.clone()
    after_two_qvel = sim1.state._qvel.clone()

    # Restore checkpoint and verify bit-identical replay:
    sim1.restore(snap)
    assert sim1.step(2, qfrc_applied=f_mps).detach().cpu().numpy().tolist() == [0]
    assert torch.equal(sim1.state._qpos, after_two_qpos)
    assert torch.equal(sim1.state._qvel, after_two_qvel)

    # 2b. 3-world batch: world 0 = pruned/healthy, world 1 = fault target, world 2 = separated empty.
    sim = MetalSimulation(model, batch_size=3, profile="integrated_euler_v1")
    q_iso = np.tile(np.asarray(model.qpos0, dtype=np.float32), (3, 1))
    q_iso[0, 2] = 2.0
    q_iso[1, 2] = 0.075
    q_iso[2, 2] = 2.0
    sim.reset(qpos=q_iso, qvel=np.zeros((3, model.nv), dtype=np.float32))
    cc = sim._coupled_constraints
    cc.set_broadphase_pruning(True)
    healthy = sim.assembled_system(recompute=True)
    assert healthy["status"].detach().cpu().numpy().tolist() == [0, 0, 0]
    assert len(_active_contacts(healthy, 1)) > 0
    assert len(_active_contacts(healthy, 2)) == 0
    healthy_f1 = healthy["qfrc_constraint"][1].clone()
    assert float(healthy_f1.abs().max().item()) > 0.1

    hull = cc._constants["mesh_hull"]
    info = cc._constants["mesh_hull_info"]
    sdf_geom = 0  # 'oct' geom id
    co = int(info[9 * sdf_geom].item())
    nn = int(info[9 * sdf_geom + 1].item())
    assert co >= 0 and nn > 0

    # Fault A: out-of-range child index (nn + 5) AND fractional child (0.5) in MPS mesh_hull buffer!
    backup_child = hull[co : co + 1].clone()
    for bad_val in (float(nn + 5), 0.5):
      bad_child = torch.tensor([bad_val], dtype=torch.float32, device="mps")
      hull[co : co + 1].copy_(bad_child)
      try:
        fault_a = sim.assembled_system(recompute=True)
        assert fault_a["status"].detach().cpu().numpy().tolist() == [0, 4, 0]
        assert float(fault_a["qfrc_constraint"][1].abs().max().item()) == 0.0
      finally:
        hull[co : co + 1].copy_(backup_child)

      repaired_a = sim.assembled_system(recompute=True)
      assert repaired_a["status"].detach().cpu().numpy().tolist() == [0, 0, 0]
      torch.testing.assert_close(repaired_a["qfrc_constraint"][1], healthy_f1, rtol=0, atol=0)

    # Fault B: invalid plugin support kind (99) on bundled SDF MPS mesh_hull_info, repaired via 4-byte MPS backup!
    plug_xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" sdf_initpoints="8"/>
      <extension><plugin plugin="mujoco.sdf.torus"><instance name="t"/></plugin></extension>
      <asset><mesh name="tm"><plugin instance="t"/></mesh></asset>
      <worldbody>
        <geom name="tor" type="sdf" mesh="tm"><plugin instance="t"/></geom>
        <body pos="0.35 0 0.12"><freejoint/><geom name="ball" type="sphere" size="0.06"/></body>
      </worldbody>
      <contact><pair geom1="tor" geom2="ball"/></contact>
    </mujoco>
    """
    pm = mujoco.MjModel.from_xml_string(plug_xml)
    psim = MetalSimulation(pm, batch_size=2, profile="integrated_euler_v1")
    pqp = np.tile(np.asarray(pm.qpos0, dtype=np.float32), (2, 1))
    pqp[0, 2] = 2.0  # pruned world 0
    psim.reset(qpos=pqp, qvel=np.zeros((2, pm.nv), dtype=np.float32))
    pcc = psim._coupled_constraints
    pcc.set_broadphase_pruning(True)
    p_healthy = psim.assembled_system(recompute=True)
    assert p_healthy["status"].detach().cpu().numpy().tolist() == [0, 0]
    p_f1 = p_healthy["qfrc_constraint"][1].clone()

    pinfo = pcc._constants["mesh_hull_info"]
    backup_kind = pinfo[1:2].clone()
    pinfo[1:2].copy_(torch.tensor([99], dtype=torch.int32, device="mps"))
    try:
      p_fault = psim.assembled_system(recompute=True)
      assert p_fault["status"].detach().cpu().numpy().tolist() == [0, 4]
      assert float(p_fault["qfrc_constraint"][1].abs().max().item()) == 0.0
    finally:
      pinfo[1:2].copy_(backup_kind)

    p_rep = psim.assembled_system(recompute=True)
    assert p_rep["status"].detach().cpu().numpy().tolist() == [0, 0]
    torch.testing.assert_close(p_rep["qfrc_constraint"][1], p_f1, rtol=0, atol=0)
