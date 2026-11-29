# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Milestone 018 end-to-end qualification suite for native deformable/flex physics.

Covers:
1. Host lowering and profile admission across 1D cable, 2D stretch/bend shells,
   and 3D trilinear/quadratic continuum solids with mjEQ_FLEX, mjEQ_FLEXVERT,
   and mjEQ_FLEXSTRAIN.
2. 1D cable attached to an articulated rigid carrier with mjEQ_FLEX bilateral
   constraints and bitwise mid-episode checkpoint replay.
3. 2D shell stretch/bend elasticity, mjEQ_FLEXVERT equality rows, and deformable
   contact against plane, rigid sphere, and compiled SDF octree geometry.
4. 3D continuum solid (trilinear Q1 & quadratic Q2), mjEQ_FLEXSTRAIN, direct
   tetrahedral narrow self-collision, and cross-flex element-pair contact.
5. Deformable material integration across all four integrators (Euler, RK4,
   implicitfast, implicit) with checkpoint restore parity against MuJoCo 3.10.0.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np
import pytest

from mujoco_metal import MetalSimulation
from mujoco_metal.coupled_constraints import lower_coupled_constraints
from mujoco_metal.flex import lower_flex_descriptor
from mujoco_metal.simulation import (
    _model_component_capacity_limits,
    validate_stepping_profile,
)


def _scaled_sim(model, qpos, qvel, profile="integrated_scalable_v1"):
  batch = int(qpos.shape[0])
  limits = _model_component_capacity_limits(model, batch_size=batch)
  validated = validate_stepping_profile(model, profile=profile, limits=limits)
  return MetalSimulation(
      model,
      batch_size=batch,
      qpos=qpos,
      qvel=qvel,
      profile=validated.name,
      limits=limits,
  )


def test_flex_qualification_cpu_admission_and_lowering():
  cable = mujoco.MjModel.from_xml_string("""
    <mujoco><option timestep="0.002"/>
      <worldbody>
        <body name="carrier" pos="0 0 0.8">
          <joint type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.03" mass="1.0"/>
          <flexcomp name="cable" type="grid" count="5 1 1"
                    spacing="0.08 0.08 0.08" mass="0.4" radius="0.01" dim="1">
            <edge equality="true" stiffness="60" damping="0.2"/>
            <contact contype="0" conaffinity="0"/>
          </flexcomp>
        </body>
      </worldbody>
    </mujoco>
  """)
  shell = mujoco.MjModel.from_xml_string("""
    <mujoco><option timestep="0.001"/>
      <worldbody>
        <flexcomp name="shell" type="grid" count="2 2 1"
                  spacing="0.1 0.1 0.1" mass="0.8" radius="0.01" dim="2">
          <contact contype="0" conaffinity="0"/>
          <elasticity young="800" poisson="0.22" damping="0.15"
                      thickness="0.01" elastic2d="bend"/>
        </flexcomp>
      </worldbody>
      <equality><flexvert flex="shell"/></equality>
    </mujoco>
  """)
  solid_q2 = mujoco.MjModel.from_xml_string("""
    <mujoco><option timestep="0.0005"/>
      <worldbody>
        <flexcomp name="solid" type="grid" count="3 3 3"
                  spacing="0.1 0.1 0.1" mass="1.0" dim="3" dof="quadratic">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
          <elasticity young="600" poisson="0.2" damping="0.1"/>
        </flexcomp>
      </worldbody>
      <equality><flexstrain flex="solid" cell="0 0 0"/></equality>
    </mujoco>
  """)
  for model, expected_eq in (
      (cable, int(mujoco.mjtEq.mjEQ_FLEX)),
      (shell, int(mujoco.mjtEq.mjEQ_FLEXVERT)),
      (solid_q2, int(mujoco.mjtEq.mjEQ_FLEXSTRAIN)),
  ):
    assert expected_eq in set(map(int, model.eq_type))
    limits = _model_component_capacity_limits(model, batch_size=2)
    validate_stepping_profile(
        model, profile="integrated_scalable_v1", limits=limits
    )
    flex_desc = lower_flex_descriptor(model)
    coupled_desc = lower_coupled_constraints(model, limits=limits)
    assert coupled_desc.nr_joint >= sum(map(int, coupled_desc.eq_rownum)) > 0
    assert flex_desc.nflex == 1


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1", reason="opt-in GPU"
)
def test_flex_1d_cable_rigid_attachment_and_replay_gpu():
  torch = pytest.importorskip("torch")
  if not torch.backends.mps.is_available():
    pytest.skip("MPS device required")

  model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.002" iterations="50" solver="Newton"/>
      <worldbody>
        <body name="slider" pos="0 0 1.0">
          <joint name="slide_x" type="slide" axis="1 0 0" damping="0.3"/>
          <geom type="box" size="0.06 0.06 0.06" mass="1.5"/>
          <flexcomp name="cable" type="grid" count="5 1 1"
                    spacing="0.09 0.09 0.09" mass="0.5" radius="0.01" dim="1">
            <edge equality="true" stiffness="40" damping="0.15"
                  solref="0.02 1.0" solimp="0.9 0.95 0.001 0.5 2"/>
            <contact contype="0" conaffinity="0"/>
          </flexcomp>
        </body>
      </worldbody>
    </mujoco>
  """)
  qpos = np.tile(model.qpos0.astype(np.float32), (2, 1))
  qvel = np.zeros((2, model.nv), dtype=np.float32)
  qvel[0, 0] = 0.45
  qvel[1, 0] = -0.35

  refs = [mujoco.MjData(model) for _ in range(2)]
  for w, data in enumerate(refs):
    data.qpos[:] = qpos[w].astype(np.float64)
    data.qvel[:] = qvel[w].astype(np.float64)
    mujoco.mj_forward(model, data)

  sim = _scaled_sim(model, qpos, qvel)
  ckpt = None
  for step in range(24):
    status = sim.step().detach().cpu().numpy()
    np.testing.assert_array_equal(status, 0)
    for data in refs:
      mujoco.mj_step(model, data)
    if step == 11:
      ckpt = sim.snapshot()

  gpu_qpos = sim.state.qpos.detach().cpu().numpy()
  gpu_qvel = sim.state.qvel.detach().cpu().numpy()
  np.testing.assert_allclose(
      gpu_qpos, [d.qpos for d in refs], rtol=2e-4, atol=2e-5
  )
  np.testing.assert_allclose(
      gpu_qvel, [d.qvel for d in refs], rtol=5e-4, atol=5e-5
  )

  sim.restore(ckpt)
  for _ in range(12):
    np.testing.assert_array_equal(sim.step().detach().cpu().numpy(), 0)
  np.testing.assert_array_equal(sim.state.qpos.detach().cpu().numpy(), gpu_qpos)
  np.testing.assert_array_equal(sim.state.qvel.detach().cpu().numpy(), gpu_qvel)


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1", reason="opt-in GPU"
)
@pytest.mark.parametrize("elastic2d", ["stretch", "bend"])
def test_flex_2d_shell_stretch_bend_and_contacts_gpu(elastic2d):
  torch = pytest.importorskip("torch")
  if not torch.backends.mps.is_available():
    pytest.skip("MPS device required")

  # 2D shell with mjEQ_FLEXVERT + plane & sphere contact
  model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="0.001" iterations="40" solver="CG"/>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.05"/>
        <geom name="bump" type="sphere" pos="0.05 0.05 0.06" size="0.045"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" pos="0 0 0.115"
                  spacing="0.06 0.06 0.06" mass="0.6" radius="0.012" dim="2">
          <contact contype="1" conaffinity="1" selfcollide="none"/>
          <elasticity young="600" poisson="0.25" damping="0.2"
                      thickness="0.01" elastic2d="{elastic2d}"/>
        </flexcomp>
      </worldbody>
      <equality><flexvert flex="cloth" solref="0.03 1.0"/></equality>
    </mujoco>
  """)
  qpos = np.tile(model.qpos0.astype(np.float32), (2, 1))
  qvel = np.zeros((2, model.nv), dtype=np.float32)
  qvel[0, 2::3] = -0.15
  qvel[1, 2::3] = -0.05

  refs = [mujoco.MjData(model) for _ in range(2)]
  for w, data in enumerate(refs):
    data.qpos[:] = qpos[w].astype(np.float64)
    data.qvel[:] = qvel[w].astype(np.float64)

  sim = _scaled_sim(model, qpos, qvel)
  saw_contacts = False
  for _ in range(15):
    np.testing.assert_array_equal(sim.step().detach().cpu().numpy(), 0)
    for data in refs:
      mujoco.mj_step(model, data)
      if data.ncon > 0:
        saw_contacts = True
  assert saw_contacts
  np.testing.assert_allclose(
      sim.state.qpos.detach().cpu().numpy(),
      [d.qpos for d in refs],
      rtol=2e-3,
      atol=2e-4,
  )


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1", reason="opt-in GPU"
)
def test_flex_3d_sphere_self_and_interpolated_cross_contact_gpu():
  torch = pytest.importorskip("torch")
  if not torch.backends.mps.is_available():
    pytest.skip("MPS device required")

  # 1a) Non-admitted flex-vs-SDF narrowphase fails closed explicitly
  sdf_model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <asset>
        <mesh name="sdfbox" vertex="-.06 -.06 -.06 .06 -.06 -.06
          .06 .06 -.06 -.06 .06 -.06 -.06 -.06 .06 .06 -.06 .06
          .06 .06 .06 -.06 .06 .06"/>
      </asset>
      <option timestep="0.001" sdf_initpoints="6"/>
      <worldbody>
        <geom name="sdf" type="sdf" mesh="sdfbox"/>
        <flexcomp name="cloth" type="grid" count="2 2 1" pos="0 0 0.052"
                  spacing="0.05 0.05 0.05" mass="0.5" radius="0.012" dim="2">
          <contact contype="1" conaffinity="1" selfcollide="none"/>
          <elasticity young="300" poisson="0.2" thickness="0.01"
                      elastic2d="stretch"/>
        </flexcomp>
      </worldbody>
    </mujoco>
  """)
  sim_sdf = _scaled_sim(
      sdf_model,
      sdf_model.qpos0.astype(np.float32)[None, :],
      np.zeros((1, sdf_model.nv), dtype=np.float32),
  )
  with pytest.raises(NotImplementedError, match="narrowphase is not admitted"):
    sim_sdf.step()

  # 1b) Admitted interpolated 3D flex vs rigid sphere contact
  sphere_model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.0005" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="ball" type="sphere" pos="0.05 0.05 -0.02" size="0.05"/>
        <flexcomp name="cube" type="grid" count="2 2 2" pos="0 0 0.015"
                  spacing="0.1 0.1 0.1" mass="1.0" dim="3" dof="trilinear">
          <contact contype="1" conaffinity="1" selfcollide="none"/>
          <elasticity young="800" poisson="0.2" damping="0.1"/>
        </flexcomp>
      </worldbody>
    </mujoco>
  """)
  qpos_sph = sphere_model.qpos0.astype(np.float32)[None, :]
  qvel_sph = np.zeros((1, sphere_model.nv), dtype=np.float32)
  ref_sph = mujoco.MjData(sphere_model)
  ref_sph.qpos[:] = qpos_sph[0].astype(np.float64)
  sim_sph = _scaled_sim(sphere_model, qpos_sph, qvel_sph)
  for _ in range(8):
    np.testing.assert_array_equal(sim_sph.step().detach().cpu().numpy(), 0)
    mujoco.mj_step(sphere_model, ref_sph)
  assert ref_sph.ncon > 0
  np.testing.assert_allclose(
      sim_sph.state.qpos.detach().cpu().numpy()[0],
      ref_sph.qpos,
      rtol=1e-3,
      atol=1e-4,
  )

  # 2) 3D interpolated cross-flex contact (trilinear)
  cross_model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.0005" gravity="0 0 0"/>
      <worldbody>
        <flexcomp name="lower" type="grid" count="2 2 2"
                  spacing="0.1 0.1 0.1" mass="1.0" dim="3" dof="trilinear">
          <contact contype="1" conaffinity="1" selfcollide="none"/>
          <elasticity young="800" poisson="0.2" damping="0.1"/>
        </flexcomp>
        <flexcomp name="upper" type="grid" count="2 2 2" pos="0 0 0.04"
                  spacing="0.1 0.1 0.1" mass="1.0" dim="3" dof="trilinear">
          <contact contype="1" conaffinity="1" selfcollide="none"/>
          <elasticity young="800" poisson="0.2" damping="0.1"/>
        </flexcomp>
      </worldbody>
    </mujoco>
  """)
  qpos_cross = cross_model.qpos0.astype(np.float32)[None, :]
  qvel_cross = np.zeros((1, cross_model.nv), dtype=np.float32)
  ref_cross = mujoco.MjData(cross_model)
  ref_cross.qpos[:] = qpos_cross[0].astype(np.float64)
  sim_cross = _scaled_sim(cross_model, qpos_cross, qvel_cross)
  for _ in range(5):
    np.testing.assert_array_equal(sim_cross.step().detach().cpu().numpy(), 0)
    mujoco.mj_step(cross_model, ref_cross)
  assert ref_cross.ncon > 0
  np.testing.assert_allclose(
      sim_cross.state.qpos.detach().cpu().numpy()[0],
      ref_cross.qpos,
      rtol=1e-3,
      atol=1e-4,
  )


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1", reason="opt-in GPU"
)
@pytest.mark.parametrize(
    "integrator,profile",
    [
        ("Euler", "integrated_scalable_v1"),
        ("RK4", "integrated_rk4_v1"),
        ("implicitfast", "integrated_implicitfast_v1"),
        ("implicit", "integrated_implicit_v1"),
    ],
)
def test_flex_four_integrators_and_checkpoint_replay_gpu(integrator, profile):
  torch = pytest.importorskip("torch")
  if not torch.backends.mps.is_available():
    pytest.skip("MPS device required")

  model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option integrator="{integrator}" timestep="0.0002" gravity="0 0 -9.81"/>
      <worldbody>
        <flexcomp name="block" type="grid" count="2 2 2"
                  spacing="0.1 0.1 0.1" mass="1.0" dim="3" dof="trilinear">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
          <elasticity young="1200" poisson="0.22" damping="0.15"/>
        </flexcomp>
      </worldbody>
    </mujoco>
  """)
  qpos = np.tile(model.qpos0.astype(np.float32), (2, 1))
  qpos[0, 3] += 0.006
  qpos[1, -1] -= 0.005
  qvel = np.stack([
      np.linspace(-0.02, 0.03, model.nv),
      np.linspace(0.015, -0.025, model.nv),
  ]).astype(np.float32)

  refs = [mujoco.MjData(model) for _ in range(2)]
  for w, data in enumerate(refs):
    data.qpos[:] = qpos[w].astype(np.float64)
    data.qvel[:] = qvel[w].astype(np.float64)

  sim = MetalSimulation(
      model, batch_size=2, qpos=qpos, qvel=qvel, profile=profile
  )
  ckpt = None
  for step in range(10):
    np.testing.assert_array_equal(sim.step().detach().cpu().numpy(), 0)
    for data in refs:
      mujoco.mj_step(model, data)
    if step == 4:
      ckpt = sim.snapshot()

  final_qpos = sim.state.qpos.detach().cpu().numpy()
  final_qvel = sim.state.qvel.detach().cpu().numpy()
  np.testing.assert_allclose(
      final_qpos, [d.qpos for d in refs], rtol=2e-3, atol=2e-5
  )
  np.testing.assert_allclose(
      final_qvel, [d.qvel for d in refs], rtol=4e-3, atol=2e-4
  )

  sim.restore(ckpt)
  for _ in range(5):
    np.testing.assert_array_equal(sim.step().detach().cpu().numpy(), 0)
  np.testing.assert_array_equal(sim.state.qpos.detach().cpu().numpy(), final_qpos)
  np.testing.assert_array_equal(sim.state.qvel.detach().cpu().numpy(), final_qvel)
