# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Milestone 017 qualification: scalable capacities, dense/CSR/auto Jacobians, and native sleep.

Exercises:
1. Model-derived capacity lowering above legacy ceilings (nv > 64, npairs > 16,
   nslots > 24, nrows > 256) and deterministic CapacityOverflow rejection under
   tight structural or byte budgets.
2. Dense, sparse CSR, and mjJAC_AUTO (nv >= 60) constraint Jacobian parity across
   PGS, CG, and Newton on integrated_scalable_v1, plus per-world fault isolation.
3. Multi-tree device-owned sleep/wake lifecycle (sleep='init', damped countdown
   to sleep, contact-triggered wake, applied-force wake, stored sensor refresh,
   and exact mid-episode checkpoint replay) against pinned MuJoCo 3.10.0.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np
import pytest

from mujoco_metal.capacity import CapacityLimits, CapacityOverflow
from mujoco_metal.coupled_constraints import lower_coupled_constraints
from mujoco_metal.simulation import MetalSimulation, _model_component_capacity_limits
from mujoco_metal.stepping import validate_stepping_profile

GPU_ONLY = pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1",
    reason="requires explicit GPU qualification slot",
)


def _scalable_72dof_model(jacobian: str = "auto", solver: str = "PGS") -> mujoco.MjModel:
  """72-DOF slider + equality + tendon + contact model above legacy nv/row limits."""
  sliders = "".join(
      f'<body name="sl{idx}" pos="{0.05 * idx:.3f} -1.0 0.2">'
      f'<joint name="js{idx}" type="slide" axis="0 1 0" limited="true" '
      'range="-1.0 1.0" damping="0.2"/>'
      '<inertial pos="0 0 0" mass="0.25" diaginertia="0.001 0.001 0.001"/>'
      '</body>'
      for idx in range(70)
  )
  xml = f"""
  <mujoco model="m017_scalable_72dof">
    <option timestep="0.001" gravity="0 0 -9.81" solver="{solver}"
            iterations="10" tolerance="1e-8" jacobian="{jacobian}"/>
    <worldbody>
      <geom name="floor" type="plane" size="4 4 0.1" contype="0" conaffinity="0"/>
      {sliders}
      <body name="b0" pos="0.0 0 0.095">
        <joint name="jb0" type="slide" axis="0 0 1" frictionloss="0.02"/>
        <geom name="g0" type="sphere" size="0.10" mass="0.4" contype="0" conaffinity="0"/>
        <site name="s0" pos="0 0 0"/>
      </body>
      <body name="b1" pos="0.30 0 0.096">
        <joint name="jb1" type="slide" axis="0 0 1" limited="true" range="-0.001 1.0"/>
        <geom name="g1" type="sphere" size="0.10" mass="0.4" contype="0" conaffinity="0"/>
        <site name="s1" pos="0 0 0"/>
      </body>
    </worldbody>
    <contact>
      <pair geom1="floor" geom2="g0" condim="1"/>
      <pair geom1="floor" geom2="g1" condim="1"/>
    </contact>
    <equality>
      <joint joint1="jb0" joint2="jb1" polycoef="0 1 0 0 0"/>
    </equality>
    <tendon>
      <fixed name="t_pair" stiffness="4.0" damping="0.3">
        <joint joint="jb0" coef="1.0"/>
        <joint joint="jb1" coef="-0.5"/>
      </fixed>
    </tendon>
  </mujoco>
  """
  return mujoco.MjModel.from_xml_string(xml)


def test_scalable_capacity_admission_and_overflow_rejection_cpu():
  """Verify model-derived capacity admission >64 DOFs/>256 rows and clean overflow errors."""
  bodies = []
  for idx in range(16):
    bit = 1 << idx
    x = 0.2 * idx
    bodies.append(
        f'<geom name="fl{idx}" type="plane" size="0.1 0.1 0.1" pos="{x} 0 0" '
        f'contype="{bit}" conaffinity="0" condim="6" margin="0.001"/>'
        f'<geom name="rl{idx}" type="plane" size="0.1 0.1 0.1" pos="{x - 0.05} 0 0.05" '
        f'quat="0.7071068 0 0.7071068 0" contype="{bit}" conaffinity="0" condim="6" margin="0.001"/>'
        f'<body name="m{idx}" pos="{x} 0 0.05"><freejoint/>'
        f'<geom type="sphere" size="0.05" mass="0.2" contype="{bit}" conaffinity="{bit}" '
        'condim="6" margin="0.001"/></body>'
    )
  m = mujoco.MjModel.from_xml_string(
      f'<mujoco><option timestep="0.002" cone="elliptic"/>'
      f'<worldbody>{"".join(bodies)}</worldbody></mujoco>'
  )
  assert m.nv == 96
  auto_limits = _model_component_capacity_limits(m, batch_size=2)
  desc = lower_coupled_constraints(m, limits=auto_limits)
  assert desc.nv == 96 > 64
  assert desc.npairs == 32 > 16
  assert desc.ncontacts_max == 32 > 24
  assert desc.nr > 256

  prof = validate_stepping_profile(m, profile="integrated_scalable_v1", limits=auto_limits)
  assert prof.name == "integrated_scalable_v1"

  with pytest.raises(CapacityOverflow):
    lower_coupled_constraints(m, limits=CapacityLimits(max_nv=64, max_pairs=64, max_slots=64, max_rows=512))
  with pytest.raises(CapacityOverflow):
    lower_coupled_constraints(m, limits=CapacityLimits(max_nv=128, max_pairs=16, max_slots=64, max_rows=512))
  with pytest.raises(CapacityOverflow):
    lower_coupled_constraints(m, limits=CapacityLimits(max_nv=128, max_pairs=64, max_slots=24, max_rows=512))
  with pytest.raises(CapacityOverflow):
    lower_coupled_constraints(m, limits=CapacityLimits(max_nv=128, max_pairs=64, max_slots=64, max_rows=128))


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("solver", ["PGS", "CG", "Newton"])
def test_dense_sparse_auto_jacobian_and_solver_parity_gpu(solver: str):
  """Verify dense, sparse CSR, and mjJAC_AUTO parity at nv=72 across PGS/CG/Newton."""
  models = {
      jac: _scalable_72dof_model(jacobian=jac, solver=solver)
      for jac in ("dense", "sparse", "auto")
  }
  assert models["auto"].nv == 72

  # Verify mjJAC_AUTO selects sparse CSR at nv=72 >= 60.
  auto_lim = _model_component_capacity_limits(models["auto"], batch_size=2)
  auto_desc = lower_coupled_constraints(models["auto"], limits=auto_lim)
  assert auto_desc.jacobian_kind == "sparse"

  q0 = np.repeat(np.asarray(models["auto"].qpos0, dtype=np.float32)[None, :], 2, axis=0)
  q0[1, 70] = -0.002
  v0 = np.zeros((2, models["auto"].nv), dtype=np.float32)
  v0[0, ::6] = 0.05
  v0[1, 1::6] = -0.04

  refs = [mujoco.MjData(models["auto"]) for _ in range(2)]
  for w, d in enumerate(refs):
    d.qpos[:] = q0[w]
    d.qvel[:] = v0[w]
    for _ in range(3):
      mujoco.mj_step(models["auto"], d)

  ref_qpos = np.stack([np.asarray(d.qpos) for d in refs])
  ref_qvel = np.stack([np.asarray(d.qvel) for d in refs])

  for jac, m in models.items():
    sim = MetalSimulation(
        m, batch_size=2, qpos=q0, qvel=v0, profile="integrated_scalable_v1"
    )
    assert sim._component_mass_enabled
    sim.step(3)
    snap = sim.state.snapshot()
    assert np.all(snap.status == 0), f"{solver}/{jac} status={snap.status}"
    np.testing.assert_allclose(snap.qpos, ref_qpos, rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(snap.qvel, ref_qvel, rtol=4e-3, atol=5e-4)

  # Verify per-world fault isolation on the sparse/auto simulation without corrupting world 0.
  import torch
  m_iso = _scalable_72dof_model(jacobian="auto", solver=solver)
  m_iso.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
  sim_iso = MetalSimulation(
      m_iso, batch_size=2, qpos=q0, qvel=v0, profile="integrated_scalable_v1"
  )
  bad_frc = torch.zeros((2, m_iso.nv), dtype=torch.float32, device="mps")
  bad_frc[1, 0] = float("nan")
  sim_iso.step(1, qfrc_applied=bad_frc)
  st = sim_iso.state.snapshot()
  assert st.status[0] == 0 and st.status[1] != 0
  d_w0 = mujoco.MjData(m_iso)
  d_w0.qpos[:] = q0[0]
  d_w0.qvel[:] = v0[0]
  mujoco.mj_step(m_iso, d_w0)
  np.testing.assert_allclose(st.qpos[0], d_w0.qpos, rtol=1e-3, atol=1e-4)


@pytest.mark.gpu
@GPU_ONLY
def test_multitree_contact_and_force_sleep_wake_and_replay_gpu():
  """Verify sleep='init', damped countdown to sleep, contact wake, force wake, and replay."""
  xml = """
  <mujoco model="m017_sleep_wake_cycle">
    <option timestep="0.01" gravity="0 0 0" sleep_tolerance="0.05">
      <flag sleep="enable"/>
    </option>
    <worldbody>
      <body name="damped_slider" pos="0 -1.0 0" sleep="allowed">
        <joint name="j_damped" type="slide" axis="1 0 0" damping="3.0"/>
        <geom name="g_damped" type="sphere" size="0.1" mass="1.0" contype="0" conaffinity="0"/>
        <site name="s_damped"/>
      </body>
      <body name="target_ball" pos="0.30 0 0" sleep="init">
        <joint name="j_target" type="slide" axis="1 0 0" damping="0.5"/>
        <geom name="g_target" type="sphere" size="0.1" mass="1.0"/>
      </body>
      <body name="cue_ball" pos="0.0 0 0" sleep="allowed">
        <joint name="j_cue" type="slide" axis="1 0 0"/>
        <geom name="g_cue" type="sphere" size="0.1" mass="1.0"/>
      </body>
      <body name="force_sleeper" pos="0 1.0 0" sleep="init">
        <joint name="j_force" type="slide" axis="1 0 0"/>
        <geom name="g_force" type="sphere" size="0.1" mass="1.0" contype="0" conaffinity="0"/>
      </body>
    </worldbody>
    <sensor>
      <jointvel name="sv_damped" joint="j_damped"/>
      <accelerometer name="sa_damped" site="s_damped"/>
    </sensor>
  </mujoco>
  """
  m = mujoco.MjModel.from_xml_string(xml)
  assert m.ntree == 4

  # World 0: cue approaches target_ball at +0.6 m/s (collides around step 17, waking tree 1!);
  # damped_slider starts at 0.04 m/s (<0.05 tolerance -> sleeps after countdown!);
  # force_sleeper starts asleep and receives qfrc_applied at step 22.
  v0 = np.array(
      [
          [0.04, 0.0, 0.60, 0.0],
          [0.03, 0.0, 0.55, 0.0],
      ],
      dtype=np.float32,
  )
  refs = [mujoco.MjData(m) for _ in range(2)]
  for w, d in enumerate(refs):
    d.qvel[:] = v0[w]

  sim = MetalSimulation(
      m, batch_size=2, qvel=v0, profile="integrated_scalable_v1"
  )

  ckpt = None
  saw_damped_sleep = False
  saw_target_wake = False
  saw_force_wake = False

  for step in range(28):
    frc = np.zeros((2, m.nv), dtype=np.float32)
    if step == 22:
      frc[:, 3] = 0.8
    sim.step(1, qfrc_applied=frc)
    for w, d in enumerate(refs):
      d.qfrc_applied[:] = frc[w]
      mujoco.mj_step(m, d)

    gpu_tree = sim._sleep_schedule.tree_state.cpu().numpy()
    gpu_sens = sim.step_sensordata()
    snap = sim.state.snapshot()
    for w, d in enumerate(refs):
      np.testing.assert_array_equal(gpu_tree[w], d.tree_asleep, err_msg=f"step {step} w{w}")
      np.testing.assert_allclose(snap.qpos[w], d.qpos, rtol=2e-4, atol=1e-5)
      np.testing.assert_allclose(snap.qvel[w], d.qvel, rtol=5e-4, atol=2e-5)
      np.testing.assert_allclose(gpu_sens[w], d.sensordata, rtol=1e-3, atol=1e-4)

    if np.all(gpu_tree[:, 0] >= 0):
      saw_damped_sleep = True
      # Stored velocity/accel sensors on the newly sleeping tree must be zero.
      np.testing.assert_array_equal(gpu_sens, 0.0)
    if np.all(gpu_tree[:, 1] < 0):
      saw_target_wake = True
    if step >= 22 and np.all(gpu_tree[:, 3] < 0):
      saw_force_wake = True
    if step == 16:
      ckpt = sim.snapshot()

  assert saw_damped_sleep, "damped_slider never transitioned to sleep"
  assert saw_target_wake, "cue collision never woke sleeping target_ball"
  assert saw_force_wake, "qfrc_applied never woke force_sleeper"

  end_qpos = sim.state.snapshot().qpos.copy()
  end_qvel = sim.state.snapshot().qvel.copy()
  end_tree = sim._sleep_schedule.tree_state.cpu().numpy().copy()

  sim.restore(ckpt)
  for step in range(17, 28):
    frc = np.zeros((2, m.nv), dtype=np.float32)
    if step == 22:
      frc[:, 3] = 0.8
    sim.step(1, qfrc_applied=frc)

  np.testing.assert_array_equal(sim.state.snapshot().qpos, end_qpos)
  np.testing.assert_array_equal(sim.state.snapshot().qvel, end_qvel)
  np.testing.assert_array_equal(sim._sleep_schedule.tree_state.cpu().numpy(), end_tree)
