# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Milestone 014 qualification gate: full solver, cone, warmstart, no-slip,
exact-diagonal, island-partition, budget-boundary, and carousel replay matrix.
"""

from pathlib import Path
import os

import mujoco
import numpy as np
import pytest

from mujoco_metal.capacity import CapacityLimits
from mujoco_metal.native_api import StateSpec, mj_getState, mj_setState
from mujoco_metal.simulation import MetalSimulation

GPU_ONLY = pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1",
    reason="requires explicit GPU qualification slot",
)


def _coupled_solver_model(
    solver: str,
    cone: str,
    condim: int,
    *,
    iterations: int = 120,
    noslip_iterations: int = 0,
    diagexact: bool = False,
    disable_warmstart: bool = False,
    disable_island: bool = False,
) -> mujoco.MjModel:
  flags = []
  if diagexact:
    flags.append('diagexact="enable"')
  if disable_warmstart:
    flags.append('warmstart="disable"')
  if disable_island:
    flags.append('island="disable"')
  flag_xml = f"<flag {' '.join(flags)}/>" if flags else ""
  xml = f"""
  <mujoco model="solver_qual_014">
    <option timestep="0.002" integrator="Euler" solver="{solver}" cone="{cone}"
            iterations="{iterations}" tolerance="1e-9" impratio="1.6"
            noslip_iterations="{noslip_iterations}" noslip_tolerance="1e-8">
      {flag_xml}
    </option>
    <worldbody>
      <geom name="floor" type="plane" size="4 4 0.1" friction="0.75 0.04 0.015"/>
      <body name=" puck" pos="0 0 0.056">
        <freejoint name="puck_free"/>
        <geom name="puck_geom" type="sphere" size="0.06" mass="1.1"
              condim="{condim}" friction="0.75 0.04 0.015"/>
      </body>
      <body name="arm_base" pos="0.45 0 0.18">
        <joint name="arm_slide" type="slide" axis="1 0 0" limited="true"
               range="-0.08 0.08" frictionloss="0.6" damping="0.3"/>
        <geom name="base_geom" type="box" size="0.05 0.05 0.05" mass="0.8"/>
        <body name="arm_tip" pos="0 0 -0.10">
          <joint name="arm_hinge" type="hinge" axis="0 1 0" damping="0.2"/>
          <geom name="tip_geom" type="capsule" fromto="0 0 0 0.12 0 -0.03"
                size="0.03" mass="0.4" condim="{condim}" friction="0.65 0.03 0.01"/>
        </body>
      </body>
    </worldbody>
    <equality>
      <joint name="gear_couple" joint1="arm_slide" joint2="arm_hinge"
             polycoef="0 0.5 0 0 0" solref="0.02 1"/>
    </equality>
    <actuator>
      <motor name="arm_drive" joint="arm_slide" gear="1"/>
    </actuator>
  </mujoco>
  """
  return mujoco.MjModel.from_xml_string(xml)


def test_solver_qualification_models_lower_cleanly_cpu():
  for solver in ("PGS", "CG", "Newton"):
    for cone in ("pyramidal", "elliptic"):
      for condim in (1, 3, 4, 6):
        m = _coupled_solver_model(solver, cone, condim, noslip_iterations=3, diagexact=True)
        assert int(m.nq) == 9 and int(m.nv) == 8 and int(m.neq) == 1


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("solver", ["PGS", "CG", "Newton"])
@pytest.mark.parametrize("cone", ["pyramidal", "elliptic"])
@pytest.mark.parametrize("condim", [1, 3, 4, 6])
def test_full_solver_cone_condim_matrix_parity_gpu(solver, cone, condim):
  """All 24 (solver x cone x condim) combinations match pinned MuJoCo 3.10."""
  m = _coupled_solver_model(solver, cone, condim)
  qpos = np.asarray(m.qpos0, dtype=np.float32).copy()
  qpos[7] = 0.05
  qvel = np.array([0.35, -0.20, -0.05, 0.4, -0.3, 0.8, 0.25, -0.4], dtype=np.float32)
  ctrl = np.array([[0.9]], dtype=np.float32)

  cpu = mujoco.MjData(m)
  cpu.qpos[:] = qpos
  cpu.qvel[:] = qvel
  cpu.ctrl[:] = ctrl[0]
  mujoco.mj_step(m, cpu)
  assert cpu.ncon >= 1 and cpu.nefc >= 2

  sim = MetalSimulation(
      m, batch_size=1, qpos=qpos[None], qvel=qvel[None],
      profile="integrated_euler_v1")
  sim.step(1, ctrl=ctrl)
  assert int(sim.state.status.cpu().numpy()[0]) == 0
  asm = sim.assembled_system()
  np.testing.assert_allclose(
      sim.state.qacc.cpu().numpy()[0], np.asarray(cpu.qacc),
      rtol=4e-3, atol=4e-3, err_msg=f"{solver}/{cone}/condim={condim} step-1 qacc")
  np.testing.assert_allclose(
      asm["qfrc_constraint"].cpu().numpy()[0], np.asarray(cpu.qfrc_constraint),
      rtol=4e-3, atol=4e-3, err_msg=f"{solver}/{cone}/condim={condim} step-1 force")

  for _ in range(24):
    sim.step(1, ctrl=ctrl)
    mujoco.mj_step(m, cpu)
  assert int(sim.state.status.cpu().numpy()[0]) == 0
  np.testing.assert_allclose(
      sim.state.qpos.cpu().numpy()[0], np.asarray(cpu.qpos),
      rtol=5e-3, atol=5e-3, err_msg=f"{solver}/{cone}/condim={condim} 25-step qpos")


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("solver", ["PGS", "CG", "Newton"])
@pytest.mark.parametrize("cone", ["pyramidal", "elliptic"])
def test_noslip_post_stage_all_three_solvers_gpu(solver, cone):
  """REQ-SOL-004: noslip post-solve stage after PGS, CG, and Newton."""
  m = _coupled_solver_model(solver, cone, 4, iterations=120, noslip_iterations=6)
  qpos = np.asarray(m.qpos0, dtype=np.float32).copy()
  qvel = np.array([0.04, -0.03, 0.0, 0.0, 0.0, 0.08, 0.05, 0.0], dtype=np.float32)
  ctrl = np.array([[0.35]], dtype=np.float32)

  cpu = mujoco.MjData(m)
  cpu.qpos[:] = qpos
  cpu.qvel[:] = qvel
  cpu.ctrl[:] = ctrl[0]
  for _ in range(15):
    mujoco.mj_step(m, cpu)

  sim = MetalSimulation(
      m, batch_size=1, qpos=qpos[None], qvel=qvel[None],
      profile="integrated_euler_v1")
  for _ in range(15):
    sim.step(1, ctrl=ctrl)
  assert int(sim.state.status.cpu().numpy()[0]) == 0
  np.testing.assert_allclose(
      sim.state.qpos.cpu().numpy()[0], np.asarray(cpu.qpos),
      rtol=4e-3, atol=4e-3, err_msg=f"noslip/{solver}/{cone} qpos")
  np.testing.assert_allclose(
      sim.state.qacc.cpu().numpy()[0], np.asarray(cpu.qacc),
      rtol=6e-3, atol=6e-3, err_msg=f"noslip/{solver}/{cone} qacc")


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("solver", ["PGS", "CG", "Newton"])
@pytest.mark.parametrize("cone", ["pyramidal", "elliptic"])
def test_diagexact_trajectory_and_checkpoint_replay_gpu(solver, cone):
  """REQ-ENBL-004: mjENBL_DIAGEXACT stepping parity + exact checkpoint replay."""
  m = _coupled_solver_model(solver, cone, 4, diagexact=True)
  qpos = np.asarray(m.qpos0, dtype=np.float32).copy()
  qpos[7] = 0.04
  qvel = np.array([0.2, -0.15, 0.0, 0.1, -0.1, 0.3, 0.15, -0.2], dtype=np.float32)
  ctrl = np.array([[0.6]], dtype=np.float32)

  cpu = mujoco.MjData(m)
  cpu.qpos[:] = qpos
  cpu.qvel[:] = qvel
  cpu.ctrl[:] = ctrl[0]
  for _ in range(20):
    mujoco.mj_step(m, cpu)

  sim = MetalSimulation(
      m, batch_size=1, qpos=qpos[None], qvel=qvel[None],
      profile="integrated_euler_v1")
  for _ in range(10):
    sim.step(1, ctrl=ctrl)
  ckpt = sim.snapshot()
  for _ in range(10):
    sim.step(1, ctrl=ctrl)
  qpos_end = sim.state.qpos.cpu().numpy().copy()
  qvel_end = sim.state.qvel.cpu().numpy().copy()
  np.testing.assert_allclose(
      qpos_end[0], np.asarray(cpu.qpos), rtol=5e-3, atol=5e-3,
      err_msg=f"diagexact/{solver}/{cone}")

  sim.restore(ckpt)
  for _ in range(10):
    sim.step(1, ctrl=ctrl)
  np.testing.assert_array_equal(sim.state.qpos.cpu().numpy(), qpos_end)
  np.testing.assert_array_equal(sim.state.qvel.cpu().numpy(), qvel_end)


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("solver", ["PGS", "CG", "Newton"])
@pytest.mark.parametrize("cone", ["pyramidal", "elliptic"])
def test_canonical_warmstart_state_and_disable_flag_gpu(solver, cone):
  """REQ-STATE-005: mjSTATE_WARMSTART round-trip, cost gate, and mjDSBL_WARMSTART."""
  m = _coupled_solver_model(solver, cone, 3)
  qpos = np.repeat(np.asarray(m.qpos0, dtype=np.float32)[None, :], 2, axis=0)
  qvel = np.zeros((2, m.nv), dtype=np.float32)
  qvel[0, 0] = 0.25
  qvel[1, 0] = -0.25
  sim = MetalSimulation(
      m, batch_size=2, qpos=qpos, qvel=qvel, profile="integrated_euler_v1")
  sim.step(3)
  ws = mj_getState(sim, int(StateSpec.WARMSTART))["warmstart"].cpu().numpy()
  assert ws.shape == (2, m.nv) and np.all(np.isfinite(ws))
  assert np.any(np.abs(ws) > 0)

  # Adversarial warmstart in world 0 is cost-gated without corrupting world 1.
  poison = ws.copy()
  poison[0] = 1e5
  mj_setState(sim, {"warmstart": poison})
  np.testing.assert_allclose(
      mj_getState(sim, int(StateSpec.WARMSTART))["warmstart"].cpu().numpy(),
      poison)
  sim.step(5)
  assert np.all(sim.state.status.cpu().numpy() == 0)
  assert np.all(np.isfinite(sim.state.qpos.cpu().numpy()))

  # mjDSBL_WARMSTART ignores any seeded mjSTATE_WARMSTART bitwise.
  m_dis = _coupled_solver_model(solver, cone, 3, disable_warmstart=True)
  s_a = MetalSimulation(
      m_dis, batch_size=1, qpos=qpos[:1], qvel=qvel[:1],
      profile="integrated_euler_v1")
  s_b = MetalSimulation(
      m_dis, batch_size=1, qpos=qpos[:1], qvel=qvel[:1],
      profile="integrated_euler_v1")
  mj_setState(s_a, {"warmstart": np.full((1, m_dis.nv), 42.0, dtype=np.float32)})
  s_a.step(4)
  s_b.step(4)
  np.testing.assert_array_equal(
      s_a.state.qpos.cpu().numpy(), s_b.state.qpos.cpu().numpy())
  np.testing.assert_array_equal(
      s_a.state.qvel.cpu().numpy(), s_b.state.qvel.cpu().numpy())


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("solver", ["PGS", "CG", "Newton"])
@pytest.mark.parametrize("cone", ["pyramidal", "elliptic"])
def test_island_enabled_vs_disabled_multiworld_parity_gpu(solver, cone):
  """Multi-island vs monolithic solve parity across PGS, CG, and Newton."""
  m_isl = _coupled_solver_model(solver, cone, 3, disable_island=False)
  m_mon = _coupled_solver_model(solver, cone, 3, disable_island=True)
  qpos = np.repeat(np.asarray(m_isl.qpos0, dtype=np.float32)[None, :], 2, axis=0)
  # World 0: both islands active; World 1: puck airborne (only arm island active).
  qpos[1, 2] = 0.40
  qvel = np.zeros((2, m_isl.nv), dtype=np.float32)
  qvel[:, 0] = [0.2, -0.1]
  qvel[:, 6] = [0.3, -0.25]

  s_isl = MetalSimulation(
      m_isl, batch_size=2, qpos=qpos, qvel=qvel,
      profile="integrated_scalable_v1",
      limits=CapacityLimits(max_nv=16, max_rows=128, max_pairs=16, max_slots=16, max_batch=2))
  s_mon = MetalSimulation(
      m_mon, batch_size=2, qpos=qpos, qvel=qvel,
      profile="integrated_scalable_v1",
      limits=CapacityLimits(max_nv=16, max_rows=128, max_pairs=16, max_slots=16, max_batch=2))
  for _ in range(15):
    s_isl.step(1)
    s_mon.step(1)
  assert np.all(s_isl.state.status.cpu().numpy() == 0)
  assert np.all(s_mon.state.status.cpu().numpy() == 0)
  np.testing.assert_allclose(
      s_isl.state.qpos.cpu().numpy(), s_mon.state.qpos.cpu().numpy(),
      rtol=2e-3, atol=2e-3)
  for w in range(2):
    cpu = mujoco.MjData(m_isl)
    cpu.qpos[:] = qpos[w]
    cpu.qvel[:] = qvel[w]
    for _ in range(15):
      mujoco.mj_step(m_isl, cpu)
    np.testing.assert_allclose(
        s_isl.state.qpos.cpu().numpy()[w], np.asarray(cpu.qpos),
        rtol=4e-3, atol=4e-3)


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("solver", ["PGS", "CG", "Newton"])
@pytest.mark.parametrize("iterations", [0, 1])
def test_zero_and_one_iteration_budgets_stay_finite_gpu(solver, iterations):
  """iterations=0 and iterations=1 honor budget without crashing or NaNs."""
  m = _coupled_solver_model(solver, "elliptic", 3, iterations=iterations)
  sim = MetalSimulation(m, batch_size=1, profile="integrated_euler_v1")
  for _ in range(10):
    sim.step(1)
  assert int(sim.state.status.cpu().numpy()[0]) == 0
  asm = sim.assembled_system()
  diag = asm["solver_diagnostics"].cpu().numpy()[0]
  assert np.all(np.isfinite(sim.state.qpos.cpu().numpy()))
  assert np.all(np.isfinite(diag))
  # The fixture has two decoupled solver islands (freejoint puck + 2-DOF arm);
  # pinned semantics grant the per-island budget to each active island and
  # report the summed count in diagnostics[1].
  assert int(diag[1]) <= 2 * iterations


@pytest.mark.gpu
@GPU_ONLY
def test_friction_carousel_loaded_checkpoint_replay_gpu():
  """Exact mid-episode checkpoint replay under simultaneous high/low grip contacts."""
  xml_path = Path(__file__).parents[1] / "examples" / "friction_carousel.xml"
  m = mujoco.MjModel.from_xml_path(str(xml_path))
  qpos = m.qpos0.copy().astype(np.float32)[None]
  qvel = np.zeros((1, m.nv), dtype=np.float32)
  sim = MetalSimulation(
      m, batch_size=1, qpos=qpos, qvel=qvel, profile="integrated_euler_v1")

  def drive(sim_obj):
    om = float(sim_obj.state.qvel.cpu().numpy()[0, 0])
    return np.array([[4.0 * (1.5 - om)]], dtype=np.float32)

  for _ in range(180):
    sim.step(1, ctrl=drive(sim))
  ckpt = sim.snapshot()
  for _ in range(120):
    sim.step(1, ctrl=drive(sim))
  expected_qpos = sim.state.qpos.cpu().numpy().copy()
  expected_qvel = sim.state.qvel.cpu().numpy().copy()

  sim.restore(ckpt)
  for _ in range(120):
    sim.step(1, ctrl=drive(sim))
  np.testing.assert_array_equal(sim.state.qpos.cpu().numpy(), expected_qpos)
  np.testing.assert_array_equal(sim.state.qvel.cpu().numpy(), expected_qvel)
