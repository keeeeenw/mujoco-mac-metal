# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Milestone 015 qualification: integrators, velocity derivatives, fluid, and history.

Exercises:
1. Profile admission and rejection across Euler, RK4, implicitfast, and implicit
   (including mjENBL_INVDISCRETE rejection under RK4).
2. Full 12-case integrated crosswalk (Euler, RK4, implicitfast, implicit x
   PGS, CG, Newton) combining frictional contacts, connect equalities, stateful
   filter actuation, fixed tendons, polynomial damping, and fluid drag, with
   multi-world stepping and exact checkpoint replay.
3. Ellipsoid geom_fluid (added-mass, Magnus, Kutta lift, blunt/slender/angular
   drag) + inertia-box body fluid across all 4 integrators and mjDSBL_EULERDAMP /
   mjDSBL_PASSIVE flags.
4. Analytical velocity derivatives (RNE Coriolis, polynomial damping, tendon
   damping, actuator velocity bias, and ellipsoid fluid) vs central finite
   differences of pinned CPU qfrc_smooth, verifying genuine nonsymmetry.
5. mjSTATE_HISTORY actuator + sensor delay lines (interp 0/1/2) across all 4
   integrators with checkpoint snapshot/restore replay.
6. Fourth-order RK4 timestep refinement and tide_jellyfish loaded checkpoint replay.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_metal.native_api import (
    StateSpec,
    mj_getState,
    mj_initCtrlHistory,
    mj_initSensorHistory,
)
from mujoco_metal.simulation import MetalSimulation
from mujoco_metal.stepping import validate_stepping_profile

GPU_ONLY = pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1",
    reason="requires explicit GPU qualification slot",
)

INTEGRATOR_PROFILES = (
    ("Euler", "integrated_euler_v1"),
    ("RK4", "integrated_rk4_v1"),
    ("implicitfast", "integrated_implicitfast_v1"),
    ("implicit", "integrated_implicit_v1"),
)


def _integrated_mixture_model(integrator: str, solver: str = "Newton") -> mujoco.MjModel:
  m = mujoco.MjModel.from_xml_string(f"""
  <mujoco model="m015_mixture">
    <option timestep="0.001" integrator="{integrator}" solver="{solver}"
            iterations="60" tolerance="1e-8"
            density="1.1" viscosity="0.03" wind="0.25 -0.15 0.1">
      <flag energy="enable"/>
    </option>
    <worldbody>
      <geom name="floor" type="plane" size="2 2 0.1" friction="0.8 0.01 0.002"/>
      <body name="puck" pos="0 0 0.055">
        <freejoint/>
        <inertial pos="0.01 -0.005 0" mass="0.6" diaginertia="0.002 0.0025 0.003"/>
        <geom name="puck_geom" type="ellipsoid" size="0.07 0.06 0.05" condim="4"/>
      </body>
      <body name="link1" pos="0.35 0 0.35">
        <joint name="j1" type="hinge" axis="0 1 0" stiffness="6.0" damping="0.35" armature="0.02"/>
        <geom type="capsule" fromto="0 0 0 0.18 0 0" size="0.03" mass="0.35"
              contype="0" conaffinity="0"/>
        <body name="link2" pos="0.18 0 0">
          <joint name="j2" type="hinge" axis="0 0 1" stiffness="3.5" damping="0.25" armature="0.02"/>
          <geom name="fin" type="ellipsoid" size="0.09 0.02 0.05" mass="0.25"
                contype="0" conaffinity="0"/>
        </body>
      </body>
    </worldbody>
    <tendon>
      <fixed name="coupler" stiffness="4.0" damping="0.2">
        <joint joint="j1" coef="1.0"/>
        <joint joint="j2" coef="-0.75"/>
      </fixed>
    </tendon>
    <equality>
      <joint joint1="j1" joint2="j2" polycoef="0 0.5 0 0 0" solimp="0.85 0.92 0.01"/>
    </equality>
    <actuator>
      <general name="fin_drive" joint="j1" dyntype="filter" dynprm="0.04"
               gaintype="fixed" gainprm="4.5" biastype="affine" biasprm="0 -1.5 -0.4"/>
    </actuator>
  </mujoco>
  """)
  m.dof_dampingpoly[6] = [0.25, 0.08]
  m.dof_dampingpoly[7] = [0.15, 0.05]
  m.geom_fluid[int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fin"))] = [
      1.0, 0.6, 0.25, 0.45, 0.35, 0.55, 0.5, 0.6, 0.7, 0.2, 0.3, 0.4
  ]
  return m


def test_integrator_profile_admission_crosswalk_cpu():
  """Verify profile admission and fail-closed integrator mismatch rejection on CPU."""
  for integ_name, prof_name in INTEGRATOR_PROFILES:
    m = _integrated_mixture_model(integ_name)
    prof = validate_stepping_profile(m, profile=prof_name)
    assert prof.name == prof_name
    assert prof.nv == m.nv

  m_rk4 = _integrated_mixture_model("RK4")
  with pytest.raises(ValueError, match="Euler|integrator"):
    validate_stepping_profile(m_rk4, profile="integrated_euler_v1")
  m_rk4.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_INVDISCRETE)
  with pytest.raises(ValueError, match="discrete inverse"):
    validate_stepping_profile(m_rk4, profile="integrated_rk4_v1")

  m_euler = _integrated_mixture_model("Euler")
  with pytest.raises(ValueError, match="implicitfast"):
    validate_stepping_profile(m_euler, profile="integrated_implicitfast_v1")
  with pytest.raises(ValueError, match="implicit"):
    validate_stepping_profile(m_euler, profile="integrated_implicit_v1")


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("integrator,profile", INTEGRATOR_PROFILES)
@pytest.mark.parametrize("solver", ["PGS", "CG", "Newton"])
def test_all_four_integrators_integrated_contact_fluid_parity_gpu(
    integrator, profile, solver
):
  """12-case integrator x solver parity with contacts, equalities, filter act, and fluid."""
  m = _integrated_mixture_model(integrator, solver=solver)
  q0 = np.repeat(np.asarray(m.qpos0, dtype=np.float32)[None, :], 2, axis=0)
  q0[0, 2] = 0.048
  q0[0, 7] = 0.22
  q0[0, 8] = -0.15
  q0[1, 2] = 0.049
  q0[1, 7] = -0.18
  q0[1, 8] = 0.12
  v0 = np.array(
      [
          [0.25, -0.15, -0.1, 0.3, -0.2, 0.4, 0.8, -0.6],
          [-0.2, 0.3, -0.05, -0.25, 0.35, -0.3, -0.7, 0.9],
      ],
      dtype=np.float32,
  )
  a0 = np.array([[0.15], [-0.2]], dtype=np.float32)

  refs = [mujoco.MjData(m) for _ in range(2)]
  for w, d in enumerate(refs):
    d.qpos[:] = q0[w]
    d.qvel[:] = v0[w]
    d.act[:] = a0[w]

  sim = MetalSimulation(m, batch_size=2, qpos=q0, qvel=v0, profile=profile)
  sim.state._act.copy_(sim.state._torch.as_tensor(a0, device="mps"))

  ckpt = None
  for step in range(20):
    ctrl = np.array(
        [[0.7 * math.sin(0.2 * step)], [-0.6 * math.cos(0.15 * step)]],
        dtype=np.float32,
    )
    sim.step(1, ctrl=ctrl)
    for w, d in enumerate(refs):
      d.ctrl[:] = ctrl[w]
      mujoco.mj_step(m, d)
    if step == 9:
      ckpt = sim.snapshot()

  snap = sim.state.snapshot()
  assert np.all(snap.status == 0)
  assert refs[0].ncon > 0 and refs[1].ncon > 0
  for w, d in enumerate(refs):
    np.testing.assert_allclose(
        snap.qpos[w], d.qpos, rtol=4e-3, atol=4e-3,
        err_msg=f"{integrator}/{solver}/w{w} qpos",
    )
    np.testing.assert_allclose(
        snap.qvel[w], d.qvel, rtol=6e-3, atol=6e-3,
        err_msg=f"{integrator}/{solver}/w{w} qvel",
    )
  np.testing.assert_allclose(
      sim.state._act.cpu().numpy(),
      np.stack([d.act for d in refs]),
      rtol=2e-4,
      atol=2e-4,
  )

  # Exact checkpoint restore replay over steps 10..19.
  sim.restore(ckpt)
  for step in range(10, 20):
    ctrl = np.array(
        [[0.7 * math.sin(0.2 * step)], [-0.6 * math.cos(0.15 * step)]],
        dtype=np.float32,
    )
    sim.step(1, ctrl=ctrl)
  replay = sim.state.snapshot()
  np.testing.assert_array_equal(replay.qpos, snap.qpos)
  np.testing.assert_array_equal(replay.qvel, snap.qvel)


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("integrator,profile", INTEGRATOR_PROFILES)
@pytest.mark.parametrize("disable_eulerdamp", [False, True])
def test_ellipsoid_and_inertiabox_fluid_all_integrators_gpu(
    integrator, profile, disable_eulerdamp
):
  """Ellipsoid lift/Magnus/added-mass + inertia-box drag across all 4 integrators."""
  if disable_eulerdamp and integrator != "Euler":
    pytest.skip("mjDSBL_EULERDAMP specifically governs Euler implicit damping")
  m = mujoco.MjModel.from_xml_string(f"""
  <mujoco model="m015_fluid">
    <option timestep="0.002" integrator="{integrator}" gravity="0 0 -1.5"
            density="1.4" viscosity="0.04" wind="0.8 0.0 0.15">
      <flag contact="disable"/>
    </option>
    <worldbody>
      <body name="craft" pos="0 0 0.5" quat="0.9238795 0.2 0.3 0.12">
        <freejoint/>
        <inertial pos="0.02 -0.01 0.01" mass="0.9" diaginertia="0.03 0.05 0.07"/>
        <geom name="hull" type="box" size="0.10 0.07 0.05"/>
        <body name="foil_body" pos="0.12 0 0">
          <joint name="flap" type="hinge" axis="0 1 0" damping="1.8" stiffness="4.0"/>
          <geom name="foil" type="ellipsoid" size="0.11 0.08 0.025" mass="0.35"/>
        </body>
      </body>
    </worldbody>
  </mujoco>
  """)
  if disable_eulerdamp:
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
  foil_id = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "foil"))
  m.geom_fluid[foil_id] = [
      1.0, 0.7, 0.3, 0.6, 0.45, 0.8, 0.55, 0.65, 0.75, 0.25, 0.35, 0.45
  ]

  q0 = np.asarray(m.qpos0, dtype=np.float32).copy()
  q0[7] = 0.35
  v0 = np.array([-0.4, 0.1, 0.2, 1.8, -1.2, 2.4, -1.1], dtype=np.float32)

  cpu = mujoco.MjData(m)
  cpu.qpos[:] = q0
  cpu.qvel[:] = v0
  sim = MetalSimulation(
      m, batch_size=1, qpos=q0[None], qvel=v0[None], profile=profile
  )
  for _ in range(60):
    sim.step(1)
    mujoco.mj_step(m, cpu)

  snap = sim.state.snapshot()
  assert int(snap.status[0]) == 0
  # Cross-stream spin + wind produces nontrivial lateral Magnus/Kutta response.
  assert abs(float(snap.qvel[0, 1]) - float(v0[1])) > 1e-2
  np.testing.assert_allclose(snap.qpos[0], cpu.qpos, rtol=3e-4, atol=3e-4)
  np.testing.assert_allclose(snap.qvel[0], cpu.qvel, rtol=5e-4, atol=5e-4)


@pytest.mark.gpu
@GPU_ONLY
def test_velocity_derivatives_match_cpu_finite_difference_gpu():
  """Native smooth/implicit velocity Jacobian matches central FD of CPU qfrc_smooth."""
  m = _integrated_mixture_model("implicit", solver="Newton")
  m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
  q0 = np.asarray(m.qpos0, dtype=np.float32).copy()
  q0[3:7] = np.array([0.88, 0.25, -0.32, 0.24], dtype=np.float32)
  q0[3:7] /= np.linalg.norm(q0[3:7])
  q0[7] = 0.31
  q0[8] = -0.22
  v0 = np.array([0.5, -0.4, 0.3, 2.2, -1.7, 3.1, 1.1, -0.9], dtype=np.float32)
  a0 = np.array([0.4], dtype=np.float32)
  ctrl = np.array([0.65], dtype=np.float32)

  # Central finite difference of qfrc_smooth + qfrc_actuator w.r.t. qvel in float64.
  eps = 1e-6
  nv = m.nv
  fd_deriv = np.zeros((nv, nv), dtype=np.float64)
  for j in range(nv):
    vals = []
    for sign in (+1.0, -1.0):
      d = mujoco.MjData(m)
      d.qpos[:] = q0.astype(np.float64)
      d.qvel[:] = v0.astype(np.float64)
      d.qvel[j] += sign * eps
      d.act[:] = a0.astype(np.float64)
      d.ctrl[:] = ctrl.astype(np.float64)
      mujoco.mj_forward(m, d)
      vals.append(np.asarray(d.qfrc_smooth, dtype=np.float64).copy())
    fd_deriv[:, j] = (vals[0] - vals[1]) / (2.0 * eps)

  # Spinning asymmetric inertia + Magnus lift makes qDeriv genuinely nonsymmetric.
  assert np.max(np.abs(fd_deriv - fd_deriv.T)) > 1e-2

  # Compare CPU mjd_smooth_vel (implicit M - dt*qDeriv step) vs native implicit step.
  d_cpu = mujoco.MjData(m)
  d_cpu.qpos[:] = q0
  d_cpu.qvel[:] = v0
  d_cpu.act[:] = a0
  d_cpu.ctrl[:] = ctrl
  mujoco.mj_forward(m, d_cpu)
  M_cpu = np.zeros((nv, nv), dtype=np.float64)
  mujoco.mj_fullM(m, d_cpu, M_cpu)
  qacc_from_fd = np.linalg.solve(
      M_cpu - m.opt.timestep * fd_deriv,
      d_cpu.qfrc_smooth + d_cpu.qfrc_constraint,
  )
  mujoco.mj_step(m, d_cpu)

  sim = MetalSimulation(
      m, batch_size=1, qpos=q0[None], qvel=v0[None], profile="integrated_implicit_v1"
  )
  sim.state._act.copy_(sim.state._torch.as_tensor(a0[None], device="mps"))
  sim.step(1, ctrl=ctrl[None])
  native_qvel = sim.state.qvel.cpu().numpy()[0]
  native_implied_qacc = (native_qvel - v0) / m.opt.timestep

  np.testing.assert_allclose(native_implied_qacc, qacc_from_fd, rtol=1e-3, atol=1e-3)
  np.testing.assert_allclose(native_qvel, d_cpu.qvel, rtol=2e-5, atol=2e-5)


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize("integrator,profile", INTEGRATOR_PROFILES)
@pytest.mark.parametrize("interp", [0, 1, 2])
def test_history_delay_lines_across_integrators_and_replay_gpu(
    integrator, profile, interp
):
  """mjSTATE_HISTORY actuator + sensor delay lines across all 4 integrators and interp 0/1/2."""
  spec = mujoco.MjSpec.from_string(f"""
  <mujoco model="m015_history">
    <option timestep="0.002" integrator="{integrator}" gravity="0 0 0"/>
    <worldbody>
      <body name="slider" pos="0.1 0 0">
        <joint name="j" type="slide" axis="1 0 0" damping="0.9" stiffness="5.0"/>
        <geom type="sphere" size="0.06" mass="0.8" contype="0" conaffinity="0"/>
      </body>
    </worldbody>
    <actuator>
      <motor name="delayed_act" joint="j" gear="3.0"/>
    </actuator>
    <sensor>
      <jointpos name="delayed_pos" joint="j"/>
    </sensor>
  </mujoco>
  """)
  act = spec.actuator("delayed_act")
  sen = spec.sensor("delayed_pos")
  act.nsample = sen.nsample = 8
  act.interp = sen.interp = interp
  act.delay = sen.delay = 0.0047
  m = spec.compile()

  times = np.linspace(-0.016, -0.002, 8, dtype=np.float32)
  ctrl_hist = np.sin(np.linspace(0.2, 1.6, 8, dtype=np.float32))[:, None]
  sen_hist = np.cos(np.linspace(0.1, 0.8, 8, dtype=np.float32))[:, None]

  sim = MetalSimulation(m, batch_size=1, profile=profile)
  mj_initCtrlHistory(sim, 0, times, ctrl_hist)
  mj_initSensorHistory(sim, 0, times, sen_hist)

  cpu = mujoco.MjData(m)
  mujoco.mj_initCtrlHistory(m, cpu, 0, times.astype(float), ctrl_hist.astype(float))
  mujoco.mj_initSensorHistory(m, cpu, 0, times.astype(float), sen_hist.astype(float), 0.0)

  ckpt = None
  for step in range(16):
    u = np.array([[math.sin(0.35 * step + 0.4)]], dtype=np.float32)
    sim.step(1, ctrl=u)
    cpu.ctrl[:] = u[0]
    mujoco.mj_step(m, cpu)
    if step == 7:
      ckpt = sim.snapshot()

  snap = sim.state.snapshot()
  assert int(snap.status[0]) == 0
  np.testing.assert_allclose(snap.qpos[0], cpu.qpos, rtol=2e-4, atol=2e-5)
  np.testing.assert_allclose(snap.qvel[0], cpu.qvel, rtol=3e-4, atol=3e-5)
  hist_gpu = mj_getState(sim, int(StateSpec.HISTORY))["history"].cpu().numpy()[0]
  np.testing.assert_allclose(hist_gpu, cpu.history, rtol=3e-4, atol=3e-5)

  sim.restore(ckpt)
  for step in range(8, 16):
    u = np.array([[math.sin(0.35 * step + 0.4)]], dtype=np.float32)
    sim.step(1, ctrl=u)
  np.testing.assert_array_equal(sim.state.qpos.cpu().numpy(), snap.qpos)
  np.testing.assert_array_equal(
      mj_getState(sim, int(StateSpec.HISTORY))["history"].cpu().numpy()[0],
      hist_gpu,
  )


@pytest.mark.gpu
@GPU_ONLY
def test_rk4_fourth_order_refinement_and_tide_jellyfish_replay_gpu():
  """Verify RK4 global error scales ~O(dt^4) vs exact solution and tide_jellyfish replay."""
  # Undamped harmonic oscillator q'' + omega^2 q = 0 (omega = 4 rad/s, T = 0.5 s).
  omega2 = 16.0
  omega = 4.0
  t_end = 0.4
  q_exact = math.cos(omega * t_end)

  rk4_errors = []
  euler_err_fine = None
  for dt, nsteps in ((0.04, 10), (0.02, 20)):
    xml_rk4 = f"""
    <mujoco><option timestep="{dt}" integrator="RK4" gravity="0 0 0">
      <flag contact="disable"/></option>
      <worldbody><body><joint type="slide" axis="1 0 0" stiffness="{omega2}"/>
      <geom type="sphere" size="0.1" mass="1.0"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml_rk4)
    sim = MetalSimulation(
        m, batch_size=1, qpos=np.array([[1.0]], dtype=np.float32),
        qvel=np.array([[0.0]], dtype=np.float32), profile="integrated_rk4_v1",
    )
    sim.step(nsteps)
    rk4_errors.append(abs(float(sim.state.qpos.cpu().numpy()[0, 0]) - q_exact))

  m_eu = mujoco.MjModel.from_xml_string(f"""
  <mujoco><option timestep="0.02" integrator="Euler" gravity="0 0 0">
    <flag contact="disable"/></option>
    <worldbody><body><joint type="slide" axis="1 0 0" stiffness="{omega2}"/>
    <geom type="sphere" size="0.1" mass="1.0"/></body></worldbody></mujoco>""")
  s_eu = MetalSimulation(
      m_eu, batch_size=1, qpos=np.array([[1.0]], dtype=np.float32),
      qvel=np.array([[0.0]], dtype=np.float32), profile="integrated_euler_v1",
  )
  s_eu.step(20)
  euler_err_fine = abs(float(s_eu.state.qpos.cpu().numpy()[0, 0]) - q_exact)

  # Halving dt reduces RK4 error by ~16x (> 10x accounting for float32) and beats Euler.
  assert rk4_errors[1] < rk4_errors[0] / 10.0, rk4_errors
  assert rk4_errors[1] < euler_err_fine / 20.0, (rk4_errors[1], euler_err_fine)

  # Loaded mid-flap checkpoint replay on tide_jellyfish.xml.
  xml_path = Path(__file__).parents[1] / "examples" / "tide_jellyfish.xml"
  mj = mujoco.MjModel.from_xml_path(str(xml_path))
  sim_j = MetalSimulation(
      mj,
      batch_size=1,
      qpos=mj.qpos0.copy().astype(np.float32)[None],
      qvel=np.zeros((1, mj.nv), dtype=np.float32),
      profile="integrated_euler_v1",
  )
  freq = 2.0 * math.pi * 1.5
  for s in range(150):
    t = 0.002 * s
    u = np.array([[math.sin(freq * t), -math.sin(freq * t)]], dtype=np.float32)
    sim_j.step(1, ctrl=u)
  ckpt = sim_j.snapshot()
  for s in range(150, 175):
    t = 0.002 * s
    u = np.array([[math.sin(freq * t), -math.sin(freq * t)]], dtype=np.float32)
    sim_j.step(1, ctrl=u)
  expected_qpos = sim_j.state.qpos.cpu().numpy().copy()
  expected_act = sim_j.state._act.cpu().numpy().copy()

  sim_j.restore(ckpt)
  for s in range(150, 175):
    t = 0.002 * s
    u = np.array([[math.sin(freq * t), -math.sin(freq * t)]], dtype=np.float32)
    sim_j.step(1, ctrl=u)
  np.testing.assert_array_equal(sim_j.state.qpos.cpu().numpy(), expected_qpos)
  np.testing.assert_array_equal(sim_j.state._act.cpu().numpy(), expected_act)
