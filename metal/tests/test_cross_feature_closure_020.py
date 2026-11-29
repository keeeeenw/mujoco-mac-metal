# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Milestone 020 cross-feature closure: mixed-feature stress fixtures & checkpoint replay."""

from __future__ import annotations

import os

import mujoco
import numpy as np
import pytest

GPU_ONLY = pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1",
    reason="requires explicit GPU qualification slot",
)


@pytest.fixture(scope="module", autouse=True)
def _load_bundled_plugins():
  mujoco.mj_loadAllPluginLibraries(mujoco.PLUGINS_DIR)


def _step_and_assert_parity_with_replay(
    xml: str,
    *,
    steps: int = 20,
    ckpt_step: int = 8,
    batch_size: int = 2,
    profile: str = "integrated_scalable_v1",
    qpos_atol: float = 2e-3,
    qvel_atol: float = 2e-2,
    sensor_atol: float = 2e-2,
):
  from mujoco_metal.simulation import MetalSimulation, _model_component_capacity_limits

  model = mujoco.MjModel.from_xml_string(xml)
  limits = _model_component_capacity_limits(model, batch_size)
  qpos0 = np.repeat(model.qpos0[None, :].astype(np.float32), batch_size, axis=0)
  qvel0 = np.zeros((batch_size, model.nv), dtype=np.float32)
  if model.nv > 0:
    for w in range(batch_size):
      qvel0[w, 0] = np.float32(0.05 * (w + 1))

  sim = MetalSimulation(
      model,
      batch_size=batch_size,
      qpos=qpos0,
      qvel=qvel0,
      profile=profile,
      limits=limits,
  )
  refs = []
  for w in range(batch_size):
    d = mujoco.MjData(model)
    d.qpos[:] = qpos0[w]
    d.qvel[:] = qvel0[w]
    refs.append(d)

  ckpt = None
  ctrl_log = []
  for s in range(steps):
    if s == ckpt_step:
      ckpt = sim.snapshot()
    ctrl = None
    if model.nu > 0:
      ctrl = np.full(
          (batch_size, model.nu),
          0.15 * np.sin(0.2 * s),
          dtype=np.float32,
      )
      if s >= ckpt_step:
        ctrl_log.append(ctrl.copy())
    st = sim.step(1, ctrl=ctrl)
    assert st.detach().cpu().numpy().tolist() == [0] * batch_size
    for w, d in enumerate(refs):
      if ctrl is not None:
        d.ctrl[:] = ctrl[w]
      mujoco.mj_step(model, d)

  snap = sim.state.snapshot()
  sens = sim.step_sensordata() if model.nsensordata > 0 else None
  for w, d in enumerate(refs):
    np.testing.assert_allclose(snap.qpos[w], d.qpos, rtol=2e-3, atol=qpos_atol)
    np.testing.assert_allclose(snap.qvel[w], d.qvel, rtol=5e-3, atol=qvel_atol)
    if sens is not None:
      np.testing.assert_allclose(
          sens[w], d.sensordata, rtol=5e-3, atol=sensor_atol
      )

  end_snap = sim.state.snapshot()
  sim.restore(ckpt)
  for idx in range(ckpt_step, steps):
    ctrl = ctrl_log[idx - ckpt_step] if model.nu > 0 else None
    sim.step(1, ctrl=ctrl)
  replay_snap = sim.state.snapshot()
  np.testing.assert_array_equal(replay_snap.qpos, end_snap.qpos)
  np.testing.assert_array_equal(replay_snap.qvel, end_snap.qvel)


@pytest.mark.gpu
@GPU_ONLY
@pytest.mark.parametrize(
    "integrator,solver",
    [
        ("Euler", "Newton"),
        ("implicitfast", "CG"),
        ("Euler", "PGS"),
    ],
)
def test_closure_articulated_sdf_mesh_hfield_pid_touch_optical_gpu(
    integrator: str, solver: str
):
  """Cross-feature fixture 1-3: SDF + mesh + hfield + PID + touch_grid + depth across solvers/integrators."""
  xml = f"""
  <mujoco model="closure_workcell_{integrator}_{solver}">
    <option timestep="0.002" integrator="{integrator}" solver="{solver}"
            cone="elliptic" iterations="180" ls_iterations="30" tolerance="1e-8"
            density="1.2" viscosity="0.00002" sdf_iterations="6" sdf_initpoints="6">
      <flag energy="enable" fwdinv="enable"/>
    </option>
    <extension>
      <plugin plugin="mujoco.pid">
        <instance name="pid0">
          <config key="kp" value="25"/>
          <config key="ki" value="4"/>
          <config key="kd" value="2"/>
          <config key="imax" value="0.5"/>
          <config key="slewmax" value="10"/>
        </instance>
      </plugin>
      <plugin plugin="mujoco.sdf.torus">
        <instance name="ring0">
          <config key="radius1" value="0.07"/>
          <config key="radius2" value="0.022"/>
        </instance>
      </plugin>
      <plugin plugin="mujoco.sensor.touch_grid"/>
    </extension>
    <asset>
      <mesh name="ring_mesh"><plugin instance="ring0"/></mesh>
      <mesh name="prism_mesh"
            vertex="-0.04 -0.04 0  0.04 -0.04 0  0.04 0.04 0  -0.04 0.04 0
                    -0.02 -0.02 0.05  0.02 -0.02 0.05  0.02 0.02 0.05  -0.02 0.02 0.05"/>
      <hfield name="pad_hf" nrow="4" ncol="4" size="0.2 0.2 0.015 0.02"
              elevation="0.1 0.2 0.2 0.1  0.2 0.0 0.0 0.2  0.2 0.0 0.0 0.2  0.1 0.2 0.2 0.1"/>
    </asset>
    <worldbody>
      <geom name="floor" type="plane" size="2 2 0.05" contype="1" conaffinity="1"/>
      <geom name="sdf_anvil" type="sphere" pos="0.0 0.0 -0.18" size="0.20" contype="2" conaffinity="2"/>
      <geom name="hf_geom" type="hfield" hfield="pad_hf" pos="0.35 0 0" condim="1" contype="1" conaffinity="1"/>
      <camera name="top_cam" pos="0.1 0 0.85" resolution="8 6" fovy="50"/>
      <body name="ring_body" pos="0.05 0.02 0.04" euler="14 8 0">
        <freejoint/>
        <geom name="ring_sdf" type="sdf" mesh="ring_mesh" mass="0.3" group="3" contype="2" conaffinity="2"><plugin instance="ring0"/></geom>
      </body>
      <body name="prism_body" pos="0.35 0.0 0.04">
        <freejoint/>
        <geom name="prism_geom" type="mesh" mesh="prism_mesh" mass="0.25" condim="1" contype="1" conaffinity="1"/>
      </body>
      <body name="slider_arm" pos="-0.11 0 0.05">
        <joint name="j_slide" type="slide" axis="1 0 0" damping="1.0" limited="true" range="-0.2 0.2"/>
        <geom name="arm_box" type="box" size="0.04 0.04 0.04" mass="0.4" contype="2" conaffinity="2"/>
        <site name="touch_site" pos="0.04 0 0" size="0.03 0.03 0.03"/>
      </body>
    </worldbody>
    <actuator>
      <plugin name="pid_act" joint="j_slide" plugin="mujoco.pid" instance="pid0" actdim="2"/>
    </actuator>
    <sensor>
      <jointpos name="s_pos" joint="j_slide"/>
      <jointvel name="s_vel" joint="j_slide"/>
      <rangefinder name="s_depth" camera="top_cam" data="depth"/>
      <plugin name="s_touch" plugin="mujoco.sensor.touch_grid" objtype="site" objname="touch_site">
        <config key="nchannel" value="3"/>
        <config key="size" value="2 2"/>
        <config key="fov" value="100 60"/>
        <config key="gamma" value="0.2"/>
      </plugin>
    </sensor>
  </mujoco>
  """
  prof = (
      "integrated_implicitfast_v1"
      if integrator == "implicitfast"
      else "integrated_scalable_v1"
  )
  _step_and_assert_parity_with_replay(xml, steps=18, ckpt_step=7, profile=prof)


@pytest.mark.gpu
@GPU_ONLY
def test_closure_scalable_csr_sleep_flex_equality_tendon_gpu():
  """Cross-feature fixture 4: nv > 64 CSR Jacobian + sleep/wake + flex cable + tendons + equality."""
  sliders = "".join(
      f'<body name="s{i}" pos="{0.06 * i:.3f} -0.8 0.2" sleep="allowed">'
      f'<joint name="js{i}" type="slide" axis="0 1 0" damping="2.5"/>'
      '<geom type="sphere" size="0.02" mass="0.15" contype="0" conaffinity="0"/>'
      "</body>"
      for i in range(45)
  )
  xml = f"""
  <mujoco model="closure_scalable_sleep_flex">
    <option timestep="0.002" solver="Newton" jacobian="auto" sleep_tolerance="0.06">
      <flag sleep="enable" energy="enable"/>
    </option>
    <worldbody>
      <geom name="floor" type="plane" size="3 3 0.05"/>
      {sliders}
      <body name="anchor_post" pos="0 0 0.8">
        <geom type="sphere" size="0.02" contype="0" conaffinity="0"/>
      </body>
      <body name="pendulum_link" pos="0 0 0.6" sleep="never">
        <joint name="j_pend" type="hinge" axis="0 1 0" damping="0.3" stiffness="2.0"/>
        <geom type="capsule" fromto="0 0 0 0.18 0 -0.18" size="0.025" mass="0.4"/>
        <site name="pend_tip" pos="0.18 0 -0.18"/>
      </body>
      <flexcomp name="flex_cord" type="grid" count="7 1 1" spacing="0.05 0.05 0.05"
                pos="-0.3 0.2 0.9" dim="1" radius="0.01" mass="0.14">
        <contact contype="0" conaffinity="0"/>
        <edge stiffness="35" damping="1.2"/>
        <pin id="0"/>
      </flexcomp>
      <body name="eq_follower" pos="0 0.25 0.6" sleep="never">
        <joint name="j_foll" type="hinge" axis="0 1 0" damping="0.3"/>
        <geom type="sphere" size="0.025" mass="0.2" contype="0" conaffinity="0"/>
      </body>
    </worldbody>
    <equality>
      <joint joint1="j_pend" joint2="j_foll" polycoef="0 1 0 0 0"/>
    </equality>
    <tendon>
      <fixed name="t_fix" stiffness="3.0" damping="0.4">
        <joint joint="j_pend" coef="1.0"/>
      </fixed>
    </tendon>
    <actuator>
      <general name="pend_servo" joint="j_pend" dyntype="filterexact"
               gaintype="fixed" biastype="affine" dynprm="0.04" gainprm="15" biasprm="0 -15 -2"/>
    </actuator>
    <sensor>
      <framepos name="tip_p" objtype="site" objname="pend_tip"/>
      <framelinvel name="tip_v" objtype="site" objname="pend_tip"/>
    </sensor>
  </mujoco>
  """
  _step_and_assert_parity_with_replay(xml, steps=20, ckpt_step=8)


@pytest.mark.gpu
@GPU_ONLY
def test_closure_cable_elasticity_plugin_and_stage_inverse_gpu():
  """Cross-feature fixture 5: bundled mujoco.elasticity.cable + stage inverse & contact force."""
  from mujoco_metal import MetalSimulation
  from mujoco_metal.native_api import (
      mj_compareFwdInv,
      mj_forwardSkip,
      mj_inverse,
      mj_rnePostConstraint,
      mj_step1,
      mj_step2,
  )

  xml = """
  <mujoco model="closure_cable_plugin_inverse">
    <option timestep="0.002" integrator="Euler" solver="Newton" cone="elliptic">
      <flag energy="enable" fwdinv="enable"/>
    </option>
    <extension>
      <plugin plugin="mujoco.elasticity.cable">
        <instance name="elastic_rod">
          <config key="twist" value="600"/>
          <config key="bend" value="900"/>
          <config key="flat" value="false"/>
        </instance>
      </plugin>
    </extension>
    <worldbody>
      <geom name="floor" type="plane" size="2 2 0.05"/>
      <body name="B_first" pos="0 0 0.35">
        <freejoint/>
        <geom type="capsule" fromto="0 0 0 0.16 0 0" size="0.02" mass="0.2"/>
        <plugin instance="elastic_rod"/>
        <body name="B_last" pos="0.16 0 0">
          <joint name="j_rod" type="ball" damping="0.2"/>
          <geom type="capsule" fromto="0 0 0 0.16 0 0" size="0.02" mass="0.2"/>
          <plugin instance="elastic_rod"/>
        </body>
      </body>
    </worldbody>
  </mujoco>
  """
  model = mujoco.MjModel.from_xml_string(xml)
  sim = MetalSimulation(model, batch_size=1, profile="integrated_scalable_v1")
  ref = mujoco.MjData(model)
  for _ in range(12):
    mj_step1(sim)
    mj_step2(sim)
    mujoco.mj_step1(model, ref)
    mujoco.mj_step2(model, ref)

  fwd = mj_forwardSkip(sim, mujoco.mjtStage.mjSTAGE_NONE)
  qacc_cur = fwd["qacc"].clone()
  mujoco.mj_forward(model, ref)
  qfrc_inv = mj_inverse(sim, qacc=qacc_cur).detach().cpu().numpy()[0]
  mujoco.mj_inverse(model, ref)
  np.testing.assert_allclose(qfrc_inv, ref.qfrc_inverse, rtol=5e-3, atol=5e-3)
  cfrc_bundle = mj_rnePostConstraint(sim, forward_result=fwd, qacc=qacc_cur)
  mujoco.mj_rnePostConstraint(model, ref)
  np.testing.assert_allclose(
      cfrc_bundle["cfrc_ext"].detach().cpu().numpy()[0],
      ref.cfrc_ext,
      rtol=5e-3,
      atol=5e-3,
  )
  assert np.all(
      np.isfinite(
          mj_compareFwdInv(
              sim, record=fwd["record"], forward_result=fwd
          ).detach().cpu().numpy()
      )
  )
