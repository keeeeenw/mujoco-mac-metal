# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""End-to-end Milestone 019 qualification: stage APIs, FD, callbacks, and bundled plugins."""

from __future__ import annotations

import os

import mujoco
import numpy as np
import pytest


@pytest.fixture(scope="module", autouse=True)
def _load_bundled_plugins():
    assert mujoco.__version__ == "3.10.0"
    mujoco.mj_loadAllPluginLibraries(mujoco.PLUGINS_DIR)


_WORKCELL_STAGE_XML = """
<mujoco model="stage_closed_loop_019">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="Euler" cone="elliptic" solver="Newton">
    <flag energy="enable" fwdinv="enable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="0.8 0.005 0.0001"/>
    <body name="target" mocap="true" pos="0.25 0.0 0.45">
      <geom type="sphere" size="0.02" contype="0" conaffinity="0" rgba="0.2 0.8 0.4 0.5"/>
    </body>
    <body name="base_arm" pos="0 0 0.35">
      <joint name="shoulder" type="hinge" axis="0 1 0" damping="0.4"/>
      <geom name="upper_link" type="capsule" fromto="0 0 0 0.22 0 0" size="0.03" mass="0.8"/>
      <body name="forearm" pos="0.22 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0" damping="0.25"/>
        <geom name="fore_link" type="capsule" fromto="0 0 0 0.18 0 -0.10" size="0.025" mass="0.5"/>
        <site name="tip" pos="0.18 0 -0.10" size="0.015"/>
      </body>
    </body>
    <body name="puck" pos="0.34 0 0.04">
      <freejoint name="puck_free"/>
      <geom name="puck_geom" type="sphere" size="0.04" mass="0.3" friction="0.7 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_motor" joint="shoulder" gear="12" ctrllimited="true" ctrlrange="-5 5"/>
    <motor name="elbow_motor" joint="elbow" gear="8" ctrllimited="true" ctrlrange="-5 5"/>
  </actuator>
  <sensor>
    <framepos name="tip_pos" objtype="site" objname="tip"/>
    <framelinvel name="tip_vel" objtype="site" objname="tip"/>
    <accelerometer name="tip_acc" site="tip"/>
    <force name="tip_force" site="tip"/>
  </sensor>
</mujoco>
"""


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("MUJOCO_METAL_RUN_GPU") != "1", reason="GPU qualification opt-in")
def test_closed_loop_step1_inverse_feedback_step2_and_replay_gpu():
    torch = pytest.importorskip("torch")
    from mujoco_metal import MetalSimulation
    from mujoco_metal.native_api import (
        mj_compareFwdInv,
        mj_contactForce,
        mj_forwardSkip,
        mj_inverse,
        mj_inverseSkip,
        mj_mulJacTVec,
        mj_mulJacVec,
        mj_rne,
        mj_rnePostConstraint,
        mj_step1,
        mj_step2,
    )

    model = mujoco.MjModel.from_xml_string(_WORKCELL_STAGE_XML)
    qpos0 = np.stack([model.qpos0.astype(np.float32), model.qpos0.astype(np.float32)], axis=0)
    qpos0[0, 0] = np.float32(0.35)
    qpos0[1, 0] = np.float32(0.20)
    qvel0 = np.zeros((2, model.nv), dtype=np.float32)
    qvel0[0, 0] = np.float32(-0.15)
    qvel0[1, 1] = np.float32(0.10)

    sim = MetalSimulation(model, batch_size=2, qpos=qpos0, qvel=qvel0, profile="integrated_scalable_v1")
    refs = []
    for b in range(2):
        d = mujoco.MjData(model)
        d.qpos[:] = qpos0[b].astype(np.float64)
        d.qvel[:] = qvel0[b].astype(np.float64)
        refs.append(d)

    checkpoint = None
    for step_idx in range(12):
        mj_step1(sim)
        for d in refs:
            mujoco.mj_step1(model, d)

        sens = sim.step_sensordata()
        for b, d in enumerate(refs):
            np.testing.assert_allclose(sens[b, :6], d.sensordata[:6], rtol=2e-4, atol=2e-4)

        # Closed-loop feedback computed directly from GPU stage tensors between step1 and step2
        sens_gpu = sim.sensor_values()
        tip_pos = sens_gpu[:, 0:3]
        tip_vel = sens_gpu[:, 3:6]
        ctrl_gpu = torch.clamp(2.5 * (0.25 - tip_pos[:, :2]) - 0.4 * tip_vel[:, :2], -4.0, 4.0)
        ctrl_np = ctrl_gpu.detach().cpu().numpy()
        for b, d in enumerate(refs):
            d.ctrl[:] = ctrl_np[b].astype(np.float64)

        mj_step2(sim, ctrl=ctrl_gpu)
        for d in refs:
            mujoco.mj_step2(model, d)

        if step_idx == 5:
            checkpoint = sim.snapshot()

    # Verify inverse / RNE / Jacobian / contact-force queries at final state
    fwd = mj_forwardSkip(sim, mujoco.mjtStage.mjSTAGE_NONE)
    rec = fwd["record"]
    for d in refs:
        mujoco.mj_forward(model, d)

    qacc_cur = fwd["qacc"].clone()
    qfrc_inv = mj_inverse(sim, qacc=qacc_cur).detach().cpu().numpy()
    qfrc_inv_skip = mj_inverseSkip(
        sim, mujoco.mjtStage.mjSTAGE_POS, record=rec, qacc=qacc_cur
    ).detach().cpu().numpy()
    np.testing.assert_allclose(qfrc_inv_skip, qfrc_inv, rtol=1e-5, atol=1e-5)

    fwdinv = mj_compareFwdInv(sim, record=rec, forward_result=fwd).detach().cpu().numpy()
    assert np.all(np.isfinite(fwdinv))
    assert float(np.max(fwdinv)) < 5e-3

    rne_bias = mj_rne(sim, flg_acc=0).detach().cpu().numpy()
    cfrc_bundle = mj_rnePostConstraint(sim, forward_result=fwd, qacc=qacc_cur)
    cfrc_int_np = cfrc_bundle["cfrc_int"].detach().cpu().numpy()
    cfrc_ext_np = cfrc_bundle["cfrc_ext"].detach().cpu().numpy()
    cforce0 = mj_contactForce(sim, 0, record=rec).detach().cpu().numpy()
    assert cforce0.shape == (2, 6)

    vec_nv = torch.ones((2, model.nv), dtype=torch.float32, device="mps") * 0.25
    jv = mj_mulJacVec(sim, vec_nv, record=rec)
    jtv = mj_mulJacTVec(sim, jv, record=rec)
    assert jtv.shape == (2, model.nv)

    for b, d in enumerate(refs):
        mujoco.mj_inverse(model, d)
        np.testing.assert_allclose(qfrc_inv[b], d.qfrc_inverse, rtol=2e-3, atol=2e-3)
        rne_cpu = np.zeros(model.nv, dtype=np.float64)
        mujoco.mj_rne(model, d, 0, rne_cpu)
        np.testing.assert_allclose(rne_bias[b], rne_cpu, rtol=2e-4, atol=2e-4)
        mujoco.mj_rnePostConstraint(model, d)
        np.testing.assert_allclose(cfrc_int_np[b], d.cfrc_int, rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(cfrc_ext_np[b], d.cfrc_ext, rtol=2e-3, atol=2e-3)

    # Verify bitwise deterministic checkpoint replay under closed-loop step1/step2
    final_snap = sim.state.snapshot()
    sim.restore(checkpoint)
    for _ in range(6):
        mj_step1(sim)
        sens_gpu = sim.sensor_values()
        tip_pos = sens_gpu[:, 0:3]
        tip_vel = sens_gpu[:, 3:6]
        ctrl_gpu = torch.clamp(2.5 * (0.25 - tip_pos[:, :2]) - 0.4 * tip_vel[:, :2], -4.0, 4.0)
        mj_step2(sim, ctrl=ctrl_gpu)
    replay_snap = sim.state.snapshot()
    np.testing.assert_array_equal(replay_snap.qpos, final_snap.qpos)
    np.testing.assert_array_equal(replay_snap.qvel, final_snap.qvel)


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("MUJOCO_METAL_RUN_GPU") != "1", reason="GPU qualification opt-in")
def test_finite_difference_derivatives_and_fail_closed_callbacks_gpu():
    pytest.importorskip("torch")
    from mujoco_metal import MetalSimulation
    from mujoco_metal.native_api import (
        mjd_inverseFD,
        mjd_stepFD,
        mjd_transitionFD,
    )

    xml = """
    <mujoco model="fd_qual_019">
      <option timestep="0.005" integrator="Euler"/>
      <worldbody>
        <body name="link" pos="0 0 0.5">
          <joint name="h" type="hinge" axis="0 1 0" stiffness="3.0" damping="0.3"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="0.6"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="m" joint="h" gear="2.0"/>
      </actuator>
      <sensor>
        <jointpos joint="h"/>
        <jointvel joint="h"/>
      </sensor>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    qpos = np.array([[0.25]], dtype=np.float32)
    qvel = np.array([[-0.1]], dtype=np.float32)
    sim = MetalSimulation(model, batch_size=1, qpos=qpos, qvel=qvel, profile="integrated_euler_v1")

    step_fd = mjd_stepFD(sim, eps=1e-4, flg_centered=True)
    trans_fd = mjd_transitionFD(sim, eps=1e-4, flg_centered=True)
    inv_fd = mjd_inverseFD(sim, eps=1e-4, flg_actuation=True)

    d = mujoco.MjData(model)
    d.qpos[:] = qpos[0].astype(np.float64)
    d.qvel[:] = qvel[0].astype(np.float64)
    A_cpu = np.zeros((2 * model.nv + model.na, 2 * model.nv + model.na), dtype=np.float64)
    B_cpu = np.zeros((2 * model.nv + model.na, model.nu), dtype=np.float64)
    C_cpu = np.zeros((model.nsensordata, 2 * model.nv + model.na), dtype=np.float64)
    D_cpu = np.zeros((model.nsensordata, model.nu), dtype=np.float64)
    mujoco.mjd_transitionFD(model, d, 1e-4, 1, A_cpu, B_cpu, C_cpu, D_cpu)

    np.testing.assert_allclose(trans_fd["A"][0].detach().cpu().numpy(), A_cpu, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(trans_fd["B"][0].detach().cpu().numpy(), B_cpu, rtol=5e-3, atol=5e-3)
    assert step_fd["DyDq"].shape[0] == 1
    assert inv_fd["DfDq"].shape == (1, model.nv, model.nv)

    # Host global Python callbacks must fail closed rather than silently running on CPU
    old_cb = mujoco.get_mjcb_control()
    try:
        mujoco.set_mjcb_control(lambda m, data: None)
        with pytest.raises((NotImplementedError, ValueError, RuntimeError)):
            MetalSimulation(model, batch_size=1, profile="integrated_euler_v1")
    finally:
        mujoco.set_mjcb_control(old_cb)


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("MUJOCO_METAL_RUN_GPU") != "1", reason="GPU qualification opt-in")
def test_all_eight_bundled_plugins_gpu_parity_and_replay():
    pytest.importorskip("torch")
    from mujoco_metal import MetalSimulation
    from test_bundled_plugins_019 import _mixed_plugin_model

    # 1. Mixed cable + PID + touch_grid model on GPU + checkpoint replay
    mixed_model = _mixed_plugin_model("Euler")
    qpos0 = mixed_model.qpos0.astype(np.float32)[None, :]
    qvel0 = np.zeros((1, mixed_model.nv), dtype=np.float32)
    sim = MetalSimulation(
        mixed_model, batch_size=1, qpos=qpos0, qvel=qvel0, profile="integrated_scalable_v1"
    )
    cpu_data = mujoco.MjData(mixed_model)
    for _ in range(5):
        sim.step()
        mujoco.mj_step(mixed_model, cpu_data)
    ckpt = sim.snapshot()
    for _ in range(5):
        sim.step()
        mujoco.mj_step(mixed_model, cpu_data)
    end_snap = sim.state.snapshot()
    np.testing.assert_allclose(end_snap.qpos[0], cpu_data.qpos, rtol=2e-3, atol=2e-3)
    sim.restore(ckpt)
    for _ in range(5):
        sim.step()
    replay_snap = sim.state.snapshot()
    np.testing.assert_array_equal(replay_snap.qpos, end_snap.qpos)
    np.testing.assert_array_equal(replay_snap.qvel, end_snap.qvel)

    # 2. All 5 bundled SDF plugins (bolt, bowl, gear, nut, torus) on GPU
    for sdf_kind in ("bolt", "bowl", "gear", "nut", "torus"):
        sdf_xml = f"""
        <mujoco model="sdf_{sdf_kind}_019">
          <option timestep="0.002" integrator="Euler" sdf_iterations="10" sdf_initpoints="20"/>
          <extension>
            <plugin plugin="mujoco.sdf.{sdf_kind}">
              <instance name="shape"/>
            </plugin>
          </extension>
          <asset>
            <mesh name="shape_mesh">
              <plugin instance="shape"/>
            </mesh>
          </asset>
          <worldbody>
            <geom name="fixture" type="sdf" mesh="shape_mesh" pos="0 0 0">
              <plugin instance="shape"/>
            </geom>
            <body name="probe" pos="0.02 0.0 0.22">
              <freejoint/>
              <geom type="sphere" size="0.03" mass="0.2"/>
            </body>
          </worldbody>
        </mujoco>
        """
        sdf_model = mujoco.MjModel.from_xml_string(sdf_xml)
        sdf_sim = MetalSimulation(sdf_model, batch_size=1, profile="integrated_euler_v1")
        for _ in range(4):
            status = sdf_sim.step().detach().cpu().numpy()
            np.testing.assert_array_equal(status, [0])
        assert np.all(np.isfinite(sdf_sim.state.snapshot().qpos))
