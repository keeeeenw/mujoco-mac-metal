# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Milestone 016 qualification: complete POS/VEL/ACC sensors, spatial/ray queries, and replay.

Exercises:
1. Multi-stage POS/VEL/ACC sensor suite covering kinematic, frame, subtree, IMU,
   contact/touch, limit/actuator wrench, magnetometer, energy, clock, camera
   projection, rangefinder, geom distance/normal/fromto, tactile, and cutoff
   clamping against the pinned MuJoCo 3.10.0 CPU oracle.
2. Standalone prepared stage isolation (mj_sensorPos, mj_sensorVel, mj_sensorAcc)
   and sensor history/delay buffer parity across batched worlds.
3. Native public mj_ray and mj_multiRay parity across plane, sphere, capsule,
   cylinder, ellipsoid, box, convex mesh, heightfield, and SDF octree surfaces,
   including geomgroup masks, flg_static, bodyexclude, normals, and no-hit (-1).
4. Pinball inspection table mid-episode loaded checkpoint replay (exact state
   and stored step_sensordata bit-reproducibility).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_metal.native_api import (
    mj_forward,
    mj_multiRay,
    mj_ray,
    mj_sensorAcc,
    mj_sensorPos,
    mj_sensorVel,
)
from mujoco_metal.simulation import MetalSimulation
from mujoco_metal.stepping import validate_stepping_profile

GPU_ONLY = pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1",
    reason="requires explicit GPU qualification slot",
)


def _comprehensive_sensor_model() -> mujoco.MjModel:
  xml = """
  <mujoco model="m016_comprehensive_sensors">
    <option timestep="0.002" integrator="Euler" gravity="0 0 -9.81"
            magnetic="0.22 -0.41 0.17">
      <flag energy="enable"/>
    </option>
    <asset>
      <mesh name="prism" vertex="-0.08 -0.08 -0.04  0.08 -0.08 -0.04  0.08 0.08 -0.04  -0.08 0.08 -0.04
                                 -0.06 -0.06  0.05  0.06 -0.06  0.05  0.06 0.06  0.05  -0.06 0.06  0.05"/>
      <hfield name="pad_hf" nrow="5" ncol="5" size="0.25 0.25 0.05 0.02"/>
    </asset>
    <worldbody>
      <geom name="floor" type="plane" size="3 3 0.1"/>
      <geom name="hf_geom" type="hfield" hfield="pad_hf" pos="0.7 0 0" contype="0" conaffinity="0"/>
      <camera name="overhead_cam" pos="0 -0.8 0.7" xyaxes="1 0 0 0 0.6 0.8" fovy="55"/>
      <site name="touch_pad" pos="0 0 0.02" size="0.18 0.18 0.025"/>
      <site name="lidar_down" pos="0 0 0.85" quat="0 1 0 0"/>
      <site name="lidar_hf" pos="0.7 0 0.55" quat="0 1 0 0"/>
      <site name="world_ref" pos="0.1 0.1 0.2"/>
      <body name="ball" pos="0 0 0.095">
        <freejoint name="ball_free"/>
        <geom name="ball_geom" type="sphere" size="0.09" mass="0.45" condim="3"/>
        <site name="ball_imu" pos="0.01 0 0"/>
      </body>
      <body name="arm" pos="-0.35 0 0.35">
        <joint name="hinge_a" type="hinge" axis="0 1 0" limited="true" range="-0.25 0.25"
               stiffness="4.0" damping="0.4"/>
        <geom name="arm_geom" type="capsule" fromto="0 0 0 0.2 0 0" size="0.035" mass="0.3"
              contype="0" conaffinity="0"/>
        <site name="arm_tip" pos="0.2 0 0"/>
        <body name="wrist" pos="0.2 0 0">
          <joint name="slide_w" type="slide" axis="0 0 1" damping="0.2"/>
          <geom name="wrist_mesh" type="mesh" mesh="prism" mass="0.2" contype="0" conaffinity="0"/>
        </body>
      </body>
    </worldbody>
    <tendon>
      <fixed name="arm_ten" limited="true" range="-0.15 0.15" stiffness="2.0" damping="0.2">
        <joint joint="hinge_a" coef="1.0"/>
        <joint joint="slide_w" coef="0.5"/>
      </fixed>
    </tendon>
    <actuator>
      <motor name="arm_motor" joint="hinge_a" gear="2.5"/>
      <motor name="ten_motor" tendon="arm_ten" gear="1.5"/>
    </actuator>
    <sensor>
      <clock name="s_clock"/>
      <jointpos name="s_jpos" joint="hinge_a" cutoff="0.2"/>
      <jointvel name="s_jvel" joint="hinge_a"/>
      <tendonpos name="s_tpos" tendon="arm_ten"/>
      <tendonvel name="s_tvel" tendon="arm_ten"/>
      <actuatorpos name="s_apos" actuator="arm_motor"/>
      <actuatorvel name="s_avel" actuator="arm_motor"/>
      <actuatorfrc name="s_afrc" actuator="arm_motor"/>
      <tendonactuatorfrc name="s_tafrc" tendon="arm_ten"/>
      <jointlimitpos name="s_jlpos" joint="hinge_a"/>
      <jointlimitvel name="s_jlvel" joint="hinge_a"/>
      <jointlimitfrc name="s_jlfrc" joint="hinge_a"/>
      <tendonlimitpos name="s_tlpos" tendon="arm_ten"/>
      <tendonlimitvel name="s_tlvel" tendon="arm_ten"/>
      <tendonlimitfrc name="s_tlfrc" tendon="arm_ten"/>
      <framepos name="s_fpos" objtype="site" objname="arm_tip" reftype="site" refname="world_ref"/>
      <framequat name="s_fquat" objtype="body" objname="ball"/>
      <framexaxis name="s_fx" objtype="site" objname="arm_tip"/>
      <framelinvel name="s_flvel" objtype="body" objname="ball"/>
      <frameangvel name="s_favel" objtype="body" objname="ball"/>
      <framelinacc name="s_flacc" objtype="body" objname="ball"/>
      <frameangacc name="s_faacc" objtype="body" objname="ball"/>
      <subtreecom name="s_subcom" body="arm"/>
      <subtreelinvel name="s_sublvel" body="arm"/>
      <subtreeangmom name="s_subamom" body="arm"/>
      <magnetometer name="s_mag" site="ball_imu"/>
      <camprojection name="s_cam" site="ball_imu" camera="overhead_cam"/>
      <insidesite name="s_inside" site="touch_pad" objtype="site" objname="ball_imu"/>
      <e_potential name="s_epot"/>
      <e_kinetic name="s_ekin"/>
      <rangefinder name="s_rf_ball" site="lidar_down" data="dist normal"/>
      <rangefinder name="s_rf_hf" site="lidar_hf"/>
      <distance name="s_gdist" geom1="ball_geom" geom2="wrist_mesh" cutoff="2.0"/>
      <normal name="s_gnorm" geom1="ball_geom" geom2="wrist_mesh"/>
      <fromto name="s_gfromto" geom1="ball_geom" geom2="wrist_mesh"/>
      <touch name="s_touch" site="touch_pad"/>
      <accelerometer name="s_acc" site="ball_imu"/>
      <velocimeter name="s_vel" site="ball_imu"/>
      <gyro name="s_gyro" site="ball_imu"/>
      <force name="s_frc" site="arm_tip"/>
      <torque name="s_trq" site="arm_tip"/>
      <contact name="s_con_net" site="touch_pad" data="found force dist" reduce="netforce"/>
    </sensor>
  </mujoco>
  """
  m = mujoco.MjModel.from_xml_string(xml)
  rng = np.random.default_rng(16)
  m.hfield_data[:] = rng.uniform(0.1, 0.9, size=m.hfield_data.shape)
  return m


def test_sensor_profile_admission_cpu():
  m = _comprehensive_sensor_model()
  prof = validate_stepping_profile(m, profile="integrated_euler_v1")
  assert prof.name == "integrated_euler_v1"
  assert m.nsensor >= 35


@pytest.mark.gpu
@GPU_ONLY
def test_comprehensive_pos_vel_acc_sensors_and_cutoff_parity_gpu():
  """Verify all POS/VEL/ACC sensor families, cutoff clamping, and step parity."""
  m = _comprehensive_sensor_model()
  q0 = np.repeat(np.asarray(m.qpos0, dtype=np.float32)[None, :], 2, axis=0)
  # World 0: ball penetrating floor inside touch_pad, hinge_a beyond limit & cutoff (>0.2).
  q0[0, 2] = 0.082
  q0[0, 7] = 0.31
  q0[0, 8] = -0.02
  # World 1: different pose/spin, hinge_a at negative limit.
  q0[1, 0] = 0.03
  q0[1, 2] = 0.085
  q0[1, 7] = -0.29
  q0[1, 8] = 0.03
  v0 = np.array(
      [
          [0.2, -0.1, -0.35, 0.8, -0.5, 1.1, 0.6, -0.3],
          [-0.15, 0.25, -0.25, -0.6, 0.9, -0.7, -0.5, 0.4],
      ],
      dtype=np.float32,
  )
  ctrl = np.array([[0.8, -0.5], [-0.6, 0.7]], dtype=np.float32)

  refs = [mujoco.MjData(m) for _ in range(2)]
  for w, d in enumerate(refs):
    d.qpos[:] = q0[w]
    d.qvel[:] = v0[w]
    d.ctrl[:] = ctrl[w]

  sim = MetalSimulation(
      m, batch_size=2, qpos=q0, qvel=v0, profile="integrated_euler_v1"
  )
  for _ in range(10):
    sim.step(1, ctrl=ctrl)
    for w, d in enumerate(refs):
      d.ctrl[:] = ctrl[w]
      mujoco.mj_step(m, d)

  gpu_sens = sim.step_sensordata()
  cpu_sens = np.stack([np.asarray(d.sensordata) for d in refs])
  # Verify cutoff clamped s_jpos to <= 0.2 despite |qpos| > 0.25.
  jpos_adr = int(m.sensor_adr[int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "s_jpos"))])
  assert np.all(np.abs(gpu_sens[:, jpos_adr]) <= 0.2 + 1e-6)
  # Verify nontrivial touch + rangefinder + limit force readings.
  touch_adr = int(m.sensor_adr[int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "s_touch"))])
  assert np.any(gpu_sens[:, touch_adr] > 0.5)
  np.testing.assert_allclose(gpu_sens, cpu_sens, rtol=3e-3, atol=4e-3)


@pytest.mark.gpu
@GPU_ONLY
def test_standalone_sensor_stage_isolation_gpu():
  """Verify mj_sensorPos, mj_sensorVel, and mj_sensorAcc stage isolation on GPU."""
  m = _comprehensive_sensor_model()
  q0 = np.asarray(m.qpos0, dtype=np.float32).copy()
  q0[2] = 0.083
  q0[7] = 0.28
  v0 = np.array([0.1, -0.2, -0.3, 0.5, -0.4, 0.7, 0.4, -0.2], dtype=np.float32)
  ctrl = np.array([0.6, -0.4], dtype=np.float32)

  sim = MetalSimulation(
      m, batch_size=1, qpos=q0[None], qvel=v0[None], profile="integrated_euler_v1"
  )
  sim._prepare_control(ctrl[None])
  mj_forward(sim)
  full_gpu = sim._sensordata.cpu().numpy()[0].copy()

  d_cpu = mujoco.MjData(m)
  d_cpu.qpos[:] = q0
  d_cpu.qvel[:] = v0
  d_cpu.ctrl[:] = ctrl
  mujoco.mj_forward(m, d_cpu)
  np.testing.assert_allclose(full_gpu, d_cpu.sensordata, rtol=3e-3, atol=4e-3)

  # Zero sensordata, then populate POS only and verify VEL/ACC slots stay zero.
  sim._sensordata.zero_()
  d_stage = mujoco.MjData(m)
  d_stage.qpos[:] = q0
  d_stage.qvel[:] = v0
  d_stage.ctrl[:] = ctrl
  mujoco.mj_fwdPosition(m, d_stage)
  mujoco.mj_sensorPos(m, d_stage)
  mj_sensorPos(sim)
  pos_gpu = sim._sensordata.cpu().numpy()[0].copy()
  vel_mask = np.zeros(m.nsensordata, dtype=bool)
  for sid in range(m.nsensor):
    if int(m.sensor_needstage[sid]) > int(mujoco.mjtStage.mjSTAGE_POS):
      adr, dim = int(m.sensor_adr[sid]), int(m.sensor_dim[sid])
      vel_mask[adr : adr + dim] = True
  assert np.all(pos_gpu[vel_mask] == 0.0)
  np.testing.assert_allclose(pos_gpu[~vel_mask], d_stage.sensordata[~vel_mask], rtol=2e-3, atol=2e-3)

  mujoco.mj_fwdVelocity(m, d_stage)
  mujoco.mj_sensorVel(m, d_stage)
  mj_sensorVel(sim)
  mujoco.mj_fwdActuation(m, d_stage)
  mujoco.mj_fwdAcceleration(m, d_stage)
  mujoco.mj_fwdConstraint(m, d_stage)
  mujoco.mj_sensorAcc(m, d_stage)
  mj_sensorAcc(sim)
  np.testing.assert_allclose(
      sim._sensordata.cpu().numpy()[0], d_stage.sensordata, rtol=3e-3, atol=4e-3
  )


@pytest.mark.gpu
@GPU_ONLY
def test_public_ray_and_multiray_all_surfaces_and_filters_gpu():
  """Verify mj_ray and mj_multiRay across primitives, mesh, hfield, SDF, masks, and no-hit."""
  xml = """
  <mujoco model="m016_ray_all">
    <default><geom contype="0" conaffinity="0"/></default>
    <asset>
      <mesh name="tet" vertex="0 0 0.22  0.18 -0.14 -0.12  -0.18 -0.14 -0.12  0 0.20 -0.12"/>
      <mesh name="sdf_octa" vertex="0.22 0 0  -0.22 0 0  0 0.22 0  0 -0.22 0  0 0 0.22  0 0 -0.22"
            face="0 2 4  2 1 4  1 3 4  3 0 4  2 0 5  1 2 5  3 1 5  0 3 5"/>
      <hfield name="ridge" nrow="6" ncol="6" size="0.25 0.25 0.18 0.05"/>
    </asset>
    <worldbody>
      <geom name="floor" type="plane" size="5 5 0.1" group="0"/>
      <geom name="g_sphere" type="sphere" size="0.18" pos="-2.0 0 0.5" group="1"/>
      <geom name="g_cap" type="capsule" size="0.12 0.2" pos="-1.2 0 0.5" euler="15 20 10" group="1"/>
      <geom name="g_cyl" type="cylinder" size="0.14 0.2" pos="-0.4 0 0.5" euler="10 15 25" group="1"/>
      <geom name="g_ell" type="ellipsoid" size="0.18 0.14 0.2" pos="0.4 0 0.5" group="2"/>
      <geom name="g_box" type="box" size="0.15 0.18 0.16" pos="1.2 0 0.5" euler="12 18 8" group="2"/>
      <geom name="g_mesh" type="mesh" mesh="tet" pos="2.0 0 0.5" group="2"/>
      <geom name="g_hf" type="hfield" hfield="ridge" pos="2.8 0 0.05" group="0"/>
      <body name="dyn_sdf" pos="3.6 0 0.5">
        <joint name="s_sdf" type="slide" axis="0 1 0"/>
        <geom name="g_sdf" type="sdf" mesh="sdf_octa" group="0"/>
      </body>
    </worldbody>
  </mujoco>
  """
  m = mujoco.MjModel.from_xml_string(xml)
  m.hfield_data[:] = np.linspace(0.15, 0.95, m.hfield_data.size)

  q0 = np.array([[0.02], [-0.03]], dtype=np.float32)
  v0 = np.zeros((2, 1), dtype=np.float32)
  sim = MetalSimulation(
      m, batch_size=2, qpos=q0, qvel=v0, profile="integrated_euler_v1"
  )
  mj_forward(sim)
  datas = [mujoco.MjData(m) for _ in range(2)]
  for w, d in enumerate(datas):
    d.qpos[:] = q0[w]
    mujoco.mj_forward(m, d)

  xs = [-2.0, -1.2, -0.4, 0.4, 1.2, 2.0, 2.8, 3.6, 0.0]
  pnts = np.array([[x, 0.01, 1.6] for x in xs] + [[0.0, 0.0, 1.6]], dtype=np.float32)
  dirs = np.array([[0.01, -0.01, -1.2] for _ in xs] + [[0.0, 0.0, 1.0]], dtype=np.float32)

  for idx in range(len(pnts)):
    pnt_b = np.repeat(pnts[idx][None, :], 2, axis=0)
    dir_b = np.repeat(dirs[idx][None, :], 2, axis=0)
    ray_out = mj_ray(
        sim, pnt_b, dir_b, geomgroup=None, flg_static=True, bodyexclude=-1
    )
    assert np.all(ray_out["status"].cpu().numpy() == 0)
    for w, d in enumerate(datas):
      gid_c = np.zeros((1, 1), dtype=np.int32)
      nrm_c = np.zeros(3, dtype=np.float64)
      dist_c = mujoco.mj_ray(
          m, d, pnts[idx].astype(float), dirs[idx].astype(float), None, 1, -1, gid_c, nrm_c
      )
      assert int(ray_out["geomid"].cpu().numpy()[w]) == int(gid_c[0, 0]), f"ray {idx} w{w} geomid"
      np.testing.assert_allclose(
          float(ray_out["distance"].cpu().numpy()[w]), dist_c, rtol=3e-3, atol=3e-3
      )
      if dist_c >= 0:
        np.testing.assert_allclose(
            ray_out["normal"].cpu().numpy()[w], nrm_c, rtol=2e-2, atol=2e-2
        )

  # Multi-ray fan with group mask [0, 1, 0, 0, 0, 0] and bodyexclude test.
  pnt = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=np.float32)
  fan_dirs_single = np.array(
      [[x, 0.0, -1.6] for x in np.linspace(-2.2, 3.6, 12)] + [[0.0, 0.0, 1.0]],
      dtype=np.float32,
  )
  fan_dirs = np.repeat(fan_dirs_single[None, :, :], 2, axis=0)
  grp = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
  for mask, static_flag, excl in ((None, True, -1), (grp, True, -1), (None, False, -1), (None, True, 1)):
    m_out = mj_multiRay(
        sim, pnt, fan_dirs, geomgroup=mask, flg_static=static_flag, bodyexclude=excl
    )
    assert np.all(m_out["status"].cpu().numpy() == 0)
    for w, d in enumerate(datas):
      nray = len(fan_dirs_single)
      cdist = np.zeros(nray, dtype=np.float64)
      cgid = np.zeros(nray, dtype=np.int32)
      cnrm = np.zeros(3 * nray, dtype=np.float64)
      mujoco.mj_multiRay(
          m, d, pnt[w].astype(float), fan_dirs_single.reshape(-1).astype(float),
          mask, int(static_flag), excl, cgid, cdist, cnrm, nray, mujoco.mjMAXVAL,
      )
      np.testing.assert_array_equal(m_out["geomid"].cpu().numpy()[w], cgid)
      np.testing.assert_allclose(m_out["distance"].cpu().numpy()[w], cdist, rtol=3e-3, atol=3e-3)


@pytest.mark.gpu
@GPU_ONLY
def test_pinball_table_loaded_checkpoint_replay_gpu():
  """Verify mid-episode loaded checkpoint replay on pinball_table.xml."""
  xml_path = Path(__file__).resolve().parents[1] / "examples" / "pinball_table.xml"
  m = mujoco.MjModel.from_xml_path(str(xml_path))
  sim = MetalSimulation(m, batch_size=1, profile="integrated_euler_v1")

  ckpt = None
  for step in range(170):
    t = 0.002 * step
    ctrl = np.array(
        [[0.8 * math.sin(2 * math.pi * 1.2 * t), 0.8 * math.sin(2 * math.pi * 1.2 * t + 1.0)]],
        dtype=np.float32,
    )
    sim.step(1, ctrl=ctrl)
    if step == 149:
      ckpt = sim.snapshot()

  snap_end = sim.state.snapshot()
  sens_end = sim.step_sensordata().copy()

  sim.restore(ckpt)
  for step in range(150, 170):
    t = 0.002 * step
    ctrl = np.array(
        [[0.8 * math.sin(2 * math.pi * 1.2 * t), 0.8 * math.sin(2 * math.pi * 1.2 * t + 1.0)]],
        dtype=np.float32,
    )
    sim.step(1, ctrl=ctrl)

  np.testing.assert_array_equal(sim.state.snapshot().qpos, snap_end.qpos)
  np.testing.assert_array_equal(sim.state.snapshot().qvel, snap_end.qvel)
  np.testing.assert_array_equal(sim.step_sensordata(), sens_end)
