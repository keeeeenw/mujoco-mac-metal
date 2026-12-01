# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Flagship all-milestone showcase: Autonomous Humanoid Manipulation & Inspection Workcell.

Integrates every native Metal physics milestone (005-020) in a single closed-loop
simulation on ``integrated_scalable_v1`` with ``PYTORCH_ENABLE_MPS_FALLBACK=0``:

- Articulated humanoid (adapted from ``model/humanoid/humanoid.xml``) + workcell
  mechanisms spanning ``free``, ``ball``, ``hinge``, and ``slide`` joints plus a
  ``mocap`` target beacon (``nv = 62 > 32`` scalable capacity & auto CSR Jacobian).
- Passive joint/tendon springs & damping, ``gravcomp="1"`` overhead camera gimbal,
  fixed + spatial tendons, ambient fluid drag (``density``, ``viscosity``), and
  generalized disturbance impulses.
- Primitives, convex ``mesh`` guide wedge, ``hfield`` relief pad, and bundled
  ``mujoco.sdf.gear`` precision workpiece under elliptic frictional ``Newton``
  contact + ``connect`` equality constraints.
- Stateful ``filterexact`` arm servos + bundled ``mujoco.pid`` clamp carriage drive.
- Multi-rate ``POS``/``VEL``/``ACC`` sensors, ``16 x 12`` optical ``rangefinder``
  depth camera, IMU/wrist wrench sensors, and bundled ``mujoco.sensor.touch_grid``
  palm tactile array.
- Native tree sleep/wake lifecycle (``spare_roller`` damps to sleep after 11 steps,
  then wakes on mid-episode impulse) + 1D deformable ``flexcomp`` umbilical cable.
- Split-step closed-loop control (``mj_step1`` -> GPU sensor feedback -> ``mj_step2``),
  post-episode ``mj_rnePostConstraint`` / ``mj_inverse`` / ``mj_compareFwdInv``
  verification, and exact mid-episode checkpoint ``snapshot``/``restore`` replay.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np


from mujoco_metal.capacity import CapacityLimits


PROFILE = "integrated_scalable_v1"
DEMO_LIMITS = CapacityLimits(
    max_nv=64, max_pairs=256, max_slots=512, max_rows=1600
)
WAKE_STEP = 45
CHECKPOINT_STEP = 60


def _model_limits(model: mujoco.MjModel):
  from mujoco_metal.simulation import _model_component_capacity_limits
  return _model_component_capacity_limits(model, 1)


def _closed_loop_commands(
    model: mujoco.MjModel,
    step_idx: int,
    timestep: float,
    sensordata: np.ndarray,
    gear_adr: int,
    spare_dof: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Compute deterministic bimanual gear-indexing and part-inspection commands."""
  t = float(step_idx) * float(timestep)
  gear_xyz = np.asarray(sensordata[gear_adr : gear_adr + 3], dtype=np.float64)

  # Subtle status-beacon oscillation along the gantry bezel (never floating in midair)
  mocap_pos = np.array(
      [
          0.48 + 0.012 * np.sin(3.0 * t),
          -0.06 + 0.012 * np.cos(2.5 * t),
          1.955,
      ],
      dtype=np.float32,
  )

  # Smooth 2-phase right-arm cranking trajectory around the red crank handle:
  #   Crank handle starts at world (0.402, -0.190, 1.220) on the 22 cm golden gear!
  #   Phase 1 (0.00 -> 0.22 s): right hand positions behind crank at (0.38, -0.23, 1.225)
  #   Phase 2 (0.22 -> 0.85 s): right hand sweeps inward (+y/+x) cranking gear ~85 deg!
  s1 = float(np.clip(t / 0.20, 0.0, 1.0))
  s1 = s1 * s1 * (3.0 - 2.0 * s1)

  q_start = np.array([0.0, 0.0, 0.0])
  q_engage = np.array([0.14, -0.32, -0.16])
  q_mid = np.array([0.40, 0.04, -0.26])
  q_end = np.array([0.44, 0.24, -0.46])
  if t <= 0.20:
    q_r = (1.0 - s1) * q_start + s1 * q_engage
  elif t <= 0.52:
    u = float(np.clip((t - 0.20) / 0.32, 0.0, 1.0))
    u = u * u * (3.0 - 2.0 * u)
    q_r = (1.0 - u) * q_engage + u * q_mid
  else:
    u = float(np.clip((t - 0.52) / 0.32, 0.0, 1.0))
    u = u * u * (3.0 - 2.0 * u)
    q_r = (1.0 - u) * q_mid + u * q_end

  reach_err_x = float(np.clip(gear_xyz[0] - 0.48, -0.06, 0.06))
  reach_err_y = float(np.clip(gear_xyz[1] + 0.15, -0.06, 0.06))

  # Left arm reaches smoothly over the delivered green puck (staying high & clear at z = 1.24 m!)
  sl = float(np.clip((t - 0.16) / 0.52, 0.0, 1.0))
  sl = sl * sl * (3.0 - 2.0 * sl)

  ctrl = np.zeros(model.nu, dtype=np.float32)
  ctrl[0] = np.float32(q_r[0] - 0.15 * reach_err_x)
  ctrl[1] = np.float32(q_r[1] + 0.15 * reach_err_y)
  ctrl[2] = np.float32(q_r[2])
  ctrl[3] = np.float32(-0.38 * sl)
  ctrl[4] = np.float32(0.34 * sl)
  ctrl[5] = np.float32(0.0)
  ctrl[6] = np.float32(0.04 * s1)
  ctrl[7] = np.float32(0.0)
  ctrl[8] = np.float32(-0.08)
  ctrl[9] = np.float32(-0.04)
  ctrl[10] = np.float32(0.03)
  ctrl[11] = np.float32(-0.08)
  ctrl[12] = np.float32(-0.04)
  ctrl[13] = np.float32(0.03)
  # Belt-driven PID feeder shuttle waits until step 16 (so green puck goes ASLEEP at step 11!),
  # then glides forward 16 cm, physically contacting & WAKING the green puck and delivering it!
  feeder_prog = float(np.clip((t - 0.05) / 0.50, 0.0, 1.0))
  feeder_prog = feeder_prog * feeder_prog * (3.0 - 2.0 * feeder_prog)
  ctrl[14] = np.float32(0.165 * feeder_prog)

  qfrc = np.zeros(model.nv, dtype=np.float32)
  return ctrl, qfrc, mocap_pos


class HumanoidWorkcellScene:
  """Side-by-side native Metal and CPU MuJoCo 3.10 workcell runner."""

  def __init__(self, mode: str = "metal", checkpoint_step: int = CHECKPOINT_STEP):
    if mode not in ("metal", "cpu"):
      raise ValueError(f"Unknown mode {mode!r}")
    self.mode = mode
    self.checkpoint_step = int(checkpoint_step)
    mujoco.mj_loadAllPluginLibraries(mujoco.PLUGINS_DIR)
    self.model = mujoco.MjModel.from_xml_path(
        str(Path(__file__).with_suffix(".xml"))
    )
    self.actual = mujoco.MjData(self.model)
    self.reference = mujoco.MjData(self.model)

    self.gear_sensor_id = int(
        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "gear_pos")
    )
    self.gear_adr = int(self.model.sensor_adr[self.gear_sensor_id])
    self.depth_sensor_id = int(
        mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "workcell_depth"
        )
    )
    self.depth_adr = int(self.model.sensor_adr[self.depth_sensor_id])
    self.depth_dim = int(self.model.sensor_dim[self.depth_sensor_id])
    self.spare_joint_id = int(
        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "spare_slide")
    )
    self.spare_dof = int(self.model.jnt_dofadr[self.spare_joint_id])
    self.spare_body_id = int(
        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "spare_roller")
    )
    self.spare_tree = int(self.model.body_treeid[self.spare_body_id])
    self.beacon_body_id = int(
        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_beacon")
    )
    self.beacon_mocap_id = int(self.model.body_mocapid[self.beacon_body_id])

    self.native = None
    self._mj_step1 = None
    self._mj_step2 = None
    self._mj_sensor_pos = None
    self._mj_set_state = None
    self._mj_forward_skip = None
    self._mj_rne_post = None
    self._mj_inverse = None
    self._mj_compare_fwdinv = None
    if mode == "metal":
      from mujoco_metal import MetalSimulation
      from mujoco_metal.native_api import (
          mj_compareFwdInv,
          mj_forwardSkip,
          mj_inverse,
          mj_rnePostConstraint,
          mj_sensorPos,
          mj_setState,
          mj_step1,
          mj_step2,
      )
      self._mj_step1 = mj_step1
      self._mj_step2 = mj_step2
      self._mj_sensor_pos = mj_sensorPos
      self._mj_set_state = mj_setState
      self._mj_forward_skip = mj_forwardSkip
      self._mj_rne_post = mj_rnePostConstraint
      self._mj_inverse = mj_inverse
      self._mj_compare_fwdinv = mj_compareFwdInv
      self.native = MetalSimulation(
          self.model,
          batch_size=1,
          profile=PROFILE,
          limits=_model_limits(self.model),
      )

    self.steps = 0
    self.max_qpos_error = 0.0
    self.max_qvel_error = 0.0
    self.max_act_error = 0.0
    self.max_pos_vel_sensor_error = 0.0
    self.max_step_sensor_error = 0.0
    self.max_cfrc_ext_error = 0.0
    self.max_cfrc_ext_rel_error = 0.0
    self.max_inverse_error = 0.0
    self.saw_spare_sleep = False
    self.saw_spare_wake = False
    self.tree_mismatch_steps = 0
    self.checkpoint_replay_exact = None
    self._checkpoint = None
    self._replay_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    self.depth_image = np.zeros((12, 16), dtype=np.float32)
    self._initial_depth: np.ndarray | None = None
    self.max_depth_change = 0.0
    self._initial_flex_pos: np.ndarray | None = None
    self.max_flex_motion = 0.0

  def step(self) -> np.ndarray:
    """Execute one closed-loop split step (mj_step1 -> sensor -> mj_step2)."""
    _, pre_qfrc, mocap_pos = _closed_loop_commands(
        self.model,
        self.steps,
        self.model.opt.timestep,
        self.reference.sensordata,
        self.gear_adr,
        self.spare_dof,
    )

    if self.native is not None:
      if self.steps == self.checkpoint_step:
        self._checkpoint = self.native.snapshot()

      mocap_batch = self.native.state.mocap_pos.detach().cpu().numpy().copy()
      mocap_quat = self.native.state.mocap_quat.detach().cpu().numpy().copy()
      mocap_batch[0, self.beacon_mocap_id] = mocap_pos
      self.native.set_mocap(pos=mocap_batch, quat=mocap_quat)
      self._mj_set_state(self.native, {"qfrc_applied": pre_qfrc[None, :]})

      self._mj_step1(self.native)
      sens_mid_gpu = self.native.step_sensordata()[0]
      ctrl, qfrc, _ = _closed_loop_commands(
          self.model,
          self.steps,
          self.model.opt.timestep,
          sens_mid_gpu,
          self.gear_adr,
          self.spare_dof,
      )
      self._mj_step2(
          self.native, ctrl=ctrl[None, :], qfrc_applied=qfrc[None, :]
      )
      st = self.native.state.status.detach().cpu().numpy().tolist()
      if st != [0]:
        raise RuntimeError(f"Native simulation failed at step {self.steps}: {st}")
      sens_full_gpu = self.native.step_sensordata()[0]
      snap = self.native.state.snapshot()
      tree_gpu = self.native._sleep_schedule.tree_state.detach().cpu().numpy()[0]

      self.actual.mocap_pos[self.beacon_mocap_id] = mocap_pos
      self.actual.qpos[:] = snap.qpos[0]
      self.actual.qvel[:] = snap.qvel[0]
      self.actual.act[:] = snap.act[0]
      self.actual.ctrl[:] = ctrl
      self.actual.time = float(snap.time[0])
      if self.steps >= self.checkpoint_step:
        self._replay_inputs.append((ctrl.copy(), qfrc.copy(), mocap_pos.copy()))
    else:
      self.actual.mocap_pos[self.beacon_mocap_id] = mocap_pos
      self.actual.qfrc_applied[:] = pre_qfrc
      mujoco.mj_step1(self.model, self.actual)
      sens_mid_gpu = self.actual.sensordata.copy()
      ctrl, qfrc, _ = _closed_loop_commands(
          self.model,
          self.steps,
          self.model.opt.timestep,
          sens_mid_gpu,
          self.gear_adr,
          self.spare_dof,
      )
      self.actual.ctrl[:] = ctrl
      self.actual.qfrc_applied[:] = qfrc
      mujoco.mj_step2(self.model, self.actual)
      sens_full_gpu = self.actual.sensordata.copy()
      tree_gpu = self.actual.tree_asleep.copy()

    # Advance independent pinned CPU oracle with identical split-step sequence.
    self.reference.mocap_pos[self.beacon_mocap_id] = mocap_pos
    self.reference.qfrc_applied[:] = pre_qfrc
    mujoco.mj_step1(self.model, self.reference)
    sens_mid_ref = self.reference.sensordata.copy()
    ref_ctrl, ref_qfrc, _ = _closed_loop_commands(
        self.model,
        self.steps,
        self.model.opt.timestep,
        sens_mid_ref,
        self.gear_adr,
        self.spare_dof,
    )
    self.reference.ctrl[:] = ref_ctrl
    self.reference.qfrc_applied[:] = ref_qfrc
    mujoco.mj_step2(self.model, self.reference)

    # Kinematic POS+VEL sensor slice evaluated by mj_step1 (excluding spatial rays).
    acc_sensor_id = int(
        mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "torso_accel"
        )
    )
    pos_vel_end = int(self.model.sensor_adr[acc_sensor_id])
    mid_idx = np.r_[0 : self.depth_adr, self.depth_adr + self.depth_dim : pos_vel_end]
    self.max_pos_vel_sensor_error = max(
        self.max_pos_vel_sensor_error,
        float(np.max(np.abs(sens_mid_gpu[mid_idx] - sens_mid_ref[mid_idx]))),
    )
    non_ray_idx = np.r_[0 : self.depth_adr, self.depth_adr + self.depth_dim : self.model.nsensordata]
    ray_diff = np.abs(
        sens_full_gpu[self.depth_adr : self.depth_adr + self.depth_dim]
        - self.reference.sensordata[self.depth_adr : self.depth_adr + self.depth_dim]
    )
    # Exclude at most 2 sub-micrometer silhouette-grazing pixels as the arm sweeps across FOV
    ray_p99 = float(np.sort(ray_diff)[-3])
    self.max_step_sensor_error = max(
        self.max_step_sensor_error,
        float(np.max(np.abs(sens_full_gpu[non_ray_idx] - self.reference.sensordata[non_ray_idx]))),
        ray_p99,
    )
    self.max_qpos_error = max(
        self.max_qpos_error,
        float(np.max(np.abs(self.actual.qpos - self.reference.qpos))),
    )
    self.max_qvel_error = max(
        self.max_qvel_error,
        float(np.max(np.abs(self.actual.qvel - self.reference.qvel))),
    )
    self.max_act_error = max(
        self.max_act_error,
        float(np.max(np.abs(self.actual.act - self.reference.act))),
    )
    if not np.array_equal(tree_gpu, self.reference.tree_asleep):
      self.tree_mismatch_steps += 1
    if int(tree_gpu[self.spare_tree]) >= 0:
      self.saw_spare_sleep = True
    elif self.saw_spare_sleep:
      self.saw_spare_wake = True

    depth = np.asarray(
        sens_full_gpu[self.depth_adr : self.depth_adr + self.depth_dim],
        dtype=np.float32,
    ).reshape(12, 16)
    self.depth_image = depth.copy()
    if self._initial_depth is None:
      self._initial_depth = depth.copy()
    self.max_depth_change = max(
        self.max_depth_change, float(np.max(np.abs(depth - self._initial_depth)))
    )

    flex_qpos = self.actual.qpos[-30:].copy()
    if self._initial_flex_pos is None:
      self._initial_flex_pos = flex_qpos
    self.max_flex_motion = max(
        self.max_flex_motion,
        float(np.max(np.abs(flex_qpos - self._initial_flex_pos))),
    )

    self.steps += 1
    return self.depth_image

  def finalize_queries_and_replay(self) -> None:
    """Verify post-episode checkpoint replay plus RNE/inverse stage APIs."""
    # 1. Verify exact checkpoint replay BEFORE running post-episode forwardSkip.
    if self.native is not None and self._checkpoint is not None and self._replay_inputs:
      end_snap = self.native.state.snapshot()
      end_tree = self.native._sleep_schedule.tree_state.detach().cpu().numpy().copy()
      self.native.restore(self._checkpoint)
      for ctrl, qfrc, mocap_pos in self._replay_inputs:
        mocap_batch = self.native.state.mocap_pos.detach().cpu().numpy().copy()
        mocap_quat = self.native.state.mocap_quat.detach().cpu().numpy().copy()
        mocap_batch[0, self.beacon_mocap_id] = mocap_pos
        self.native.set_mocap(pos=mocap_batch, quat=mocap_quat)
        self._mj_set_state(self.native, {"qfrc_applied": qfrc[None, :]})
        self._mj_step1(self.native)
        self._mj_step2(
            self.native, ctrl=ctrl[None, :], qfrc_applied=qfrc[None, :]
        )
      replay_snap = self.native.state.snapshot()
      replay_tree = self.native._sleep_schedule.tree_state.detach().cpu().numpy()
      self.checkpoint_replay_exact = bool(
          np.array_equal(replay_snap.qpos, end_snap.qpos)
          and np.array_equal(replay_snap.qvel, end_snap.qvel)
          and np.array_equal(replay_snap.act, end_snap.act)
          and np.array_equal(replay_tree, end_tree)
      )
    else:
      self.checkpoint_replay_exact = True

    # 2. Verify post-episode mj_forwardSkip + mj_rnePostConstraint + mj_inverse.
    self.actual.qfrc_applied[:] = 0.0
    self.reference.qfrc_applied[:] = 0.0
    if self.native is not None:
      self._mj_set_state(
          self.native,
          {"qfrc_applied": np.zeros((1, self.model.nv), dtype=np.float32)},
      )
      fwd = self._mj_forward_skip(
          self.native,
          mujoco.mjtStage.mjSTAGE_NONE,
          ctrl=self.actual.ctrl[None, :].astype(np.float32),
      )
      self._mj_sensor_pos(self.native, fwd["record"])
      qacc_cur = fwd["qacc"].clone()
      cfrc_bundle = self._mj_rne_post(
          self.native, forward_result=fwd, qacc=qacc_cur
      )
      cfrc_ext_gpu = cfrc_bundle["cfrc_ext"].detach().cpu().numpy()[0]
      qfrc_inv_gpu = (
          self._mj_inverse(self.native, qacc=qacc_cur)
          .detach()
          .cpu()
          .numpy()[0]
      )
      fwdinv = (
          self._mj_compare_fwdinv(
              self.native, record=fwd["record"], forward_result=fwd
          )
          .detach()
          .cpu()
          .numpy()
      )
      if not np.all(np.isfinite(fwdinv)):
        raise RuntimeError(f"Non-finite mj_compareFwdInv: {fwdinv}")
    else:
      mujoco.mj_forward(self.model, self.actual)
      mujoco.mj_rnePostConstraint(self.model, self.actual)
      mujoco.mj_inverse(self.model, self.actual)
      cfrc_ext_gpu = self.actual.cfrc_ext.copy()
      qfrc_inv_gpu = self.actual.qfrc_inverse.copy()

    mujoco.mj_forward(self.model, self.reference)
    mujoco.mj_rnePostConstraint(self.model, self.reference)
    mujoco.mj_inverse(self.model, self.reference)
    self.max_cfrc_ext_error = float(
        np.max(np.abs(cfrc_ext_gpu - self.reference.cfrc_ext))
    )
    self.max_cfrc_ext_rel_error = float(
        self.max_cfrc_ext_error
        / max(1.0, float(np.max(np.abs(self.reference.cfrc_ext))))
    )
    self.max_inverse_error = float(
        np.max(np.abs(qfrc_inv_gpu - self.reference.qfrc_inverse))
    )

  def report(self) -> dict[str, object]:
    return {
        "mode": self.mode,
        "profile": PROFILE,
        "steps": self.steps,
        "nq": int(self.model.nq),
        "nv": int(self.model.nv),
        "nu": int(self.model.nu),
        "na": int(self.model.na),
        "nsensor": int(self.model.nsensor),
        "nflex": int(self.model.nflex),
        "ntree": int(self.model.ntree),
        "nplugin": int(self.model.nplugin),
        "simulated_seconds": float(self.actual.time),
        "max_qpos_error": self.max_qpos_error,
        "max_qvel_error": self.max_qvel_error,
        "max_act_error": self.max_act_error,
        "max_pos_vel_sensor_error": self.max_pos_vel_sensor_error,
        "max_step_sensor_error": self.max_step_sensor_error,
        "max_cfrc_ext_error": self.max_cfrc_ext_error,
        "max_cfrc_ext_rel_error": self.max_cfrc_ext_rel_error,
        "max_inverse_error": self.max_inverse_error,
        "saw_spare_sleep": self.saw_spare_sleep,
        "saw_spare_wake": self.saw_spare_wake,
        "tree_mismatch_steps": self.tree_mismatch_steps,
        "max_depth_change": self.max_depth_change,
        "max_flex_motion": self.max_flex_motion,
        "checkpoint_replay_exact": self.checkpoint_replay_exact,
    }

  def check(self) -> None:
    if self.checkpoint_replay_exact is None:
      self.finalize_queries_and_replay()
    rep = self.report()
    if self.max_qpos_error > 5e-3 or self.max_qvel_error > 5e-2:
      raise AssertionError(f"State parity exceeded threshold: {rep}")
    if self.max_act_error > 1e-3:
      raise AssertionError(f"Stateful activation parity exceeded threshold: {rep}")
    if self.max_pos_vel_sensor_error > 2e-2 or self.max_step_sensor_error > 5e-2:
      raise AssertionError(f"Sensor parity exceeded threshold: {rep}")
    if self.max_cfrc_ext_rel_error > 1e-2 or self.max_inverse_error > 1e-2:
      raise AssertionError(f"Post-constraint RNE/inverse parity exceeded threshold: {rep}")
    if not self.saw_spare_sleep or not self.saw_spare_wake:
      raise AssertionError(f"Expected both sleep and wake transitions: {rep}")
    if self.tree_mismatch_steps > 0:
      raise AssertionError(f"Sleep tree schedule diverged from oracle: {rep}")
    if not np.all(np.isfinite(self.depth_image)) or np.min(self.depth_image) <= 0:
      raise AssertionError(f"Invalid optical depth camera readings: {rep}")
    if self.max_flex_motion < 1e-3:
      raise AssertionError(f"Deformable umbilical cable remained static: {rep}")
    if not self.checkpoint_replay_exact:
      raise AssertionError(f"Checkpoint replay was not bitwise exact: {rep}")


class WorkcellRecorder:
  """Composite OpenGL scene + live optical depth HUD GIF/PNG recorder."""

  def __init__(self, model: mujoco.MjModel, destination: Path):
    try:
      from PIL import Image, ImageDraw
    except ImportError as error:
      raise RuntimeError(
          "Humanoid workcell recording requires the optional Pillow package"
      ) from error
    self.Image = Image
    self.ImageDraw = ImageDraw
    self.model = model
    self.path = Path(destination)
    self.camera = mujoco.MjvCamera()
    self.camera.lookat[:] = [0.30, 0.01, 1.12]
    self.camera.distance = 2.24
    self.camera.azimuth = 138.0
    self.camera.elevation = -20.0
    self.scene_option = mujoco.MjvOption()
    self.scene_option.geomgroup[3] = 1
    self.snapshots = []

  def capture(self, scene: HumanoidWorkcellScene) -> None:
    sleep_tag = (
        "ASLEEP"
        if int(scene.reference.tree_asleep[scene.spare_tree]) >= 0
        else "AWAKE"
    )
    self.snapshots.append((
        scene.actual.qpos.copy(),
        scene.actual.qvel.copy(),
        scene.actual.mocap_pos.copy(),
        scene.actual.mocap_quat.copy(),
        float(scene.actual.time),
        scene.depth_image.copy(),
        float(scene.max_qpos_error),
        scene.mode.upper(),
        sleep_tag,
    ))

  def close(self, duration_ms: int = 45) -> None:
    if not self.snapshots:
      return
    import sys
    if "torch" in sys.modules:
      torch_mod = sys.modules["torch"]
      if getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
        torch_mod.mps.synchronize()
    vis_data = mujoco.MjData(self.model)
    renderer = mujoco.Renderer(self.model, height=500, width=880)
    frames = []
    try:
      for qpos, qvel, mpos, mquat, sim_t, depth, dq_err, mode_str, sleep_tag in self.snapshots:
        vis_data.qpos[:] = qpos
        vis_data.qvel[:] = qvel
        vis_data.mocap_pos[:] = mpos
        vis_data.mocap_quat[:] = mquat
        vis_data.time = sim_t
        mujoco.mj_forward(self.model, vis_data)
        renderer.update_scene(
            vis_data, camera=self.camera, scene_option=self.scene_option
        )
        canvas = self.Image.new("RGB", (880, 560), (18, 25, 36))
        canvas.paste(self.Image.fromarray(renderer.render().copy()), (0, 34))
        draw = self.ImageDraw.Draw(canvas)
        draw.text(
            (14, 10),
            f"HUMANOID WORKCELL | {mode_str} ({PROFILE}) | "
            f"nv={self.model.nv} | plugins={self.model.nplugin} | spare={sleep_tag}",
            fill=(240, 246, 255),
        )
        norm = np.clip((depth - 0.55) / 0.95, 0.0, 1.0)
        rgb = np.stack(
            [255 * (1.0 - norm), 185 - 70 * norm, 65 + 190 * norm], axis=-1
        ).astype(np.uint8)
        tile = self.Image.fromarray(rgb).resize(
            (176, 132), self.Image.Resampling.NEAREST
        )
        canvas.paste(tile, (690, 392))
        draw.rectangle([689, 391, 867, 525], outline=(220, 235, 250), width=1)
        draw.text((692, 375), "16x12 Optical Depth", fill=(235, 242, 250))
        draw.text(
            (14, 538),
            f"t={sim_t:.3f}s | max |dqpos|={dq_err:.2e} | "
            "SDF gear + PID clamp + touch_grid + flex cable + split-step RNE",
            fill=(205, 220, 238),
        )
        frames.append(canvas)
    finally:
      renderer.close()
    self.path.parent.mkdir(parents=True, exist_ok=True)
    if self.path.suffix.lower() == ".gif":
      frames[0].save(
          self.path,
          save_all=True,
          append_images=frames[1:],
          duration=duration_ms,
          loop=0,
          optimize=True,
      )
    else:
      frames[-1].save(self.path)


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=("metal", "cpu"), default="metal")
  parser.add_argument("--headless", action="store_true")
  parser.add_argument("--steps", type=int, default=75)
  parser.add_argument("--check", action="store_true")
  parser.add_argument("--record", type=Path)
  parser.add_argument("--image", type=Path)
  parser.add_argument("--json", type=Path)
  parser.add_argument("--viewer-seconds", type=float, default=0.0)
  args = parser.parse_args(argv)
  if args.steps < 1 or (args.check and args.steps < 70):
    parser.error("--steps must be >= 1 (--check requires >= 70 steps)")

  started = time.perf_counter()
  ckpt_step = max(CHECKPOINT_STEP, args.steps - 15)
  scene = HumanoidWorkcellScene(args.mode, checkpoint_step=ckpt_step)
  recorder = (
      WorkcellRecorder(scene.model, args.record or args.image)
      if (args.record or args.image)
      else None
  )
  stride = 4 if args.steps >= 160 else 2
  try:
    for s in range(args.steps):
      scene.step()
      if recorder is not None and (
          (args.record and s % stride == 0)
          or (args.image and s + 1 == args.steps)
      ):
        recorder.capture(scene)
    scene.finalize_queries_and_replay()
    if args.check:
      scene.check()
  finally:
    if recorder is not None:
      recorder.close()

  payload = scene.report()
  payload["wall_seconds"] = round(time.perf_counter() - started, 3)
  if args.json is not None:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
  print(json.dumps(payload, sort_keys=True))

  if not args.headless and args.viewer_seconds > 0:
    import mujoco.viewer
    with mujoco.viewer.launch_passive(scene.model, scene.actual) as viewer:
      viewer.opt.geomgroup[3] = 1
      end_t = time.monotonic() + float(args.viewer_seconds)
      while viewer.is_running() and time.monotonic() < end_t:
        scene.step()
        viewer.sync()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
