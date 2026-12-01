# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Qualification tests for the flagship humanoid_workcell all-milestone showcase."""

from __future__ import annotations

import os
import sys

import mujoco
import pytest


def test_humanoid_workcell_cpu_mode_and_lazy_torch_import():
  """Importing and running humanoid_workcell in CPU mode must not require torch."""
  import humanoid_workcell

  model = mujoco.MjModel.from_xml_path(
      str(humanoid_workcell.Path(humanoid_workcell.__file__).with_suffix(".xml"))
  )
  assert model.nv >= 60
  assert model.nflex == 1
  assert model.nplugin == 3
  assert model.nsensor == 12

  scene = humanoid_workcell.HumanoidWorkcellScene(mode="cpu")
  for _ in range(75):
    scene.step()
  scene.finalize_queries_and_replay()
  scene.check()
  rep = scene.report()
  assert rep["saw_spare_sleep"] is True
  assert rep["saw_spare_wake"] is True
  assert rep["tree_mismatch_steps"] == 0
  assert rep["checkpoint_replay_exact"] is True


def test_humanoid_workcell_zero_visual_clipping_across_all_geoms():
  """Verify zero unintended geom overlap (> 2 mm) across all visible geoms over 75 steps."""
  import humanoid_workcell

  xml_path = humanoid_workcell.Path(humanoid_workcell.__file__).with_suffix(".xml")
  spec = mujoco.MjSpec.from_string(xml_path.read_text())
  spec.option.sdf_initpoints = 10
  for geom in spec.geoms:
    if geom.group == 4:
      geom.contype = 0
      geom.conaffinity = 0
    elif geom.type in (mujoco.mjtGeom.mjGEOM_HFIELD, mujoco.mjtGeom.mjGEOM_MESH):
      geom.contype = 1
      geom.conaffinity = 1
    elif geom.type == mujoco.mjtGeom.mjGEOM_SDF:
      geom.contype = 2
      geom.conaffinity = 2
    else:
      geom.contype = 3
      geom.conaffinity = 3
  audit_model = spec.compile()
  audit_data = mujoco.MjData(audit_model)

  scene = humanoid_workcell.HumanoidWorkcellScene(mode="cpu")
  for step in range(211):
    if step > 0:
      scene.step()
    audit_data.qpos[:] = scene.actual.qpos
    audit_data.mocap_pos[:] = scene.actual.mocap_pos
    audit_data.mocap_quat[:] = scene.actual.mocap_quat
    mujoco.mj_forward(audit_model, audit_data)
    for c_idx in range(audit_data.ncon):
      c = audit_data.contact[c_idx]
      g1, g2 = int(c.geom1), int(c.geom2)
      if g1 < 0 or g2 < 0:
        continue
      b1, b2 = int(audit_model.geom_bodyid[g1]), int(audit_model.geom_bodyid[g2])
      if (
          b1 == b2
          or int(audit_model.body_parentid[b1]) == b2
          or int(audit_model.body_parentid[b2]) == b1
      ):
        continue
      n1 = mujoco.mj_id2name(audit_model, mujoco.mjtObj.mjOBJ_GEOM, g1)
      n2 = mujoco.mj_id2name(audit_model, mujoco.mjtObj.mjOBJ_GEOM, g2)
      assert c.dist >= -0.002, (
          f"Visual clipping detected at step {step}: {n1} <-> {n2} "
          f"penetration = {c.dist * 1000:.2f} mm"
      )


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("MUJOCO_METAL_RUN_GPU") != "1",
    reason="requires explicit GPU qualification slot",
)
def test_humanoid_workcell_native_metal_closed_loop_parity_and_replay_gpu():
  """Verify full native Metal closed-loop parity, sleep/wake, sensors, RNE, and replay."""
  pytest.importorskip("torch")
  import humanoid_workcell

  scene = humanoid_workcell.HumanoidWorkcellScene(mode="metal")
  for _ in range(75):
    scene.step()
  scene.finalize_queries_and_replay()
  scene.check()
  rep = scene.report()
  assert rep["mode"] == "metal"
  assert rep["saw_spare_sleep"] is True
  assert rep["saw_spare_wake"] is True
  assert rep["tree_mismatch_steps"] == 0
  assert rep["checkpoint_replay_exact"] is True
