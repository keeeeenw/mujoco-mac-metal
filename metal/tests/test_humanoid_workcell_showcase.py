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
