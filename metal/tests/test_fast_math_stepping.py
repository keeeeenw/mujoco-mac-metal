# Copyright 2026 The MuJoCo Metal contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for fast_math=True hardware-float32 RL stepping and per-ray batched raycasts."""

from __future__ import annotations

import os

import mujoco
import numpy as np
import pytest

_requires_gpu = pytest.mark.skipif(
    os.environ.get("MUJOCO_METAL_RUN_GPU") != "1",
    reason="requires explicit MUJOCO_METAL_RUN_GPU=1 and idle GPU",
)


def _make_articulated_contact_xml(cone: str) -> str:
  return f"""
  <mujoco model="fast_math_{cone}">
    <option timestep="0.004" integrator="implicitfast" cone="{cone}" solver="Newton" iterations="15" ls_iterations="20"/>
    <worldbody>
      <geom name="floor" type="plane" size="5 5 0.1" condim="3" friction="0.8 0.005 0.0001"/>
      <body name="trunk" pos="0 0 0.28">
        <freejoint name="root"/>
        <geom name="torso" type="box" size="0.12 0.08 0.05" mass="3.0"/>
        <body name="leg1" pos="0.1 0.06 -0.05">
          <joint name="j1" type="hinge" axis="0 1 0" range="-0.9 0.9" limited="true" damping="1.2" armature="0.02" frictionloss="0.05"/>
          <geom name="foot1" type="capsule" fromto="0 0 0 0 0 -0.22" size="0.025" mass="0.4" condim="3"/>
        </body>
        <body name="leg2" pos="-0.1 -0.06 -0.05">
          <joint name="j2" type="hinge" axis="0 1 0" range="-0.9 0.9" limited="true" damping="1.2" armature="0.02" frictionloss="0.05"/>
          <geom name="foot2" type="capsule" fromto="0 0 0 0 0 -0.22" size="0.025" mass="0.4" condim="3"/>
        </body>
      </body>
    </worldbody>
    <actuator>
      <position name="a1" joint="j1" kp="25" kv="1.5"/>
      <position name="a2" joint="j2" kp="25" kv="1.5"/>
    </actuator>
    <sensor>
      <framepos name="trunk_pos" objtype="body" objname="trunk"/>
      <velocimeter name="trunk_vel" site="s_unused" cutoff="0" />
    </sensor>
  </mujoco>
  """.replace(
      '<velocimeter name="trunk_vel" site="s_unused" cutoff="0" />',
      '<framelinvel name="trunk_vel" objtype="body" objname="trunk"/>'
      '<contact name="floor_con" geom1="floor" num="2" data="found force normal"/>',
  )


@_requires_gpu
@pytest.mark.parametrize("cone", ["elliptic", "pyramidal"])
def test_fast_math_step_and_forward_match_c_mujoco(monkeypatch: pytest.MonkeyPatch, cone: str) -> None:
  monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
  import torch
  from mujoco_metal.simulation import MetalSimulation

  model = mujoco.MjModel.from_xml_string(_make_articulated_contact_xml(cone))
  batch = 6
  rng = np.random.default_rng(1234)
  qpos = np.tile(model.qpos0.astype(np.float32), (batch, 1))
  qpos[:, 2] = np.linspace(0.24, 0.29, batch).astype(np.float32)
  qpos[:, 7:] = (0.15 * rng.standard_normal((batch, 2))).astype(np.float32)
  qvel = (0.1 * rng.standard_normal((batch, model.nv))).astype(np.float32)
  ctrl = (0.2 * rng.standard_normal((batch, model.nu))).astype(np.float32)

  sim = MetalSimulation(
      model,
      batch_size=batch,
      qpos=qpos,
      qvel=qvel,
      profile="integrated_implicitfast_v1",
      fast_math=True,
  )
  assert sim._fast_path_eligible()
  assert sim._coupled_constraints._fast_newton_eligible

  ctrl_mps = torch.as_tensor(ctrl, dtype=torch.float32, device="mps")
  fwd = sim.forward_fast(ctrl=ctrl_mps)
  assert fwd["qacc"].device.type == "mps"
  assert torch.isfinite(fwd["qacc"]).all()

  sim.step_fast(steps=8, ctrl=ctrl_mps)
  torch.mps.synchronize()
  got_qpos = sim.state._qpos.detach().cpu().numpy()
  got_qvel = sim.state._qvel.detach().cpu().numpy()
  got_sens = sim._sensordata.detach().cpu().numpy()

  for b in range(batch):
    d = mujoco.MjData(model)
    d.qpos[:] = qpos[b].astype(np.float64)
    d.qvel[:] = qvel[b].astype(np.float64)
    d.ctrl[:] = ctrl[b].astype(np.float64)
    for _ in range(8):
      mujoco.mj_step(model, d)
    np.testing.assert_allclose(got_qpos[b], d.qpos, atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(got_qvel[b], d.qvel, atol=2e-2, rtol=2e-2)
    assert np.all(np.isfinite(got_sens[b]))


@_requires_gpu
def test_fast_per_ray_exclude_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
  import torch
  from mujoco_metal.ray_queries import MetalRayQueries
  from mujoco_metal.simulation import MetalSimulation

  xml = """
  <mujoco>
    <worldbody>
      <geom name="floor" type="plane" size="5 5 0.1"/>
      <body name="b1" pos="0 0 0.5">
        <geom name="g1" type="sphere" size="0.2"/>
      </body>
    </worldbody>
  </mujoco>
  """
  model = mujoco.MjModel.from_xml_string(xml)
  batch = 4
  nray = 3
  sim = MetalSimulation(model, batch_size=batch, profile="integrated_scalable_v1", fast_math=True)
  poses = sim.forward_fast()["poses"]
  rq = MetalRayQueries(model, batch_size=batch)

  pnts = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]], dtype=torch.float32, device="mps").expand(batch, nray, 3).contiguous()
  vecs = torch.tensor([[[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]], dtype=torch.float32, device="mps").expand(batch, nray, 3).contiguous()
  excl = torch.tensor([-1, 1, 1], dtype=torch.int32, device="mps")
  groups = torch.ones((6,), dtype=torch.int32, device="mps")

  dist_t, norm_t = rq.run_fast_per_ray_device(poses["geom_pos"], poses["geom_quat"], pnts, vecs, excl, groups)
  dist = dist_t.detach().cpu().numpy()
  normals = norm_t.detach().cpu().numpy()

  # Ray 0 hits sphere at z=0.7 (dist=0.3); Ray 1 excludes body 1 and hits plane at z=0 (dist=1.0).
  np.testing.assert_allclose(dist[:, 0], 0.3, atol=1e-5)
  np.testing.assert_allclose(dist[:, 1], 1.0, atol=1e-5)
  np.testing.assert_allclose(normals[:, 1, 2], 1.0, atol=1e-5)
