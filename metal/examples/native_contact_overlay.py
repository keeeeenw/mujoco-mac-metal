# Copyright 2026 The MuJoCo Metal contributors
# Licensed under the Apache License, Version 2.0.
"""Read-only accepted-contact display for the three free-body chute example.

This module consumes the public accepted-step export. It never evaluates
physics. Contact points/distances are the emitted public high-word values;
the mask includes geometric candidates even when their wrench is zero.
"""

import itertools
from pathlib import Path

import mujoco
import numpy as np


def _host(value):
  if hasattr(value, "detach"):
    value = value.detach().cpu().numpy()
  return np.asarray(value)


def _project(scene, points, width, height):
  camera = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])
  relative = np.asarray(points) - camera.pos
  forward, up = np.asarray(camera.forward), np.asarray(camera.up)
  depth = relative @ forward
  near = float(camera.frustum_near)
  span = float(camera.frustum_top - camera.frustum_bottom)
  wide = float(camera.frustum_width) or span * width / height
  x = near * (relative @ np.cross(forward, up)) / depth
  y = near * (relative @ up) / depth
  return np.column_stack([
      (x - (float(camera.frustum_center) - wide / 2)) / wide * width,
      (float(camera.frustum_top) - y) / span * height, depth])


class NativeContactOverlay:
  """Convert accepted native outputs to world vectors, without recomputation."""

  def __init__(self, model, descriptor):
    self.model = model
    slots = np.repeat(np.arange(descriptor.npairs), descriptor.pair_max_contacts)
    self.geom1 = np.asarray(descriptor.geom1)[slots]
    self.geom2 = np.asarray(descriptor.geom2)[slots]
    self.body1 = np.asarray(model.geom_bodyid)[self.geom1]
    self.body2 = np.asarray(model.geom_bodyid)[self.geom2]
    self.sdf = ((model.geom_type[self.geom1] == mujoco.mjtGeom.mjGEOM_SDF)
                | (model.geom_type[self.geom2] == mujoco.mjtGeom.mjGEOM_SDF))
    self.moving = np.flatnonzero(model.body_dofnum)
    # Display conversion needs an independent six-axis free-body basis.
    # Reject other topologies; this is not a simulation or collision route.
    for body in self.moving:
      joint = int(model.body_jntadr[body])
      if (model.body_jntnum[body] != 1 or model.body_dofnum[body] != 6
          or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError("Contact overlay requires independent free bodies")

  def read(self, accepted):
    if accepted is None or not bool(_host(accepted["accepted_mask"])[0]):
      raise RuntimeError("No successful native contact history to display")
    if np.any(_host(accepted["status"])[0]):
      raise RuntimeError("Failed native contact history cannot be displayed")
    system = accepted["system"]
    def field(key):
      return _host(system[key])[0].astype(np.float64, copy=True)
    mask = field("contact_mask") > .5
    if mask.shape != self.sdf.shape:
      raise ValueError("Accepted contact capacity differs from the pair plan")
    frame = np.stack([field(key) for key in (
        "contact_normal", "contact_tangent1", "contact_tangent2")], axis=1)
    wrench = field("contact_wrench")
    jacobian = field("contact_jacobian")
    point = field("contact_position")
    distance = field("contact_distance")
    if not all(np.isfinite(x).all() for x in (
        frame, wrench, jacobian, point, distance)):
      raise RuntimeError("Nonfinite native contact display data")
    force = np.einsum("sji,sj->si", frame, wrench[:, :3])
    couple = np.einsum("sji,sj->si", frame, wrench[:, 3:])
    generalized = np.einsum("sij,si->sj", jacobian, wrench)
    torque = np.zeros((self.model.nbody, 3))
    for slot in np.flatnonzero(mask):
      for body, sign in ((self.body1[slot], -1), (self.body2[slot], 1)):
        if body not in self.moving:
          continue
        adr = int(self.model.body_dofadr[body])
        angular = slice(adr + 3, adr + 6)
        # Relative J6 = frame * (Jgeom2 - Jgeom1). Its angular rows
        # provide this body's native world basis. The angular generalized
        # force already includes the lever arm, unlike the contact couple.
        basis = sign * frame[slot].T @ jacobian[slot, 3:6, angular]
        torque[body] += basis @ generalized[slot, angular]
    sdf = mask & self.sdf
    return dict(
        input_time=float(_host(accepted["input_time"])[0]),
        mask=mask, sdf=sdf, position=point, distance=distance,
        force_on_geom2_world=force, contact_couple_world=couple,
        body_torque_world=torque,
        sdf_count=int(sdf.sum()), all_count=int(mask.sum()),
        sdf_penetration=float(np.maximum(-distance[sdf], 0).max(initial=0)),
        sdf_force=float(np.linalg.norm(force[sdf], axis=1).max(initial=0)),
        body_torque=float(np.linalg.norm(torque, axis=1).max(initial=0)))


class NativeContactRecorder:
  """Native/CPU panels with native force arrows and separate pose/input clocks.

  Only kinematics and scene construction run here. The CPU reference was
  stepped by the caller; native poses and all native labels come from the
  native state and accepted history. Rendering never calls mj_forward.
  """

  def __init__(self, model, path, overlay, fps=25):
    from PIL import Image, ImageDraw
    self.Image, self.ImageDraw = Image, ImageDraw
    self.model, self.path, self.overlay = model, Path(path), overlay
    self.width, self.height = 800, 600
    canvas = (model.vis.global_.offwidth, model.vis.global_.offheight)
    try:
      model.vis.global_.offwidth = max(canvas[0], self.width)
      model.vis.global_.offheight = max(canvas[1], self.height)
      self.renderer = mujoco.Renderer(model, self.height, self.width, max_geom=2000)
    finally:
      model.vis.global_.offwidth, model.vis.global_.offheight = canvas
    self.camera = mujoco.MjvCamera()
    self.camera.azimuth, self.camera.elevation = 135, -22
    self.every = max(1, round(1 / (fps * model.opt.timestep)))
    self.duration = round(1000 * self.every * model.opt.timestep)
    self.frames = []
    self.force_scale, self.torque_scale = .008, .35

  def _scene(self, data):
    mujoco.mj_kinematics(self.model, data)
    mujoco.mj_comPos(self.model, data)
    mujoco.mj_camlight(self.model, data)
    self.renderer.update_scene(data, camera=self.camera)
    scene = self.renderer.scene
    for index in range(scene.ngeom):
      geom = scene.geoms[index]
      if geom.objtype != int(mujoco.mjtObj.mjOBJ_GEOM) or geom.objid < 0:
        continue
      if self.model.geom_type[geom.objid] == mujoco.mjtGeom.mjGEOM_SDF:
        geom.rgba[3] = .35
      if self.model.body_dofnum[self.model.geom_bodyid[geom.objid]]:
        geom.specular, geom.shininess = .9, .9
    return scene

  def _fit(self, actual, reference, vectors):
    points = []
    for data in (actual, reference):
      mujoco.mj_kinematics(self.model, data)
      for geom in range(self.model.ngeom):
        kind = int(self.model.geom_type[geom])
        if kind == int(mujoco.mjtGeom.mjGEOM_PLANE):
          continue  # Original infinite floor remains continuous background.
        rot = data.geom_xmat[geom].reshape(3, 3)
        if kind in (int(mujoco.mjtGeom.mjGEOM_MESH),
                    int(mujoco.mjtGeom.mjGEOM_SDF)):
          mesh = int(self.model.geom_dataid[geom])
          start = int(self.model.mesh_vertadr[mesh])
          end = start + int(self.model.mesh_vertnum[mesh])
          local = self.model.mesh_vert[start:end]
        else:
          local = np.asarray(list(itertools.product(
              *[[-x, x] for x in self.model.geom_size[geom]])))
          if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            radius = float(self.model.geom_size[geom, 0])
            local = np.asarray(list(itertools.product([-radius, radius], repeat=3)))
        points.append(local @ rot.T + data.geom_xpos[geom])
    for origin, vector, scale, _, _ in vectors:
      points.append(np.stack([origin, origin + scale * vector]))
    points = np.concatenate(points)
    low, high = points.min(axis=0), points.max(axis=0)
    self.camera.lookat[:] = (low + high) / 2
    # Bounding sphere fits both horizontal and vertical frusta with margin.
    angle = np.deg2rad(float(self.model.vis.global_.fovy) / 2)
    self.camera.distance = float(np.linalg.norm((high - low) / 2)) / np.sin(angle) / .78

  def frame(self, step, actual, reference, values, input_qpos):
    # Retain the endpoint of each original sample interval, including900.
    if (step + 1) % self.every:
      return
    vectors = []
    for slot in np.flatnonzero(values["mask"]):
      for body, sign in ((self.overlay.body1[slot], -1),
                         (self.overlay.body2[slot], 1)):
        if body in self.overlay.moving:
          vectors.append((values["position"][slot],
                          sign * values["force_on_geom2_world"][slot],
                          self.force_scale, [.1, 1, .8, 1], "N"))
    # The original three sphere COMs equal their free-body origins. This
    # checks display applicability and never changes simulation geometry.
    for body in self.overlay.moving:
      if np.any(self.model.body_ipos[body]):
        raise ValueError("Torque marker requires a body-origin COM")
      adr = int(self.model.jnt_qposadr[self.model.body_jntadr[body]])
      vectors.append((input_qpos[adr:adr + 3], values["body_torque_world"][body],
                      self.torque_scale, [1, .3, .9, 1], "Nm"))
    self._fit(actual, reference, vectors)
    scene = self._scene(actual)
    for slot in np.flatnonzero(values["mask"]):
      geom = scene.geoms[scene.ngeom]
      mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .003),
                        values["position"][slot], np.eye(3).reshape(-1),
                        np.array([.95, .95, .95, 1]))
      scene.ngeom += 1
    for origin, vector, scale, color, _ in vectors:
      if np.linalg.norm(vector) == 0:
        continue
      geom = scene.geoms[scene.ngeom]
      mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3),
                        np.zeros(3), np.eye(3).reshape(-1), np.asarray(color))
      mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .0035,
                          origin, origin + scale * vector)
      scene.ngeom += 1
    native_panel = self.renderer.render().copy()
    projections = [_project(scene, np.stack([origin, origin + scale * vector]),
                            self.width, self.height)
                   for origin, vector, scale, _, _ in vectors]
    markers = _project(scene, values["position"][values["mask"]],
                       self.width, self.height)
    reserved = []
    camera = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])
    right = np.cross(np.asarray(camera.forward), np.asarray(camera.up))
    for body in self.overlay.moving:
      geoms = np.flatnonzero(self.model.geom_bodyid == body)
      radius = max(float(self.model.geom_rbound[g]) for g in geoms)
      pr = _project(scene, np.stack([actual.xpos[body],
                                    actual.xpos[body] + radius * right]),
                    self.width, self.height)
      x, y = pr[0, :2] + [0, 40]
      size = max(7., abs(float(pr[1, 0] - pr[0, 0]))) + 4
      reserved.append([x-size, y-size, x+size, y+size])
    self._scene(reference)
    cpu_panel = self.renderer.render().copy()
    image = self.Image.new("RGB", (2 * self.width, self.height + 128), (20, 29, 42))
    image.paste(self.Image.fromarray(native_panel), (0, 40))
    image.paste(self.Image.fromarray(cpu_panel), (self.width, 40))
    draw = self.ImageDraw.Draw(image)
    for x, y, _ in markers:
      draw.ellipse([x-3, y+37, x+3, y+43], outline="white", width=1)
    def overlaps(a, b):
      return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])
    placed = []
    for (_, vector, _, _, units), projection in zip(vectors, projections):
      magnitude = float(np.linalg.norm(vector))
      if magnitude == 0:
        continue
      color = "#61ffdf" if units == "N" else "#ff6bdf"
      origin, end = projection[:, :2] + [0, 40]
      draw.line([tuple(origin), tuple(end)], fill=color, width=3)
      delta = end-origin
      length = float(np.linalg.norm(delta))
      if length > 0:
        direction = delta/length
        perpendicular = np.array([-direction[1], direction[0]])
        back = end-min(9., .4*length)*direction
        side = min(4., .22*length)*perpendicular
        draw.polygon([tuple(end), tuple(back+side), tuple(back-side)], fill=color)
      text = f"{magnitude:.3f} {units}"
      box = draw.textbbox((0, 0), text)
      width, height = box[2], box[3]
      candidates = []
      for dx in [8, -width-8, 24, -width-24]:
        for dy in [-16, -34, 7, 25]:
          x = float(np.clip(end[0]+dx, 4, self.width-width-8))
          y = float(np.clip(end[1]+dy, 42, self.height+24-height))
          rect = [x-2, y-2, x+width+2, y+height+2]
          count = int(sum(overlaps(rect, other) for other in placed+reserved))
          candidates.append((count, float(np.linalg.norm([x-end[0], y-end[1]])), x, y, rect))
      _, _, x, y, rect = min(candidates, key=lambda value: value[:2])
      placed.append(rect)
      draw.line([tuple(end), (x, y+height/2)], fill=color, width=1)
      draw.rectangle(rect, fill="#142332")
      draw.text((x, y), text, fill=color)
    draw.text((12, 8), "SDF chute | Native Metal", fill="white")
    draw.text((self.width + 12, 8), "CPU MuJoCo reference | poses only", fill="white")
    draw.text((12, self.height + 46),
              f"Native pose {float(actual.time):.3f}s | contact/force input {values['input_time']:.3f}s", fill="white")
    draw.text((12, self.height + 62),
              f"Native SDF candidates {values['sdf_count']} / all {values['all_count']} | SDF depth {1000 * values['sdf_penetration']:.3f} mm", fill="white")
    draw.text((12, self.height + 78),
              f"Native SDF force {values['sdf_force']:.3f} N | total body torque {values['body_torque']:.4f} Nm", fill="white")
    draw.text((12, self.height + 94),
              "Cyan: world force (8 mm/N) | magenta: body torque axis (350 mm/Nm)", fill="#b7c9dd")
    # Note: "1x playback" below describes the recorded GIF frame duration
    # (every * timestep), not interactive simulation wall-clock speed.
    draw.text((12, self.height + 110),
              "White: native candidate, including zero force | original physics | 1x playback", fill="#b7c9dd")
    self.frames.append(image)

  def close(self):
    self.renderer.close()
    if self.frames:
      self.path.parent.mkdir(parents=True, exist_ok=True)
      self.frames[0].save(self.path, save_all=True, append_images=self.frames[1:],
                          duration=self.duration, loop=0)
