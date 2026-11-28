"""Spatial tendon path lowering and CPU reference for MuJoCo 3.10.0 (milestone 008).

Ports the pinned spatial path from engine/engine_core_smooth.c mj_tendon and
engine/engine_util_misc.c (wrap_circle, wrap_inside, mju_wrap): site-led paths
with pulley divisors, site-to-site segments, and sphere/cylinder geom wrapping
with side-site selection. Fixed joint-led paths stay in tendons.py.

Pinned sources: engine/engine_core_smooth.c mj_tendon (spatial loop),
engine/engine_util_misc.c mju_wrap/wrap_circle/wrap_inside/length_circle.
"""
import math
import mujoco
import numpy as np
_MJMINVAL = 1e-15
_INT32_MAX = (1 << 31) - 1
_MAX_TOTAL_WRAP = 512

def _frozen(values, dtype):
    array = np.array(values, dtype=dtype, order='C', copy=True)
    if array.dtype.kind == 'f' and (not np.all(np.isfinite(array))):
        raise ValueError('tendon constants must be finite and float32-representable')
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)

def _is_intersect(p0, p1, p2, p3):
    """Port of pinned is_intersect: proper segment intersection test."""
    d = (p1[0] - p0[0]) * (p3[1] - p2[1]) - (p1[1] - p0[1]) * (p3[0] - p2[0])
    if abs(d) < _MJMINVAL:
        return False
    a = ((p3[0] - p2[0]) * (p0[1] - p2[1]) - (p3[1] - p2[1]) * (p0[0] - p2[0])) / d
    b = ((p1[0] - p0[0]) * (p0[1] - p2[1]) - (p1[1] - p0[1]) * (p0[0] - p2[0])) / d
    return 0 < a < 1 and 0 < b < 1

def _length_circle(p0, p1, ind, radius):
    """Port of pinned length_circle: arc length between unit tangent dirs."""
    p0n = [p0[0] / max(_MJMINVAL, math.hypot(*p0)), p0[1] / max(_MJMINVAL, math.hypot(*p0))]
    p1n = [p1[0] / max(_MJMINVAL, math.hypot(*p1)), p1[1] / max(_MJMINVAL, math.hypot(*p1))]
    dot = max(-1.0, min(1.0, p0n[0] * p1n[0] + p0n[1] * p1n[1]))
    angle = math.acos(dot)
    cross = p0[1] * p1[0] - p0[0] * p1[1]
    if cross > 0 and ind or (cross < 0 and (not ind)):
        angle = 2 * math.pi - angle
    return radius * angle

def wrap_circle(end, side, radius):
    """Port of pinned wrap_circle. Returns (wlen, pnt) or (-1, None)."""
    e = [float(end[0]), float(end[1]), float(end[2]), float(end[3])]
    sqlen0 = e[0] * e[0] + e[1] * e[1]
    sqlen1 = e[2] * e[2] + e[3] * e[3]
    sqrad = radius * radius
    if sqlen0 < sqrad or sqlen1 < sqrad or radius < _MJMINVAL:
        return (-1.0, None)
    dif = [e[2] - e[0], e[3] - e[1]]
    dd = dif[0] * dif[0] + dif[1] * dif[1]
    if dd < _MJMINVAL:
        return (-1.0, None)
    a = -(dif[0] * e[0] + dif[1] * e[1]) / dd
    a = max(0.0, min(1.0, a))
    tmp = [a * dif[0] + e[0], a * dif[1] + e[1]]
    if tmp[0] * tmp[0] + tmp[1] * tmp[1] > sqrad and (side is None or side[0] * tmp[0] + side[1] * tmp[1] >= 0):
        return (-1.0, None)
    sqrt0 = math.sqrt(max(0.0, sqlen0 - sqrad))
    sqrt1 = math.sqrt(max(0.0, sqlen1 - sqrad))
    sol = [[None, None], [None, None]]
    good = [0.0, 0.0]
    for i in range(2):
        sgn = 1 if i == 0 else -1
        s00 = [(e[0] * sqrad + sgn * radius * e[1] * sqrt0) / sqlen0, (e[1] * sqrad - sgn * radius * e[0] * sqrt0) / sqlen0]
        s01 = [(e[2] * sqrad - sgn * radius * e[3] * sqrt1) / sqlen1, (e[3] * sqrad + sgn * radius * e[2] * sqrt1) / sqlen1]
        sol[i][0], sol[i][1] = (s00, s01)
        if side is not None:
            t = [s00[0] + s01[0], s00[1] + s01[1]]
            n = math.hypot(*t)
            if n < _MJMINVAL:
                good[i] = -10000.0
            else:
                good[i] = t[0] / n * side[0] + t[1] / n * side[1]
        else:
            t = [s00[0] - s01[0], s00[1] - s01[1]]
            good[i] = -(t[0] * t[0] + t[1] * t[1])
        if _is_intersect(e[:2], s00, e[2:], s01):
            good[i] = -10000.0
    i = 0 if good[0] > good[1] else 1
    pnt = [sol[i][0][0], sol[i][0][1], sol[i][1][0], sol[i][1][1]]
    if _is_intersect(e[:2], pnt[:2], e[2:], pnt[2:]):
        return (-1.0, None)
    return (_length_circle(pnt[:2], pnt[2:], i, radius), pnt)

def wrap_inside(end, radius):
    """Port of pinned wrap_inside (Newton solve). Returns (wlen, pnt) or (r, None)."""
    e = [float(end[0]), float(end[1]), float(end[2]), float(end[3])]
    maxiter, zinit, tol = (20, 1 - 1e-07, 1e-06)
    len0 = math.hypot(e[0], e[1])
    len1 = math.hypot(e[2], e[3])
    dif = [e[2] - e[0], e[3] - e[1]]
    dd = dif[0] * dif[0] + dif[1] * dif[1]
    if len0 <= radius or len1 <= radius or radius < _MJMINVAL or (len0 < _MJMINVAL) or (len1 < _MJMINVAL):
        return (-1.0, None)
    if dd > _MJMINVAL:
        a = -(dif[0] * e[0] + dif[1] * e[1]) / dd
        if 0 < a < 1:
            tmp = [e[0] + a * dif[0], e[1] + a * dif[1]]
            if math.hypot(*tmp) <= radius:
                return (-1.0, None)
    pnt = [0.5 * (e[0] + e[2]), 0.5 * (e[1] + e[3])]
    n = math.hypot(*pnt)
    pnt = [pnt[0] / n * radius, pnt[1] / n * radius, pnt[0] / n * radius, pnt[1] / n * radius]
    A, B = (radius / len0, radius / len1)
    cosG = (len0 * len0 + len1 * len1 - dd) / (2 * len0 * len1)
    if cosG < -1 + _MJMINVAL:
        return (-1.0, None)
    if cosG > 1 - _MJMINVAL:
        return (0.0, pnt)
    G = math.acos(max(-1.0, min(1.0, cosG)))
    z = zinit
    f = math.asin(A * z) + math.asin(B * z) - 2 * math.asin(z) + G
    if f > 0:
        return (0.0, pnt)
    it = 0
    while it < maxiter and abs(f) > tol:
        df = A / max(_MJMINVAL, math.sqrt(max(0.0, 1 - z * z * A * A))) + B / max(_MJMINVAL, math.sqrt(max(0.0, 1 - z * z * B * B))) - 2 / max(_MJMINVAL, math.sqrt(max(0.0, 1 - z * z)))
        if df > -_MJMINVAL:
            return (0.0, pnt)
        z1 = z - f / df
        if z1 > z:
            return (0.0, pnt)
        z = z1
        f = math.asin(A * z) + math.asin(B * z) - 2 * math.asin(z) + G
        if f > tol:
            return (0.0, pnt)
        it += 1
    if it >= maxiter:
        return (0.0, pnt)
    if e[0] * e[3] - e[1] * e[2] > 0:
        vec = [e[0], e[1]]
        ang = math.asin(z) - math.asin(A * z)
    else:
        vec = [e[2], e[3]]
        ang = math.asin(z) - math.asin(B * z)
    n = math.hypot(*vec)
    vec = [vec[0] / n, vec[1] / n]
    px = radius * (math.cos(ang) * vec[0] - math.sin(ang) * vec[1])
    py = radius * (math.sin(ang) * vec[0] + math.cos(ang) * vec[1])
    return (0.0, [px, py, px, py])

def tendon_wrap_point(x0, x1, xpos, xmat, radius, wraptype, side):
    """Port of pinned mju_wrap. Returns (wlen, wp0, wp1) or (-1, None, None)."""
    sphere = int(mujoco.mjtWrap.mjWRAP_SPHERE)
    cylinder = int(mujoco.mjtWrap.mjWRAP_CYLINDER)
    if wraptype not in (sphere, cylinder):
        raise ValueError('wrapping object must be a sphere or cylinder geom')
    x0 = np.asarray(x0, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    xpos = np.asarray(xpos, dtype=np.float64)
    Rm = np.asarray(xmat, dtype=np.float64).reshape(3, 3)
    p = [Rm.T @ (x0 - xpos), Rm.T @ (x1 - xpos)]
    if np.linalg.norm(p[0]) < _MJMINVAL or np.linalg.norm(p[1]) < _MJMINVAL:
        return (-1.0, None, None)
    if wraptype == sphere:
        axis0 = p[0] / np.linalg.norm(p[0])
        normal = np.cross(p[0], p[1])
        nrm = np.linalg.norm(normal)
        if nrm < _MJMINVAL:
            i = int(np.argmax(np.abs(axis0)))
            axis1 = np.array([1.0, 1.0, 1.0])
            axis1[i] = 0.0
            normal = np.cross(axis0, axis1)
            normal = normal / np.linalg.norm(normal)
        else:
            normal = normal / nrm
        axis1 = np.cross(normal, axis0)
        axis1 = axis1 / np.linalg.norm(axis1)
        axes = [axis0, axis1]
    else:
        axes = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
    d = [float(p[0] @ axes[0]), float(p[0] @ axes[1]), float(p[1] @ axes[0]), float(p[1] @ axes[1])]
    sd = None
    s = None
    if side is not None:
        s = Rm.T @ (np.asarray(side, dtype=np.float64) - xpos)
        sd = [float(s @ axes[0]), float(s @ axes[1])]
        n = math.hypot(*sd)
        if n > _MJMINVAL:
            sd = [sd[0] / n * radius, sd[1] / n * radius]
        else:
            sd = [0.0, 0.0]
    if side is not None and np.linalg.norm(s) < radius:
        wlen, pnt = wrap_inside(d, radius)
    else:
        wlen, pnt = wrap_circle(d, sd, radius)
    if wlen < 0 or pnt is None:
        return (-1.0, None, None)
    res = []
    for i in range(2):
        res.extend(axes[0] * pnt[2 * i] + axes[1] * pnt[2 * i + 1])
    res = np.array(res, dtype=np.float64)
    if wraptype == cylinder:
        L0 = math.hypot(p[0][0] - res[0], p[0][1] - res[1])
        L1 = math.hypot(p[1][0] - res[3], p[1][1] - res[4])
        res[2] = p[0][2] + (p[1][2] - p[0][2]) * L0 / (L0 + wlen + L1)
        res[5] = p[0][2] + (p[1][2] - p[0][2]) * (L0 + wlen) / (L0 + wlen + L1)
        height = abs(res[5] - res[2])
        wlen = math.sqrt(wlen * wlen + height * height)
    wp0 = Rm @ res[:3] + xpos
    wp1 = Rm @ res[3:] + xpos
    return (wlen, wp0, wp1)

class SpatialTendonModel:
    """Immutable spatial tendon path lowering for MuJoCo 3.10.0.

  Admits site-led paths with PULLEY divisors, SITE segments and
  SPHERE/CYLINDER geom wraps with side-site selection. Joint-led (fixed)
  paths stay in tendons.FixedTendonModel. Tendon spring/damper/armature,
  limit, friction and equality parameters are carried for the dynamics and
  constraint stages.
  """

    def __init__(self, model):
        if mujoco.__version__ != '3.10.0':
            raise RuntimeError(f'spatial tendon lowering requires MuJoCo 3.10.0; found {mujoco.__version__}')
        if not isinstance(model, mujoco.MjModel):
            raise TypeError('model must be a compiled mujoco.MjModel')
        ntendon = int(model.ntendon)
        if ntendon < 0 or ntendon > _INT32_MAX:
            raise ValueError('tendon dimensions exceed int32')
        wrap_joint = int(mujoco.mjtWrap.mjWRAP_JOINT)
        wrap_pulley = int(mujoco.mjtWrap.mjWRAP_PULLEY)
        wrap_site = int(mujoco.mjtWrap.mjWRAP_SITE)
        wrap_sphere = int(mujoco.mjtWrap.mjWRAP_SPHERE)
        wrap_cyl = int(mujoco.mjtWrap.mjWRAP_CYLINDER)
        nsite, ngeom = (int(model.nsite), int(model.ngeom))
        self.nq, self.nv, self.nsite, self.ntendon = (int(model.nq), int(model.nv), nsite, ntendon)
        self.paths = []
        for tendon in range(ntendon):
            start, count = (int(model.tendon_adr[tendon]), int(model.tendon_num[tendon]))
            if count <= 0:
                raise ValueError(f'tendon {tendon}: empty wrap path')
            types = [int(model.wrap_type[w]) for w in range(start, start + count)]
            objids = [int(model.wrap_objid[w]) for w in range(start, start + count)]
            prms = [float(model.wrap_prm[w]) for w in range(start, start + count)]
            if types[0] == wrap_joint:
                self.paths.append(None)
                continue
            if types[0] != wrap_site:
                raise ValueError(f'tendon {tendon}: spatial paths must start with a site')
            if any((t == wrap_joint for t in types)):
                raise ValueError(f'tendon {tendon}: joint wraps are unsupported in spatial paths (owned by fixed model)')
            if any((t not in (wrap_site, wrap_pulley, wrap_sphere, wrap_cyl) for t in types)):
                raise ValueError(f'tendon {tendon}: unknown wrap type')
            for k, (t, o) in enumerate(zip(types, objids)):
                if t == wrap_site and (not 0 <= o < nsite):
                    raise ValueError(f'tendon {tendon}: site id out of range')
                if t == wrap_pulley and (not (np.isfinite(prms[k]) and prms[k] > 0)):
                    raise ValueError(f'tendon {tendon}: pulley divisor must be finite and positive')
                if t in (wrap_sphere, wrap_cyl):
                    if not 0 <= o < ngeom:
                        raise ValueError(f'tendon {tendon}: wrap geom out of range')
                    gt = int(model.geom_type[o])
                    if t == wrap_sphere and gt != int(mujoco.mjtGeom.mjGEOM_SPHERE):
                        raise ValueError(f'tendon {tendon}: sphere wraps require sphere geoms')
                    if t == wrap_cyl and gt != int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                        raise ValueError(f'tendon {tendon}: cylinder wraps require cylinder geoms')
                    sideid = int(round(prms[k]))
                    if sideid != -1 and (not 0 <= sideid < nsite):
                        raise ValueError(f'tendon {tendon}: side site out of range')
            self.paths.append({'start': start, 'count': count, 'types': types, 'objids': objids, 'prms': prms})
        self.has_spatial = any((p is not None for p in self.paths))
        arm = np.asarray(model.tendon_armature, dtype=np.float64)
        for tendon in range(ntendon):
            if arm[tendon] > 0 and self.paths[tendon] is not None:
                if any((t in (wrap_sphere, wrap_cyl) for t in self.paths[tendon]['types'])):
                    raise ValueError(f'tendon {tendon}: wrapped spatial tendon armature is unsupported (rejected upstream; site-only armature is supported)')
        self.flat_types, self.flat_objids, self.flat_prms = ([], [], [])
        self.flat_offset, self.flat_count = ([], [])
        for p in self.paths:
            self.flat_offset.append(len(self.flat_types))
            if p is None:
                self.flat_count.append(0)
                continue
            self.flat_types.extend(p['types'])
            self.flat_objids.extend(p['objids'])
            self.flat_prms.extend(p['prms'])
            self.flat_count.append(len(p['types']))
        if len(self.flat_types) > _MAX_TOTAL_WRAP:
            raise ValueError(f'spatial tendon wraps ({len(self.flat_types)}) exceed the native cap {_MAX_TOTAL_WRAP}')
        self.stiffness = _frozen(model.tendon_stiffness, np.float32)
        self.stiffnesspoly = _frozen(np.asarray(model.tendon_stiffnesspoly).reshape(ntendon, 2) if ntendon else np.zeros((0, 2)), np.float32)
        self.damping = _frozen(model.tendon_damping, np.float32)
        self.dampingpoly = _frozen(np.asarray(model.tendon_dampingpoly).reshape(ntendon, 2) if ntendon else np.zeros((0, 2)), np.float32)
        self.spring_range = _frozen(np.asarray(model.tendon_lengthspring).reshape(ntendon, 2) if ntendon else np.zeros((0, 2)), np.float32)
        self.armature = _frozen(model.tendon_armature, np.float32)
        if np.any(np.asarray(self.armature) < 0) or np.any(np.asarray(self.damping) < 0):
            raise ValueError('tendon armature and damping must be nonnegative')
        self.limited = _frozen(model.tendon_limited, np.int32)
        self.range = _frozen(np.asarray(model.tendon_range).reshape(ntendon, 2) if ntendon else np.zeros((0, 2)), np.float32)
        self.margin = _frozen(model.tendon_margin, np.float32)
        self.solref_limit = _frozen(np.asarray(model.tendon_solref_lim).reshape(ntendon, 2) if ntendon else np.zeros((0, 2)), np.float32)
        self.solimp_limit = _frozen(np.asarray(model.tendon_solimp_lim).reshape(ntendon, 5) if ntendon else np.zeros((0, 5)), np.float32)
        self.frictionloss = _frozen(model.tendon_frictionloss, np.float32)
        self.solref_friction = _frozen(np.asarray(model.tendon_solref_fri).reshape(ntendon, 2) if ntendon else np.zeros((0, 2)), np.float32)
        self.solimp_friction = _frozen(np.asarray(model.tendon_solimp_fri).reshape(ntendon, 5) if ntendon else np.zeros((0, 5)), np.float32)
        for name in ('tendon_stiffness', 'tendon_damping', 'tendon_armature', 'tendon_range', 'tendon_margin', 'tendon_frictionloss'):
            arr = np.asarray(getattr(model, name))
            if not np.all(np.isfinite(arr)):
                raise ValueError(f'{name} must be finite')
        lim = np.asarray(self.limited)
        rng = np.asarray(self.range, dtype=np.float64)
        if np.any(lim & (rng[:, 0] > rng[:, 1])):
            raise ValueError('limited tendon ranges must be ordered')
        if np.any(np.asarray(self.frictionloss) < 0):
            raise ValueError('tendon friction loss must be nonnegative')

def spatial_length_reference(model, tendon, site_xpos, geom_xpos=None, geom_xmat=None):
    """Independent pinned mj_tendon port: length of one spatial tendon."""
    meta = SpatialTendonModel(model)
    path = meta.paths[tendon]
    if path is None:
        raise ValueError('tendon is a fixed joint path (owned by FixedTendonModel)')
    wrap_site = int(mujoco.mjtWrap.mjWRAP_SITE)
    wrap_pulley = int(mujoco.mjtWrap.mjWRAP_PULLEY)
    wrap_sphere = int(mujoco.mjtWrap.mjWRAP_SPHERE)
    wrap_cyl = int(mujoco.mjtWrap.mjWRAP_CYLINDER)
    types, objids, prms = (path['types'], path['objids'], path['prms'])
    count = path['count']
    length, divisor, j = (0.0, 1.0, 0)
    while j < count - 1:
        t0, t1 = (types[j], types[j + 1])
        id0, id1 = (objids[j], objids[j + 1])
        if t0 == wrap_pulley or t1 == wrap_pulley:
            if t0 == wrap_pulley:
                divisor = prms[j]
            j += 1
            continue
        p0 = np.asarray(site_xpos[id0], dtype=np.float64)
        if t1 in (wrap_sphere, wrap_cyl):
            wraptype, wrapid = (t1, id1)
            t1 = types[j + 2]
            id1 = objids[j + 2]
            sideid = int(round(prms[j + 1]))
            side = np.asarray(site_xpos[sideid], dtype=np.float64) if sideid >= 0 else None
            gid = wrapid
            wlen, wp0, wp1 = tendon_wrap_point(p0, np.asarray(site_xpos[id1], dtype=np.float64), np.asarray(geom_xpos[gid], dtype=np.float64), np.asarray(geom_xmat[gid], dtype=np.float64).reshape(3, 3), float(np.asarray(model.geom_size)[gid, 0]), wraptype, side)
            if wlen < 0:
                length += float(np.linalg.norm(np.asarray(site_xpos[id1]) - p0)) / divisor
            else:
                length += (float(np.linalg.norm(wp0 - p0)) + wlen + float(np.linalg.norm(np.asarray(site_xpos[id1]) - wp1))) / divisor
            j += 2
        else:
            length += float(np.linalg.norm(np.asarray(site_xpos[id1]) - p0)) / divisor
            j += 1
    return length
_MAX_WRAP = 8

class MetalSpatialTendonDynamics:
    """Native MPS spatial tendon kinematics + passive-force stage (milestone 008)."""

    def __init__(self, model, batch_size=1, *, armature_storage='dense', velocity_derivative_layout=None, _original013_created=None):

        def _original013_create(field, tensor):
            if _original013_created is not None:
                _original013_created('constructor.secondary.' + '_spatial_tendons' + '.' + field, tensor)
            return tensor
        import torch
        from pathlib import Path as _Path
        self._torch = torch
        self._meta = SpatialTendonModel(model)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        self.batch_size = batch_size
        if armature_storage not in ('dense', 'external'):
            raise ValueError("armature_storage must be 'dense' or 'external'")
        self.armature_storage = armature_storage
        meta = self._meta
        nq, nv, nt = (meta.nq, meta.nv, meta.ntendon)
        self._device = torch.device('mps')
        from mujoco_metal.source_identity import compile_metal_shader
        lib = compile_metal_shader((_Path(__file__).parent / 'shaders' / 'tendons.metal').read_text(), torch)
        self._kin_kernel = lib.spatial_tendon_kinematics
        self._velocity_kernel = lib.spatial_tendon_velocity
        self._force_kernel = lib.spatial_tendon_forces
        self._actuator_state_kernel = lib.spatial_tendon_actuator_state
        self._dots_kernel = lib.spatial_armature_dots
        self._bias_kernel = lib.spatial_armature_bias
        self._velocity_derivative_layout = velocity_derivative_layout
        if velocity_derivative_layout is not None:
            if int(velocity_derivative_layout.diagonal_slots.size) != nv:
                raise ValueError('velocity derivative layout nv does not match spatial tendon model')
            from mujoco_metal.metal_kinematics import _validate_workspace_index_capacity
            _validate_workspace_index_capacity(batch_size, {'spatial_tendon.coo_damping_dims': 5, 'spatial_tendon.coo_edges': max(int(velocity_derivative_layout.edge_count), 1)}, {'nv': nv, 'edges': int(velocity_derivative_layout.edge_count)})
            self._coo_damping_lib = compile_metal_shader((_Path(__file__).parent / 'shaders' / 'spatial_tendon_derivative.metal').read_text(), torch)
            self._coo_damping_kernel = self._coo_damping_lib.spatial_tendon_damping_coo
            self._coo_damping_dims = _original013_create('_coo_damping_dims', torch.tensor([nv, nt, batch_size, int(velocity_derivative_layout.edge_count), int(bool(int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_DAMPER)))], dtype=torch.int32, device=self._device))
        else:
            self._coo_damping_lib = None
            self._coo_damping_kernel = None
            self._coo_damping_dims = None

        def tensor(values, dtype=torch.float32):
            arr = np.array(values, dtype=np.int32 if dtype == torch.int32 else np.float32, order='C', copy=True)
            if arr.dtype == np.float32 and (not np.all(np.isfinite(arr))):
                raise ValueError('spatial tendon constants must be finite float32')
            if arr.size == 0:
                arr = np.zeros(1, dtype=arr.dtype)
            return torch.as_tensor(arr, dtype=dtype, device=self._device)
        self._types = _original013_create('_types', tensor(np.asarray(meta.flat_types if meta.flat_types else [0], dtype=np.int32), torch.int32))
        self._objids = _original013_create('_objids', tensor(np.asarray(meta.flat_objids if meta.flat_objids else [-1], dtype=np.int32), torch.int32))
        self._prms = _original013_create('_prms', tensor(np.asarray(meta.flat_prms if meta.flat_prms else [0.0], dtype=np.float32)))
        self._offset = _original013_create('_offset', tensor(np.asarray(meta.flat_offset if nt else [0], dtype=np.int32), torch.int32))
        self._count = _original013_create('_count', tensor(np.asarray(meta.flat_count if nt else [0], dtype=np.int32), torch.int32))
        nbody, njnt = (int(model.nbody), int(model.njnt))
        self._nbody = nbody
        self._njnt = njnt
        self._geom_type = _original013_create('_geom_type', tensor(model.geom_type if ngeom0(model) else np.zeros(1, dtype=np.int32), torch.int32))
        self._geom_bodyid = _original013_create('_geom_bodyid', tensor(model.geom_bodyid if ngeom0(model) else np.zeros(1, dtype=np.int32), torch.int32))
        self._geom_size = _original013_create('_geom_size', tensor(np.asarray(model.geom_size).reshape(-1) if ngeom0(model) else np.zeros(3, dtype=np.float32)))
        self._site_bodyid = _original013_create('_site_bodyid', tensor(model.site_bodyid if meta.nsite else np.zeros(1, dtype=np.int32), torch.int32))
        self._body_rootid = _original013_create('_body_rootid', tensor(model.body_rootid, torch.int32))
        self._body_weldid = _original013_create('_body_weldid', tensor(model.body_weldid, torch.int32))
        self._body_dofadr = _original013_create('_body_dofadr', tensor(model.body_dofadr, torch.int32))
        self._body_dofnum = _original013_create('_body_dofnum', tensor(model.body_dofnum, torch.int32))
        self._dof_parentid = _original013_create('_dof_parentid', tensor(model.dof_parentid if meta.nv else np.zeros(1, dtype=np.int32), torch.int32))
        self._dof_bodyid = _original013_create('_dof_bodyid', tensor(model.dof_bodyid if meta.nv else np.zeros(1, dtype=np.int32), torch.int32))
        dof_is_quat = np.zeros(max(meta.nv, 1), dtype=np.int32)
        for j in range(njnt):
            typ = int(model.jnt_type[j])
            da = int(model.jnt_dofadr[j])
            nd = 6 if typ == 0 else 3 if typ == 1 else 1
            for q in range(nd):
                if 0 <= da + q < meta.nv:
                    dof_is_quat[da + q] = 1 if typ == 1 or (typ == 0 and q >= 3) else 0
        self._dof_is_quat = _original013_create('_dof_is_quat', tensor(dof_is_quat, torch.int32))
        self._jnt_type = _original013_create('_jnt_type', tensor(model.jnt_type if njnt else np.zeros(1, dtype=np.int32), torch.int32))
        self._jnt_dofadr = _original013_create('_jnt_dofadr', tensor(model.jnt_dofadr if njnt else np.zeros(1, dtype=np.int32), torch.int32))
        self._body_parentid = _original013_create('_body_parentid', tensor(model.body_parentid, torch.int32))
        self._body_jntadr = _original013_create('_body_jntadr', tensor(model.body_jntadr, torch.int32))
        self._body_jntnum = _original013_create('_body_jntnum', tensor(model.body_jntnum, torch.int32))
        self._dims = _original013_create('_dims', tensor([nv, nt, meta.nsite, ngeom0(model), nbody, njnt, len(meta.flat_types), batch_size] + [1] * batch_size + [0, 0, 0], torch.int32))
        tendon_trn = int(mujoco.mjtTrn.mjTRN_TENDON)
        actuator_rows = []
        for actuator in range(int(model.nu)):
            trnid = np.asarray(model.actuator_trnid[actuator], dtype=np.int32)
            tendon = int(trnid[0])
            if int(model.actuator_trntype[actuator]) == tendon_trn and 0 <= tendon < nt and (meta.paths[tendon] is not None):
                actuator_rows.append((actuator, tendon, float(model.actuator_gear[actuator, 0])))
        self._actuator_state_row_count = len(actuator_rows)
        row_map = np.zeros((max(len(actuator_rows), 1), 2), dtype=np.int32)
        row_gear = np.zeros((max(len(actuator_rows), 1),), dtype=np.float32)
        if actuator_rows:
            row_map[:len(actuator_rows)] = np.asarray([(a, t) for a, t, _ in actuator_rows], dtype=np.int32)
            row_gear[:len(actuator_rows)] = np.asarray([g for _, _, g in actuator_rows], dtype=np.float32)
        self._actuator_state_map = _original013_create('_actuator_state_map', tensor(row_map.reshape(-1), torch.int32))
        self._actuator_state_gear = _original013_create('_actuator_state_gear', tensor(row_gear))
        self._actuator_state_dims = _original013_create('_actuator_state_dims', tensor([batch_size, int(model.nu), max(nv, 1), len(actuator_rows), nt] + [1] * batch_size, torch.int32))
        self._stiffness = _original013_create('_stiffness', tensor(meta.stiffness))
        self._stiffnesspoly = _original013_create('_stiffnesspoly', tensor(meta.stiffnesspoly.reshape(-1)))
        self._damping = _original013_create('_damping', tensor(meta.damping))
        self._dampingpoly = _original013_create('_dampingpoly', tensor(meta.dampingpoly.reshape(-1)))
        self._spring_range = _original013_create('_spring_range', tensor(meta.spring_range.reshape(-1)))
        self._armature = _original013_create('_armature', tensor(meta.armature))
        dis = int(model.opt.disableflags)
        self._spring_off = bool(dis & int(mujoco.mjtDisableBit.mjDSBL_SPRING))
        self._damper_off = bool(dis & int(mujoco.mjtDisableBit.mjDSBL_DAMPER))
        ancestor = np.zeros((max(nv, 1), max(nv, 1)), dtype=np.float32)
        for dof in range(nv):
            anc = dof
            while anc >= 0:
                ancestor[dof, anc] = 1.0
                ancestor[anc, dof] = 1.0
                anc = int(model.dof_parentid[anc])
        self._ancestor = _original013_create('_ancestor', tensor(ancestor.reshape(-1)))
        b = batch_size
        self._ws = {'length': _original013_create('_ws.length', torch.zeros(b * max(nt, 1), dtype=torch.float32, device=self._device)), 'velocity': _original013_create('_ws.velocity', torch.zeros(b * max(nt, 1), dtype=torch.float32, device=self._device)), 'jacobian': _original013_create('_ws.jacobian', torch.zeros(b * max(nt, 1) * max(nv, 1), dtype=torch.float32, device=self._device)), 'dots': _original013_create('_ws.dots', torch.zeros(b * max(nt, 1), dtype=torch.float32, device=self._device)), 'qfrc': _original013_create('_ws.qfrc', torch.zeros(b * max(nv, 1), dtype=torch.float32, device=self._device)), 'damping': _original013_create('_ws.damping', torch.zeros(b * max(nv, 1) * max(nv, 1), dtype=torch.float32, device=self._device)), 'armature': _original013_create('_ws.armature', torch.zeros(b * max(nv, 1) * max(nv, 1), dtype=torch.float32, device=self._device)) if armature_storage == 'dense' else _original013_create('_ws.armature', torch.zeros(1, dtype=torch.float32, device=self._device))}
        self._site_source_kernel = None
        self._source_pose = None
        self._source_path = None
        if any((path is not None and all((kind in (2, 3) for kind in path['types'])) for path in meta.paths)):
            source_lib = compile_metal_shader((_Path(__file__).parent / 'shaders' / 'spatial_tendon_sites.metal').read_text(), torch)
            self._site_source_kernel = source_lib.spatial_tendon_site_source
            width = 3 * meta.nsite + 7 * nbody + 6 * njnt
            self._source_pose = _original013_create('_source_pose', torch.zeros((b, 2, width), dtype=torch.float32, device=self._device))
            constants = np.asarray(meta.flat_prms, dtype=np.float64)
            high = constants.astype(np.float32)
            low = (constants - high.astype(np.float64)).astype(np.float32)
            self._source_path = _original013_create('_source_path', tensor(np.concatenate((high, low))))
        self._dummy = _original013_create('_dummy', torch.zeros(1, dtype=torch.float32, device=self._device))

    def actuator_moment_overlay(self, actuator_meta, spatial_jac):
        """Gear-scaled moment rows for TENDON actuators on spatial tendons.

    Returns [B, nu, nv] (zeros except qualifying actuators) or None when no
    actuator targets a spatial tendon. Fixed-tendon rows stay zero here; the
    actuator stage owns those maps. Length/velocity rows are handled by
    apply_spatial_tendon_state.
    """
        import mujoco as _mj
        torch = self._torch
        meta = self._meta
        trn_tendon = int(_mj.mjtTrn.mjTRN_TENDON)
        rows = []
        for a in range(actuator_meta.nu):
            if int(np.asarray(actuator_meta.trntype)[a]) != trn_tendon:
                continue
            tid = int(np.asarray(actuator_meta.trnid)[a, 0])
            if tid < 0 or tid >= meta.ntendon:
                continue
            if meta.paths[tid] is None:
                continue
            gear = float(np.asarray(actuator_meta.gear)[a, 0])
            rows.append((a, tid, gear))
        if not rows:
            return None
        b = self.batch_size
        nv = max(meta.nv, 1)
        out = torch.zeros((b, actuator_meta.nu, nv), dtype=torch.float32, device=self._device)
        for a, tid, gear in rows:
            out[:, a, :] = gear * spatial_jac[:, tid, :nv]
        return out

    def apply_spatial_tendon_state(self, actuator_meta, spatial_kin, kin, *, world_mask=None):
        """Complete spatial-tendon actuator inputs (R1).

    Overwrites length/velocity rows and adds gear-scaled moment rows for
    TENDON actuators targeting spatial tendons, so affine gains/biases,
    servos, muscles and DC mechanics consume true tendon state. Fixed rows
    are untouched. Operates device-side on borrowed views, no readback.
    Returns True when any actuator was updated.
    """
        import mujoco as _mj
        meta = self._meta
        trn_tendon = int(_mj.mjtTrn.mjTRN_TENDON)
        rows = []
        for a in range(actuator_meta.nu):
            if int(np.asarray(actuator_meta.trntype)[a]) != trn_tendon:
                continue
            tid = int(np.asarray(actuator_meta.trnid)[a, 0])
            if tid < 0 or tid >= meta.ntendon:
                continue
            if meta.paths[tid] is None:
                continue
            rows.append((a, tid, float(np.asarray(actuator_meta.gear)[a, 0])))
        if not rows:
            return False
        if world_mask is not None:
            torch = self._torch
            if not isinstance(world_mask, torch.Tensor) or world_mask.dtype != torch.int32 or tuple(world_mask.shape) != (self.batch_size,) or (world_mask.device.type != 'mps') or (not world_mask.is_contiguous()):
                raise ValueError('world_mask must be contiguous int32 MPS [batch_size]')
            dims = self._actuator_state_dims
            dims[0] = self.batch_size
            dims[1] = int(actuator_meta.nu)
            dims[2] = max(int(self._meta.nv), 1)
            dims[3] = self._actuator_state_row_count
            dims[4] = int(self._meta.ntendon)
            dims[5:5 + self.batch_size].copy_(world_mask)
            self._actuator_state_kernel(spatial_kin['length'].reshape(-1), spatial_kin['velocity'].reshape(-1), spatial_kin['jacobian'].reshape(-1), self._actuator_state_map, self._actuator_state_gear, dims, kin['length'].reshape(-1), kin['velocity'].reshape(-1), kin['moment'].reshape(-1), threads=(self.batch_size,), group_size=(1,))
            return True
        for a, tid, gear in rows:
            kin['length'][:, a].copy_(gear * spatial_kin['length'][:, tid])
            kin['velocity'][:, a].copy_(gear * spatial_kin['velocity'][:, tid])
            kin['moment'][:, a, :].add_(gear * spatial_kin['jacobian'][:, tid, :kin['moment'].shape[2]])
        return True

    def _check(self, value, name, shape):
        torch = self._torch
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape) or value.dtype != torch.float32 or (value.device.type != 'mps') or (not value.is_contiguous()):
            raise ValueError(f'{name} must be contiguous float32 MPS with shape {shape}')

    def run_kinematics(self, qvel, poses, *, world_mask=None):
        """Compute per-tendon length/velocity/dense Jacobian from FK poses."""
        torch = self._torch
        meta = self._meta
        b, nv, nt = (self.batch_size, meta.nv, meta.ntendon)
        if world_mask is not None:
            if not isinstance(world_mask, torch.Tensor) or world_mask.dtype != torch.int32 or tuple(world_mask.shape) != (b,) or (world_mask.device.type != 'mps') or (not world_mask.is_contiguous()):
                raise ValueError('world_mask must be contiguous int32 MPS [batch_size]')
            self._dims[8:8 + b].copy_(world_mask)
        else:
            self._dims[8:8 + b].fill_(1)
        if nv:
            self._check(qvel, 'qvel', (b, max(nv, 1)))
            qvel_flat = qvel.reshape(-1)
        else:
            qvel_flat = self._dummy
        source_fields = (('site_pos', meta.nsite, 3), ('body_pos', self._nbody, 3), ('body_quat', self._nbody, 4), ('joint_anchor', self._njnt, 3), ('joint_axis', self._njnt, 3))
        source_available = self._site_source_kernel is not None and all((name + '_low' in poses and name + '_tail' in poses for name, _, _ in source_fields))
        if source_available:
            for name, count, width in source_fields:
                for suffix in ('', '_low', '_tail'):
                    self._check(poses[name + suffix], name + suffix, (b, count, width))
        w = self._ws
        site_pos = poses['site_pos'].reshape(-1) if meta.nsite else self._dummy
        self._kin_kernel(qvel_flat, site_pos, poses['geom_pos'].reshape(-1), poses['geom_quat'].reshape(-1), self._geom_size, poses['body_pos'].reshape(-1), poses['body_quat'].reshape(-1), poses['joint_anchor'].reshape(-1), poses['joint_axis'].reshape(-1), self._types.reshape(-1), self._objids.reshape(-1), self._prms.reshape(-1), self._offset, self._count, self._geom_type, self._geom_bodyid, self._site_bodyid, self._jnt_type, self._jnt_dofadr, self._body_parentid, self._body_jntadr, self._body_jntnum, self._dims, w['length'], w['velocity'], w['jacobian'], threads=(b,), group_size=(1,))
        if source_available:
            cursor = 0
            for name, count, width in source_fields:
                size = count * width
                self._source_pose[:, 0, cursor:cursor + size].copy_(poses[name].reshape(b, size))
                self._source_pose[:, 1, cursor:cursor + size].copy_((poses[name + '_low'] + poses[name + '_tail']).reshape(b, size))
                cursor += size
            self._site_source_kernel(self._source_pose.reshape(-1), self._source_path, qvel_flat, self._types, self._objids, self._offset, self._count, self._site_bodyid, self._body_parentid, self._body_jntadr, self._body_jntnum, self._jnt_type, self._jnt_dofadr, self._dims, w['length'], w['velocity'], w['jacobian'], threads=(b * max(nt, 1),), group_size=(1,))
        return {'length': w['length'].reshape(b, max(nt, 1)), 'velocity': w['velocity'].reshape(b, max(nt, 1)), 'jacobian': w['jacobian'].reshape(b, max(nt, 1), max(nv, 1))}

    def run_velocity_kinematics(self, position_kin, qvel, *, world_mask=None):
        """Reuse cached tendon paths/Jacobians while updating their speeds."""
        b, nt, nv = (self.batch_size, self._meta.ntendon, self._meta.nv)
        self._check(qvel, 'qvel', (b, nv))
        self._check(position_kin['length'], 'length', (b, max(nt, 1)))
        self._check(position_kin['jacobian'], 'jacobian', (b, max(nt, 1), max(nv, 1)))
        velocity = self._ws['velocity'].reshape(b, max(nt, 1))
        if world_mask is not None:
            if not isinstance(world_mask, self._torch.Tensor) or world_mask.dtype != self._torch.int32 or tuple(world_mask.shape) != (b,) or (world_mask.device.type != 'mps') or (not world_mask.is_contiguous()):
                raise ValueError('world_mask must be contiguous int32 MPS [batch_size]')
            self._dims[8:8 + b].copy_(world_mask)
            self._velocity_kernel(qvel.reshape(-1) if nv else self._dummy, position_kin['jacobian'].reshape(-1), self._dims, velocity.reshape(-1), threads=(b,), group_size=(1,))
        elif nv:
            velocity.copy_((position_kin['jacobian'] * qvel[:, None, :]).sum(-1))
        else:
            velocity.zero_()
        return {'length': position_kin['length'], 'jacobian': position_kin['jacobian'], 'velocity': velocity}

    def run_forces(self, kin, *, include_armature=None, world_mask=None):
        """Passive spring/damper forces + damping/armature matrices (torch ops)."""
        torch = self._torch
        meta = self._meta
        b, nv, nt = (self.batch_size, meta.nv, meta.ntendon)
        w = self._ws
        dev = self._device
        if include_armature is None:
            include_armature = self.armature_storage == 'dense'
        if include_armature and self.armature_storage != 'dense':
            raise ValueError('dense armature output was not allocated')
        L = kin['length'].reshape(b, max(nt, 1))
        V = kin['velocity'].reshape(b, max(nt, 1))
        J = kin['jacobian'].reshape(b, max(nt, 1), max(nv, 1))
        if world_mask is not None:
            if not isinstance(world_mask, torch.Tensor) or world_mask.dtype != torch.int32 or tuple(world_mask.shape) != (b,) or (world_mask.device.type != 'mps') or (not world_mask.is_contiguous()):
                raise ValueError('world_mask must be contiguous int32 MPS [batch_size]')
            self._dims[8:8 + b].copy_(world_mask)
            self._dims[8 + b] = int(bool(include_armature))
            self._dims[9 + b] = int(self._spring_off)
            self._dims[10 + b] = int(self._damper_off)
            self._force_kernel(L.reshape(-1), V.reshape(-1), J.reshape(-1), self._stiffness.reshape(-1), self._stiffnesspoly.reshape(-1), self._damping.reshape(-1), self._dampingpoly.reshape(-1), self._spring_range.reshape(-1), self._armature.reshape(-1), self._ancestor.reshape(-1), self._dims, w['qfrc'].reshape(-1), w['damping'].reshape(-1), w['armature'].reshape(-1) if include_armature else self._dummy, threads=(b,), group_size=(1,))
            return (w['qfrc'].reshape(b, max(nv, 1)), w['damping'].reshape(b, max(nv, 1), max(nv, 1)), w['armature'].reshape(b, max(nv, 1), max(nv, 1)) if include_armature else None)
        if nt == 0 or nv == 0:
            w['qfrc'].zero_()
            w['damping'].zero_()
            if include_armature:
                w['armature'].zero_()
            return (w['qfrc'].reshape(b, max(nv, 1)), None, None)
        lo = self._spring_range.reshape(max(nt, 1), 2)[:, 0]
        hi = self._spring_range.reshape(max(nt, 1), 2)[:, 1]
        disp = torch.where(L > hi, L - hi, torch.where(L < lo, L - lo, torch.zeros_like(L)))
        if self._spring_off:
            spring_f = torch.zeros_like(L)
        else:
            k = self._stiffness.reshape(1, max(nt, 1)) + self._stiffnesspoly.reshape(max(nt, 1), 2)[:, 0] * disp + self._stiffnesspoly.reshape(max(nt, 1), 2)[:, 1] * disp * disp
            spring_f = -disp * k
        if self._damper_off:
            damper_f = torch.zeros_like(V)
            tangent = torch.zeros_like(V)
        else:
            speed = V.abs()
            c = self._damping.reshape(1, max(nt, 1)) + self._dampingpoly.reshape(max(nt, 1), 2)[:, 0] * speed + self._dampingpoly.reshape(max(nt, 1), 2)[:, 1] * V * V
            damper_f = -V * c
            tangent = self._damping.reshape(1, max(nt, 1)) + 2 * self._dampingpoly.reshape(max(nt, 1), 2)[:, 0] * speed + 3 * self._dampingpoly.reshape(max(nt, 1), 2)[:, 1] * V * V
        f = (spring_f + damper_f).unsqueeze(-1)
        qfrc = (f * J).sum(dim=1)
        w['qfrc'].copy_(qfrc.reshape(-1))
        damp_mat = (tangent.unsqueeze(-1) * J).transpose(1, 2) @ J
        w['damping'].copy_(damp_mat.reshape(-1))
        if include_armature:
            arm_mat = (self._armature.reshape(1, max(nt, 1), 1) * J).transpose(1, 2) @ J * self._ancestor.reshape(1, max(nv, 1), max(nv, 1))
            w['armature'].copy_(arm_mat.reshape(-1))
            armature = w['armature'].reshape(b, nv, nv)
        else:
            armature = None
        return (w['qfrc'].reshape(b, nv), w['damping'].reshape(b, nv, nv), armature)

    def run_damping_derivative_coo_device(self, kin, edge_writer):
        """Add spatial-tendon damping's signed qDeriv directly into compiled COO.

    ``edge_writer`` owns the sorted compiled-D row/column maps and the shared
    `[B,max(E,1)]` accumulation target. This method does not allocate a dense
    derivative matrix or duplicate the COO values backing.
    """
        if self._velocity_derivative_layout is None:
            raise ValueError('compiled velocity derivative layout is required for COO spatial tendons')
        meta = self._meta
        layout = self._velocity_derivative_layout
        if getattr(edge_writer, 'nv', None) != meta.nv or getattr(edge_writer, 'edge_count', None) != int(layout.edge_count) or tuple(edge_writer.values.shape) != (self.batch_size, max(int(layout.edge_count), 1)):
            raise ValueError('edge_writer does not match spatial-tendon compiled COO layout')
        if not isinstance(kin, dict):
            raise ValueError('kin must be a spatial tendon kinematics mapping')
        self._check(kin.get('velocity'), 'kin.velocity', (self.batch_size, max(meta.ntendon, 1)))
        self._check(kin.get('jacobian'), 'kin.jacobian', (self.batch_size, max(meta.ntendon, 1), max(meta.nv, 1)))
        edge_count = int(layout.edge_count)
        if edge_count and meta.nv and meta.ntendon:
            self._coo_damping_kernel(kin['jacobian'].reshape(-1), kin['velocity'].reshape(-1), self._damping, self._dampingpoly, self._count, edge_writer._edge_rows, edge_writer._edge_cols, self._coo_damping_dims, edge_writer.values.reshape(-1), threads=(self.batch_size * edge_count,), group_size=(1,))
        return edge_writer.values

    def run_armature_bias(self, kin, qvel, poses, cvel, root_com, cdof=None, cdof_dot=None, *, world_mask=None):
        """Armature bias force for site-only spatial paths (F1/G1).

    Computes per-tendon dots = Jdot(qvel) (pinned mj_tendonDot) on device,
    returns ``(bias_qfrc [B, nv], dots [B, nt])`` with
    bias = J'·armature·dots (pinned mj_tendonBias). The device Jdot is an
    exact port of pinned mj_jacDot (dense path) over cdof/cdof_dot, so
    serial same-body joints and ball/free quaternion joints match by
    construction. Wrapped paths carry no armature (rejected at admission);
    their dots stay zero. When no tendon has armature, returns zeros
    without launching work.

    NOTE: the returned bias accumulates into qfrc_bias (pinned convention),
    so callers subtract it from the rhs vector.
    """
        torch = self._torch
        meta = self._meta
        b, nv, nt = (self.batch_size, meta.nv, meta.ntendon)
        w = self._ws
        J = kin['jacobian'].reshape(b, max(nt, 1), max(nv, 1))
        if nt == 0 or nv == 0 or cvel is None or (root_com is None) or (cdof is None) or (cdof_dot is None) or (not bool((np.asarray(meta.armature) > 0).any())):
            return (torch.zeros((b, max(nv, 1)), dtype=torch.float32, device=self._device), torch.zeros((b, max(nt, 1)), dtype=torch.float32, device=self._device))
        if world_mask is not None:
            if not isinstance(world_mask, torch.Tensor) or world_mask.dtype != torch.int32 or tuple(world_mask.shape) != (b,) or (world_mask.device.type != 'mps') or (not world_mask.is_contiguous()):
                raise ValueError('world_mask must be contiguous int32 MPS [batch_size]')
            self._dims[8:8 + b].copy_(world_mask)
        site_pos = poses['site_pos'].reshape(-1) if meta.nsite else self._dummy
        self._dots_kernel(qvel.reshape(-1), site_pos, cvel.reshape(-1), cdof.reshape(-1), cdof_dot.reshape(-1), root_com.reshape(-1), self._types.reshape(-1), self._objids.reshape(-1), self._prms.reshape(-1), self._offset, self._count, self._site_bodyid, self._body_rootid, self._body_weldid, self._body_dofadr, self._body_dofnum, self._dof_parentid, self._dof_bodyid, self._dof_is_quat, self._armature.reshape(-1), self._dims, w['dots'], threads=(b,), group_size=(1,))
        dots = w['dots'].reshape(b, max(nt, 1))
        if world_mask is not None:
            self._bias_kernel(J.reshape(-1), dots.reshape(-1), self._armature.reshape(-1), self._dims, w['qfrc'].reshape(-1), threads=(b,), group_size=(1,))
            return (w['qfrc'].reshape(b, max(nv, 1)), dots)
        coef = self._armature.reshape(1, max(nt, 1)) * dots
        bias = (coef.unsqueeze(-1) * J).sum(dim=1)
        return (bias.reshape(b, nv), dots)

def ngeom0(model):
    return int(model.ngeom)
