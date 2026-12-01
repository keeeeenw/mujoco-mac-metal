"""MuJoCo 3.10 eligible free-body midpoint correction for implicitfast."""
from dataclasses import dataclass
from pathlib import Path
import mujoco
import numpy as np
_SHADER = Path(__file__).parent / 'shaders' / 'implicit_midpoint.metal'
_MAX_NEWTON = 100
_MAX_LINESEARCH = 20
_NONCONVERGENCE = 20
_NONFINITE = 21

def _frozen(value, dtype):
    array = np.asarray(value, dtype=dtype, order='C')
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)

@dataclass(frozen=True)
class FreeBodyMidpointDescriptor:
    """Eligible standalone free bodies from MuJoCo's implicitfast source guards."""
    nq: int
    nv: int
    nbody: int
    nfree: int
    timestep: float
    gravity: np.ndarray
    gravity_enabled: bool
    dofadr: np.ndarray
    bodyid: np.ndarray
    mass: np.ndarray
    inertia: np.ndarray
    ipos: np.ndarray
    iquat: np.ndarray
    aligned: np.ndarray

def midpoint_eligibility(descriptor, batch_size, *, torch, device, constraint_jacobian=None, tree_awake=None, dof_treeid=None, dof_island=None, midpoint_blocked_body=None, midpoint_blocked_tree=None, islands_disabled=False):
    """Compute pinned free-body eligibility from the current solver assembly.

  With islands enabled, MuJoCo tests whether the free DOF belongs to an active
  constraint island. With islands disabled, it uses structural contact and
  connect/weld body endpoints plus the first two tendon trees; generic nonzero
  Jacobian columns are not a substitute for those pinned shortcuts. The
  Jacobian fallback remains for callers that do not yet have island outputs.
  No per-world mask is read back to the host.
  """
    eligible = torch.ones((batch_size, descriptor.nfree), dtype=torch.bool, device=device)
    requested_device = torch.device(device)
    if islands_disabled and (midpoint_blocked_body is not None or midpoint_blocked_tree is not None):
        if midpoint_blocked_body is not None:
            if tuple(midpoint_blocked_body.shape) != (batch_size, descriptor.nbody) or midpoint_blocked_body.dtype != torch.int32 or midpoint_blocked_body.device.type != requested_device.type or (requested_device.index is not None and midpoint_blocked_body.device.index != requested_device.index):
                raise ValueError('midpoint blocked-body mask must have shape [batch,nbody]')
            for slot, body in enumerate(descriptor.bodyid):
                eligible[:, slot] &= midpoint_blocked_body[:, int(body)] == 0
        if midpoint_blocked_tree is not None:
            if dof_treeid is None:
                raise ValueError('tendon midpoint eligibility requires compiled dof_treeid')
            if midpoint_blocked_tree.ndim != 2 or midpoint_blocked_tree.shape[0] != batch_size or midpoint_blocked_tree.dtype != torch.int32 or (midpoint_blocked_tree.device.type != requested_device.type) or (requested_device.index is not None and midpoint_blocked_tree.device.index != requested_device.index):
                raise ValueError('midpoint blocked-tree mask must have shape [batch,ntree]')
            for slot, dof in enumerate(descriptor.dofadr):
                tree = int(dof_treeid[int(dof)])
                if tree >= 0:
                    eligible[:, slot] &= midpoint_blocked_tree[:, tree] == 0
    elif dof_island is not None:
        if tuple(dof_island.shape) != (batch_size, descriptor.nv) or dof_island.dtype != torch.int32 or dof_island.device.type != requested_device.type or (requested_device.index is not None and dof_island.device.index != requested_device.index):
            raise ValueError('dof island labels must have shape [batch,nv]')
        for slot, dof in enumerate(descriptor.dofadr):
            eligible[:, slot] &= dof_island[:, int(dof)] < 0
    elif constraint_jacobian is not None:
        if constraint_jacobian.ndim != 3 or constraint_jacobian.shape[0] != batch_size or constraint_jacobian.shape[2] != descriptor.nv:
            raise ValueError('constraint Jacobian must have shape [batch,rows,nv]')
        for slot, dof in enumerate(descriptor.dofadr):
            involved = (constraint_jacobian[:, :, int(dof):int(dof) + 6] != 0).any(dim=2).any(dim=1)
            eligible[:, slot] &= ~involved
    if tree_awake is not None:
        if dof_treeid is None:
            raise ValueError('awake tree eligibility requires compiled dof_treeid')
        for slot, dof in enumerate(descriptor.dofadr):
            eligible[:, slot] &= tree_awake[:, int(dof_treeid[int(dof)])] != 0
    return eligible.contiguous()

def lower_free_body_midpoints(model):
    """Lower only joints satisfying MuJoCo 3.10 midpoint_eligible guards.

  Eligible means: implicitfast; inverse-discrete dynamics disabled; zero
  density/viscosity; free joint; exactly six DOFs in its tree;
  and exact equality between that body's subtree mass and its own body mass.
  Awake state and constraint involvement are checked from the current native
  assembly at runtime. Sleeping eligible bodies remain in the descriptor but
  are not dispatched. Other free joints use ordinary implicitfast integration.
  """
    if not isinstance(model, mujoco.MjModel):
        raise TypeError('midpoint lowering requires a MuJoCo MjModel')
    if mujoco.__version__ != '3.10.0':
        raise RuntimeError('midpoint lowering requires MuJoCo 3.10.0')
    if int(model.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
        raise ValueError("midpoint stage requires MuJoCo's implicitfast integrator")
    if not np.isfinite(model.opt.timestep) or model.opt.timestep <= 0:
        raise ValueError('midpoint timestep must be finite and positive')
    eligible = []
    inverse_discrete = bool(int(model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_INVDISCRETE))
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    for jid in range(model.njnt):
        if int(model.jnt_type[jid]) != free or inverse_discrete or model.opt.density != 0 or (model.opt.viscosity != 0):
            continue
        body = int(model.jnt_bodyid[jid])
        dof = int(model.jnt_dofadr[jid])
        tree = int(model.dof_treeid[dof])
        if int(model.tree_dofnum[tree]) != 6:
            continue
        if float(model.body_subtreemass[body]) != float(model.body_mass[body]):
            continue
        eligible.append((jid, body, dof))
    bodies = [body for _, body, _ in eligible]
    gravity_disabled = bool(int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY))
    return FreeBodyMidpointDescriptor(nq=int(model.nq), nv=int(model.nv), nbody=int(model.nbody), nfree=len(eligible), timestep=float(model.opt.timestep), gravity=_frozen(model.opt.gravity, np.float32), gravity_enabled=not gravity_disabled, dofadr=_frozen([dof for _, _, dof in eligible], np.int32), bodyid=_frozen(bodies, np.int32), mass=_frozen(model.body_mass[bodies], np.float32), inertia=_frozen(model.body_inertia[bodies], np.float32).reshape(len(bodies), 3), ipos=_frozen(model.body_ipos[bodies], np.float32).reshape(len(bodies), 3), iquat=_frozen(model.body_iquat[bodies], np.float32).reshape(len(bodies), 4), aligned=_frozen(np.all(np.asarray(model.body_ipos)[bodies] == 0, axis=1), np.uint8))

def midpoint_workspace_sizes(descriptor, batch_size):
    """Four-byte admission words for constants, outputs and eligibility scratch.

  The byte-sized aligned flags are conservatively charged as four-byte words.
  Eligibility reserve also covers the transient boolean selection operations.
  """
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError('batch_size must be a positive integer')
    batch, count = (int(batch_size), max(int(descriptor.nfree), 1))
    return dict(dofadr=count, bodyid=count, mass=count, inertia=3 * count, ipos=3 * count, iquat=4 * count, aligned=count, gravity=3, dims=5, timestep=1, empty=1, qvel_next=batch * descriptor.nv, position_velocity=batch * descriptor.nv, qacc=batch * descriptor.nv, status=batch, eligibility=batch * count, eligibility_temporaries=4 * batch * count)

def _rotate(q, v):
    u = q[1:]
    return v + 2 * np.cross(u, np.cross(u, v) + q[0] * v)

def _quat_mul(a, b):
    return np.r_[a[0] * b[0] - np.dot(a[1:], b[1:]), a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]

def _residual(inertia, wmid, w, tau, i2h):
    return i2h * inertia * (wmid - w) + np.cross(wmid, inertia * wmid) - tau

def _midpoint_newton(inertia, w, tau, h, *, max_iterations=_MAX_NEWTON):
    """Double-precision transcription of engine_forward.c midpointNewton."""
    i2h = 2.0 / h
    dI = np.array([inertia[2] - inertia[1], inertia[0] - inertia[2], inertia[1] - inertia[0]])
    wmid = w.copy()
    for iteration in range(max_iterations):
        Iw = inertia * wmid
        f = _residual(inertia, wmid, w, tau, i2h)
        fnorm = float(np.linalg.norm(f))
        if fnorm < 1e-13 * (1 + i2h * float(np.linalg.norm(Iw))):
            return (wmid, iteration, True)
        jac = np.array([[i2h * inertia[0], wmid[2] * dI[0], wmid[1] * dI[0]], [wmid[2] * dI[1], i2h * inertia[1], wmid[0] * dI[1]], [wmid[1] * dI[2], wmid[0] * dI[2], i2h * inertia[2]]])
        try:
            delta = np.linalg.solve(jac, -f)
        except np.linalg.LinAlgError:
            return (wmid, iteration, False)
        step = 1.0
        for _ in range(_MAX_LINESEARCH):
            candidate = wmid + step * delta
            if np.linalg.norm(_residual(inertia, candidate, w, tau, i2h)) < fnorm:
                wmid = candidate
                break
            step *= 0.5
    return (wmid, max_iterations, False)

def _one_free_midpoint(d, old, qforce, bodyquat, slot, max_iterations=_MAX_NEWTON):
    h = d.timestep
    dof = int(d.dofadr[slot])
    mass, inertia = (float(d.mass[slot]), d.inertia[slot].astype(np.float64))
    ipos, iquat = (d.ipos[slot].astype(np.float64), d.iquat[slot].astype(np.float64))
    bodyquat = np.asarray(bodyquat, dtype=np.float64)
    iquat_neg = iquat.copy()
    iquat_neg[1:] *= -1
    w = _rotate(iquat_neg, old[dof + 3:dof + 6])
    tau = _rotate(iquat_neg, qforce[dof + 3:dof + 6])
    aligned = bool(d.aligned[slot])
    if aligned:
        tau_com = tau
        rot_x2i = force = r_com = None
    else:
        xquat_neg = bodyquat.copy()
        xquat_neg[1:] *= -1
        rot_x2i = _quat_mul(iquat_neg, xquat_neg)
        force = _rotate(rot_x2i, qforce[dof:dof + 3])
        r_com = _rotate(iquat_neg, ipos)
        tau_com = tau - np.cross(r_com, force)
    wmid, iterations, converged = _midpoint_newton(inertia, w, tau_com, h, max_iterations=max_iterations)
    if not converged:
        return (None, iterations, False)
    wnew = 2 * wmid - w
    wnew_body, wmid_body = (_rotate(iquat, wnew), _rotate(iquat, wmid))
    new, mid = (old[dof:dof + 6].copy(), old[dof:dof + 6].copy())
    new[3:] = wnew_body
    mid[3:] = 0.5 * (old[dof + 3:dof + 6] + wnew_body)
    if not aligned:
        v = _rotate(rot_x2i, old[dof:dof + 3])
        vcom = v + np.cross(w, r_com)
        i2h = 2.0 / h
        b = force / mass + i2h * vcom
        if d.gravity_enabled:
            b += _rotate(rot_x2i, d.gravity.astype(np.float64))
        norm2 = float(np.dot(wmid, wmid))
        denom = i2h * i2h + norm2
        vcommid = (i2h * b + float(np.dot(wmid, b)) / i2h * wmid - np.cross(wmid, b)) / denom
        vmid = vcommid - np.cross(wmid, r_com)
        vnew = 2 * vmid - v
        wnorm = float(np.linalg.norm(wmid_body))
        axis = wmid_body / wnorm if wnorm > 0 else np.zeros(3)
        angle = h * wnorm
        qrot = np.r_[np.cos(0.5 * angle), axis * np.sin(0.5 * angle)]
        xquat_new = _quat_mul(bodyquat, qrot)
        new[:3] = _rotate(xquat_new, _rotate(iquat, vnew))
        mid[:3] = 0.5 * (old[dof:dof + 3] + new[:3])
    return ((new, mid), iterations, True)

def free_midpoint_oracle(model, qvel, effective_acceleration, physical_qacc, qfrc_total, body_quat, *, max_iterations=_MAX_NEWTON):
    """CPU reference for midpoint overrides and ordinary fallback DOFs.

  qfrc_total is current smooth generalized force with qfrc_bias added back,
  matching MuJoCo's midpoint helper input. qacc starts with physical forward
  acceleration; MuJoCo overwrites it only on eligible midpoint DOFs.
  """
    d = lower_free_body_midpoints(model)
    old = np.asarray(qvel, dtype=np.float64)
    effective = np.asarray(effective_acceleration, dtype=np.float64)
    physical = np.asarray(physical_qacc, dtype=np.float64)
    force = np.asarray(qfrc_total, dtype=np.float64)
    quat = np.asarray(body_quat, dtype=np.float64)
    if old.ndim == 1:
        old = old[None]
    if effective.ndim == 1:
        effective = effective[None]
    if physical.ndim == 1:
        physical = physical[None]
    if force.ndim == 1:
        force = force[None]
    if quat.ndim == 2:
        quat = quat[None]
    batch = old.shape[0]
    expected = ((batch, d.nv), (batch, d.nv), (batch, d.nv), (batch, d.nv), (batch, d.nbody, 4))
    if tuple((x.shape for x in (old, effective, physical, force, quat))) != expected:
        raise ValueError('free midpoint input shapes do not match the model and batch')
    if not all((np.all(np.isfinite(x)) for x in (old, effective, physical, force, quat))):
        raise ValueError('free midpoint inputs must be finite')
    next_vel = old + d.timestep * effective
    position_velocity = next_vel.copy()
    reported_qacc = physical.copy()
    status = np.zeros(batch, dtype=np.int32)
    for world in range(batch):
        for slot in range(d.nfree):
            dof = int(d.dofadr[slot])
            body = int(d.bodyid[slot])
            result, _, converged = _one_free_midpoint(d, old[world], force[world], quat[world, body], slot, max_iterations=max_iterations)
            if not converged:
                status[world] = _NONCONVERGENCE
                next_vel[world] = old[world]
                position_velocity[world] = old[world]
                reported_qacc[world] = physical[world]
                break
            new, midpoint = result
            start = 3 if d.aligned[slot] else 0
            next_vel[world, dof + start:dof + 6] = new[start:]
            position_velocity[world, dof + start:dof + 6] = midpoint[start:]
            reported_qacc[world, dof + start:dof + 6] = (new[start:] - old[world, dof + start:dof + 6]) / d.timestep
    return {'qvel_next': next_vel, 'position_velocity': position_velocity, 'qacc': reported_qacc, 'status': status}

class FreeBodyMidpointProgram:
    """Batched MPS correction for MuJoCo-eligible implicitfast free bodies.

  Returned buffers are borrowed. qvel_next is the true post-step velocity;
  position_velocity is the midpoint vector for MuJoCo pose integration;
  qacc follows MuJoCo's convention for the final MjData qacc.
  """

    def __init__(self, model, batch_size=1, *, _original013_created=None):

        def _original013_create(field, tensor):
            if _original013_created is not None and tensor is not None:
                _original013_created('constructor.secondary.' + '_midpoint' + '.' + field, tensor)
            return tensor
        self.descriptor = lower_free_body_midpoints(model)
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        self.batch_size = int(batch_size)
        if self.batch_size > 2 ** 31 - 1 or self.batch_size * max(self.descriptor.nv, self.descriptor.nbody * 4, 1) > 2 ** 31 - 1:
            raise ValueError('batch dimensions exceed shader indexing capacity')
        import torch
        if not torch.backends.mps.is_available() or not hasattr(torch.mps, 'compile_shader'):
            raise RuntimeError('free-body midpoint stage requires PyTorch MPS compile_shader')
        self._torch, self._device = (torch, torch.device('mps'))
        from mujoco_metal.source_identity import compile_metal_shader
        self._library = compile_metal_shader(_SHADER.read_text(), torch)
        self._kernel = self._library.free_body_midpoint
        d = self.descriptor
        self._arrays = {}
        for name, dtype in (('dofadr', np.int32), ('bodyid', np.int32), ('mass', np.float32), ('inertia', np.float32), ('ipos', np.float32), ('iquat', np.float32), ('aligned', np.uint8)):
            array = np.array(getattr(d, name), dtype=dtype, copy=True)
            if array.size == 0:
                array = np.zeros(1, dtype=dtype)
            self._arrays[name] = _original013_create('_arrays.' + name, torch.as_tensor(array, device=self._device))
        self._gravity = _original013_create('_gravity', torch.as_tensor(np.array(d.gravity, copy=True), dtype=torch.float32, device=self._device))
        self._dims = _original013_create('_dims', torch.tensor([d.nv, d.nbody, d.nfree, self.batch_size, int(d.gravity_enabled)], dtype=torch.int32, device=self._device))
        self._timestep = _original013_create('_timestep', torch.tensor([d.timestep], dtype=torch.float32, device=self._device))
        self._outputs = {'qvel_next': _original013_create('_outputs.qvel_next', torch.empty((self.batch_size, d.nv), dtype=torch.float32, device=self._device)), 'position_velocity': _original013_create('_outputs.position_velocity', torch.empty((self.batch_size, d.nv), dtype=torch.float32, device=self._device)), 'qacc': _original013_create('_outputs.qacc', torch.empty((self.batch_size, d.nv), dtype=torch.float32, device=self._device)), 'status': _original013_create('_outputs.status', torch.empty((self.batch_size,), dtype=torch.int32, device=self._device))}
        self._empty = _original013_create('_empty', torch.zeros(1, dtype=torch.float32, device=self._device))
        self._eligibility = _original013_create('_eligibility', torch.empty((self.batch_size, max(d.nfree, 1)), dtype=torch.int32, device=self._device))

    def run_device(self, qvel, effective_acceleration, physical_qacc, qfrc_total, body_quat, *, eligible_mask=None):
        """Return qvel_next, midpoint position_velocity, reported qacc, and status."""
        torch, d, b = (self._torch, self.descriptor, self.batch_size)
        if not np.isfinite(d.timestep) or d.timestep <= 0:
            raise ValueError('free midpoint timestep must be finite and positive')
        inputs = (('qvel', qvel, (b, d.nv)), ('effective_acceleration', effective_acceleration, (b, d.nv)), ('physical_qacc', physical_qacc, (b, d.nv)), ('qfrc_total', qfrc_total, (b, d.nv)), ('body_quat', body_quat, (b, d.nbody, 4)))
        for name, tensor, shape in inputs:
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != 'mps' or tensor.dtype != torch.float32 or (tuple(tensor.shape) != shape) or (not tensor.is_contiguous()):
                raise ValueError(f'{name} must be contiguous float32 MPS with shape {shape}')
        nv = d.nv
        if eligible_mask is None:
            if not getattr(self, '_elig_all_ones', False):
                self._eligibility.fill_(1)
                self._elig_all_ones = True
        elif not isinstance(eligible_mask, torch.Tensor) or eligible_mask.device.type != 'mps' or eligible_mask.dtype != torch.bool or (tuple(eligible_mask.shape) != (b, d.nfree)):
            raise ValueError('eligible_mask must be bool MPS[batch,nfree]')
        elif d.nfree:
            self._eligibility.copy_(eligible_mask)
            self._elig_all_ones = False
        else:
            if not getattr(self, '_elig_all_ones', False):
                self._eligibility.fill_(1)
                self._elig_all_ones = True
        eligibility = self._eligibility.reshape(-1)
        state_buffers = [x.reshape(-1) if x.numel() else self._empty for x in (qvel, effective_acceleration, physical_qacc, qfrc_total, body_quat)]
        outputs = [self._outputs[n].reshape(-1) if nv else self._empty for n in ('qvel_next', 'position_velocity', 'qacc')]
        self._kernel(*state_buffers, self._arrays['dofadr'], self._arrays['bodyid'], self._arrays['mass'], self._arrays['inertia'], self._arrays['ipos'], self._arrays['iquat'], self._arrays['aligned'], self._gravity, *outputs, self._outputs['status'], self._dims, self._timestep, eligibility, threads=(b,), group_size=(min(64, max(b, 1)),))
        return self._outputs
