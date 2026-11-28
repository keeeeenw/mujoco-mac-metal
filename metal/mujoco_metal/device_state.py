"""Owned batched device state and host checkpoint/reset boundaries."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import mujoco
import numpy as np
from mujoco_metal.retained_state import RetainedState, pack_residuals, validate_residuals
from mujoco_metal.lifecycle import _fingerprint

def _device_matches(actual, expected):
    """Compare canonical devices while honoring explicit device indices.

  Runtime tensor validators compare against the actual owned tensor device.
  This helper remains for metadata-only validation and rejects conflicting
  explicit indices while allowing an unindexed backend alias.
  """
    actual_type = getattr(actual, 'type', None)
    expected_type = getattr(expected, 'type', None)
    if actual_type is None or expected_type is None or actual_type != expected_type:
        return False
    expected_index = getattr(expected, 'index', None)
    return expected_index is None or getattr(actual, 'index', None) == expected_index
from mujoco_metal.model import ModelDescriptor
from mujoco_metal.model import load_model
from mujoco_metal.model import snapshot_descriptor
from mujoco_metal.stepping import SteppingProfile
from mujoco_metal.stepping import TARGET_MUJOCO_VERSION
from mujoco_metal.stepping import validate_stepping_profile

def _freeze_float32(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must be numeric with shape {shape}')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        array = np.asarray(array, dtype=np.float32, order='C')
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must be finite and representable as float32')
    return np.frombuffer(array.tobytes(), dtype=np.float32).reshape(shape)

def _state_fingerprint(profile):
    digest = hashlib.sha256(b'mujoco-metal-device-state-v1\x00')
    for value in (TARGET_MUJOCO_VERSION, profile.name, profile.model_fingerprint, profile.descriptor_fingerprint, repr(float(profile.timestep)), repr(profile.nq), repr(profile.nv), repr(profile.joint_types), repr(profile.supported), repr(profile.irrelevant), repr(profile.rejected), repr(profile.passive_damping_enabled), repr(profile.implicit_euler_damping)):
        digest.update(value.encode('utf-8'))
        digest.update(b'\x00')
    return digest.hexdigest()

@dataclass(frozen=True)
class StateSnapshot:
    """Detached checkpoint with float32 projections and schema7 residual words."""
    model_fingerprint: str
    profile_fingerprint: str
    timestep: float
    nq: int
    nv: int
    batch_size: int
    qpos: np.ndarray
    qvel: np.ndarray
    qacc: np.ndarray
    time: np.ndarray
    status: np.ndarray
    schema_version: int = 1
    neq: int = 0
    eq_active: np.ndarray | None = None
    nmocap: int = 0
    mpos: np.ndarray | None = None
    mquat: np.ndarray | None = None
    nact: int = 0
    act: np.ndarray | None = None
    warmstart_multiplier: np.ndarray | None = None
    warning_number: np.ndarray | None = None
    warning_lastinfo: np.ndarray | None = None
    row_reset_epoch: np.ndarray | None = None
    precision_words: np.ndarray | None = None

    def __post_init__(self):
        if self.schema_version not in (1, 2, 3, 4, 5, 6, 7):
            raise ValueError('unsupported state snapshot schema')
        if self.batch_size <= 0 or self.nq < 0 or self.nv < 0 or (self.neq < 0):
            raise ValueError('invalid state snapshot dimensions')
        if not math.isfinite(float(self.timestep)) or self.timestep <= 0:
            raise ValueError('snapshot timestep must be finite and positive')
        batch = self.batch_size
        object.__setattr__(self, 'qpos', _freeze_float32(self.qpos, (batch, self.nq), 'qpos'))
        object.__setattr__(self, 'qvel', _freeze_float32(self.qvel, (batch, self.nv), 'qvel'))
        object.__setattr__(self, 'qacc', _freeze_float32(self.qacc, (batch, self.nv), 'qacc'))
        object.__setattr__(self, 'time', _freeze_float32(self.time, (batch,), 'time'))
        raw_status = np.asarray(self.status)
        if raw_status.shape != (batch,) or raw_status.dtype.kind not in 'iu':
            raise ValueError('status must be an integer vector matching batch size')
        if np.any(raw_status < np.iinfo(np.int32).min) or np.any(raw_status > np.iinfo(np.int32).max):
            raise ValueError('status values must fit in int32')
        status = np.asarray(raw_status, dtype=np.int32, order='C')
        frozen = np.frombuffer(status.tobytes(), dtype=np.int32).reshape((batch,))
        object.__setattr__(self, 'status', frozen)
        if self.schema_version == 1:
            if self.neq != 0 or self.eq_active is not None:
                raise ValueError('schema 1 snapshots must not carry equality activity')
            if self.nmocap != 0 or self.mpos is not None or self.mquat is not None:
                raise ValueError('schema 1 snapshots must not carry mocap poses')
            if self.nact != 0 or self.act is not None:
                raise ValueError('schema 1 snapshots must not carry activation state')
            object.__setattr__(self, 'neq', 0)
            object.__setattr__(self, 'eq_active', None)
            object.__setattr__(self, 'nmocap', 0)
            object.__setattr__(self, 'mpos', None)
            object.__setattr__(self, 'mquat', None)
            object.__setattr__(self, 'nact', 0)
            object.__setattr__(self, 'act', None)
        else:
            if self.neq < 0:
                raise ValueError('invalid equality dimensions')
            if self.neq == 0:
                if self.eq_active is not None:
                    raise ValueError('snapshots without equalities must not carry activity')
                object.__setattr__(self, 'eq_active', None)
            else:
                raw_eq = np.asarray(self.eq_active) if self.eq_active is not None else None
                if raw_eq is None or raw_eq.shape != (batch, self.neq) or raw_eq.dtype.kind not in 'iub':
                    raise ValueError(f'eq_active must be boolean/integer with shape ({batch}, {self.neq})')
                eq = np.asarray(raw_eq, dtype=np.int32, order='C')
                if np.any((eq != 0) & (eq != 1)):
                    raise ValueError('eq_active values must be 0 or 1')
                frozen_eq = np.frombuffer(eq.tobytes(), dtype=np.int32).reshape((batch, self.neq))
                object.__setattr__(self, 'eq_active', frozen_eq)
            if self.schema_version == 2:
                if self.nmocap != 0 or self.mpos is not None or self.mquat is not None:
                    raise ValueError('schema 2 snapshots must not carry mocap poses')
                object.__setattr__(self, 'nmocap', 0)
                object.__setattr__(self, 'mpos', None)
                object.__setattr__(self, 'mquat', None)
                if self.nact != 0 or self.act is not None:
                    raise ValueError('schema 2 snapshots must not carry activation state')
                object.__setattr__(self, 'nact', 0)
                object.__setattr__(self, 'act', None)
            else:
                if self.nmocap < 0:
                    raise ValueError('invalid mocap dimensions')
                if self.nmocap == 0:
                    if self.mpos is not None or self.mquat is not None:
                        raise ValueError('snapshots without mocap bodies must not carry mocap poses')
                    object.__setattr__(self, 'mpos', None)
                    object.__setattr__(self, 'mquat', None)
                else:
                    object.__setattr__(self, 'mpos', _freeze_float32(self.mpos, (batch, self.nmocap, 3), 'mpos'))
                    raw_quat = np.asarray(self.mquat)
                    if raw_quat.shape != (batch, self.nmocap, 4) or raw_quat.dtype.kind not in 'fiu':
                        raise ValueError(f'mquat must be numeric with shape ({batch}, {self.nmocap}, 4)')
                    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                        quat = np.asarray(raw_quat, dtype=np.float32, order='C')
                    if not np.all(np.isfinite(quat)):
                        raise ValueError('mquat must be finite and representable as float32')
                    norms = np.linalg.norm(quat.astype(np.float64).reshape(-1, 4), axis=1)
                    if np.any(~np.isfinite(norms)) or np.any(np.abs(norms - 1) > 1e-05):
                        raise ValueError('mquat must hold unit quaternions')
                    object.__setattr__(self, 'mquat', np.frombuffer(quat.tobytes(), dtype=np.float32).reshape((batch, self.nmocap, 4)))
            if self.schema_version < 4:
                if self.nact != 0 or self.act is not None:
                    raise ValueError(f'schema {self.schema_version} snapshots must not carry activation state')
                object.__setattr__(self, 'nact', 0)
                object.__setattr__(self, 'act', None)
            else:
                if self.nact < 0:
                    raise ValueError('invalid activation dimensions')
                if self.nact == 0:
                    if self.act is not None:
                        raise ValueError('snapshots without activation state must not carry act')
                    object.__setattr__(self, 'act', None)
                else:
                    object.__setattr__(self, 'act', _freeze_float32(self.act, (batch, self.nact), 'act'))
        if self.warmstart_multiplier is None:
            object.__setattr__(self, 'warmstart_multiplier', None)
        else:
            raw_warm = np.asarray(self.warmstart_multiplier)
            if raw_warm.ndim != 2 or raw_warm.shape[0] != batch or raw_warm.dtype.kind not in 'fiu':
                raise ValueError('warmstart_multiplier must be numeric 2D with batch rows')
            object.__setattr__(self, 'warmstart_multiplier', _freeze_float32(raw_warm, raw_warm.shape, 'warmstart_multiplier'))
        if self.schema_version < 5:
            object.__setattr__(self, 'warning_number', None)
            object.__setattr__(self, 'warning_lastinfo', None)
        else:
            nwarn = int(mujoco.mjtWarning.mjNWARNING)
            for name in ('warning_number', 'warning_lastinfo'):
                raw = getattr(self, name)
                if raw is None:
                    raise ValueError(f'schema 5+ snapshots must carry {name}')
                value = np.asarray(raw)
                if value.shape != (batch, nwarn) or value.dtype.kind not in 'iu':
                    raise ValueError(f'{name} must be int32-compatible with shape ({batch}, {nwarn})')
                if np.any(value < np.iinfo(np.int32).min) or np.any(value > np.iinfo(np.int32).max):
                    raise ValueError(f'{name} values must fit in int32')
                frozen_value = np.asarray(value, dtype=np.int32, order='C')
                object.__setattr__(self, name, np.frombuffer(frozen_value.tobytes(), dtype=np.int32).reshape((batch, nwarn)))
        if self.schema_version < 6:
            object.__setattr__(self, 'row_reset_epoch', None)
        else:
            raw_epoch = np.asarray(self.row_reset_epoch)
            if raw_epoch.shape != (batch,) or raw_epoch.dtype.kind not in 'iu' or np.any(raw_epoch < 0) or np.any(raw_epoch > np.iinfo(np.int32).max):
                raise ValueError('row_reset_epoch must be nonnegative int32 [batch]')
            object.__setattr__(self, 'row_reset_epoch', np.frombuffer(np.asarray(raw_epoch, dtype=np.int32, order='C').tobytes(), dtype=np.int32).reshape((batch,)))
        if self.schema_version < 7:
            object.__setattr__(self, 'precision_words', None)
        else:
            words, _, _ = validate_residuals(self.qpos, self.qvel, self.precision_words)
            object.__setattr__(self, 'precision_words', np.frombuffer(words.tobytes(), dtype=np.float32).reshape(words.shape))

class DeviceState:
    """Own persistent batched state tensors for one validated stepping profile.

  The default device is MPS. ``device='cpu'`` is provided for host-only state
  lifecycle verification; it does not enable CPU physics stepping. Device time
  uses float32, so its resolution decreases as elapsed time grows. Seeded
  randomization may be prepared as host arrays and passed to ``reset`` outside
  the step loop.
  """

    def __init__(self, model, profile: SteppingProfile, batch_size: int, qpos=None, qvel=None, device='mps', limits=None, *, _original013_before_device=None):
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        if not isinstance(profile, SteppingProfile):
            raise TypeError('profile must be a validated SteppingProfile')
        if mujoco.__version__ != TARGET_MUJOCO_VERSION:
            raise RuntimeError(f'requires MuJoCo {TARGET_MUJOCO_VERSION}; found {mujoco.__version__}')
        if isinstance(model, mujoco.MjModel):
            if limits is None and profile.name == 'integrated_scalable_v1':
                from mujoco_metal.capacity import CapacityLimits
                limits = CapacityLimits(max_nv=max(int(model.nv), 1), max_pairs=64, max_slots=64, max_rows=256)
            validated = validate_stepping_profile(model, profile.timestep, profile=profile.name, limits=limits)
            descriptor = load_model(model)
            if validated != profile:
                raise ValueError('profile does not match the compiled model')
            model_fingerprint = validated.model_fingerprint
        elif isinstance(model, ModelDescriptor):
            descriptor = model
            model_fingerprint = profile.model_fingerprint
            if _fingerprint(descriptor) != profile.descriptor_fingerprint:
                raise ValueError('profile does not match the immutable model descriptor')
            if (descriptor.nq, descriptor.nv) != (profile.nq, profile.nv):
                raise ValueError('profile dimensions do not match model descriptor')
            if tuple((int(x) for x in descriptor.jnt_type)) != profile.joint_types:
                raise ValueError('profile joint types do not match model descriptor')
            descriptor = snapshot_descriptor(descriptor)
        else:
            raise TypeError('model must be an MjModel or immutable ModelDescriptor')
        self._model = descriptor
        self.profile = profile
        self.batch_size = int(batch_size)
        self._model_fingerprint = model_fingerprint
        self._profile_fingerprint = _state_fingerprint(profile)
        if isinstance(model, mujoco.MjModel):
            self._neq = int(model.neq)
            if self._neq > 0:
                eq0 = np.asarray(model.eq_active0).astype(np.int32, copy=True).reshape((self._neq,))
                if eq0.shape != (self._neq,) or np.any((eq0 != 0) & (eq0 != 1)):
                    raise ValueError('compiled eq_active0 must be 0/1')
            else:
                eq0 = np.zeros(0, dtype=np.int32)
        else:
            self._neq = 0
            eq0 = np.zeros(0, dtype=np.int32)
        self._eq_active0 = np.frombuffer(eq0.tobytes(), dtype=np.int32).reshape(eq0.shape)
        if isinstance(model, mujoco.MjModel):
            self._nmocap = int(model.nmocap)
            mocapid = np.asarray(model.body_mocapid)
            ref_pos = np.asarray(model.body_pos)
            ref_quat = np.asarray(model.body_quat)
        else:
            self._nmocap = int(descriptor.nmocap)
            mocapid = np.asarray(descriptor.body_mocapid)
            ref_pos = np.asarray(descriptor.body_pos)
            ref_quat = np.asarray(descriptor.body_quat)
        mpos0 = np.zeros((self._nmocap, 3), dtype=np.float32)
        mquat0 = np.zeros((self._nmocap, 4), dtype=np.float32)
        mquat0[:, 0] = 1.0
        for bid in range(int(descriptor.nbody)):
            mid = int(mocapid[bid]) if bid < len(mocapid) else -1
            if 0 <= mid < self._nmocap:
                mpos0[mid] = ref_pos[bid]
                mquat0[mid] = ref_quat[bid]
        if self._nmocap and (not np.all(np.isfinite(mpos0)) or not np.all(np.isfinite(mquat0)) or np.any(np.abs(np.linalg.norm(mquat0, axis=1) - 1.0) > 1e-06)):
            raise ValueError('compiled mocap reference frames must be finite with unit quaternions')
        self._mpos0 = np.frombuffer(mpos0.tobytes(), dtype=np.float32).reshape(mpos0.shape)
        self._mquat0 = np.frombuffer(mquat0.tobytes(), dtype=np.float32).reshape(mquat0.shape)
        initial_qpos = np.broadcast_to(descriptor.qpos0, (self.batch_size, descriptor.nq)).copy()
        initial_qvel = np.zeros((self.batch_size, descriptor.nv), dtype=np.float64)
        if qpos is not None:
            initial_qpos = self._host_values(qpos, initial_qpos.shape, 'qpos', retain=True)
        if qvel is not None:
            initial_qvel = self._host_values(qvel, initial_qvel.shape, 'qvel', retain=True)
        initial_qpos = self._validate_qpos(self._host_values(initial_qpos, initial_qpos.shape, 'qpos', retain=True))
        initial_qvel = self._host_values(initial_qvel, initial_qvel.shape, 'qvel', retain=True)
        import torch
        self._torch = torch
        try:
            self._device = torch.device(device)
        except (TypeError, RuntimeError) as error:
            raise ValueError(f'invalid state device: {device!r}') from error
        if self._device.type == 'mps' and (not torch.backends.mps.is_available()):
            raise RuntimeError("MPS is unavailable; pass device='cpu' only for state testing")
        if self._device.type not in ('mps', 'cpu'):
            raise ValueError('device state supports only MPS or explicit CPU state tests')
        _original013_created = None
        if _original013_before_device is not None:
            _original013_created = _original013_before_device(self, staging={'qpos': (tuple(initial_qpos.shape), str(initial_qpos.dtype), int(initial_qpos.nbytes)), 'qvel': (tuple(initial_qvel.shape), str(initial_qvel.dtype), int(initial_qvel.nbytes))})

        def _original013_create(role, tensor):
            if _original013_created is not None:
                _original013_created(role, tensor)
            return tensor
        self._qpos = _original013_create('constructor.state._qpos', _original013_create('constructor.state.upload._qpos', torch.as_tensor(initial_qpos, dtype=torch.float32, device=self._device)).clone())
        self._qvel = _original013_create('constructor.state._qvel', _original013_create('constructor.state.upload._qvel', torch.as_tensor(initial_qvel, dtype=torch.float32, device=self._device)).clone())
        self._precision = RetainedState(self._qpos, self._qvel, initial_qpos, initial_qvel, _original013_created=_original013_created)
        self._precision_default = _original013_create('constructor.state._precision_default', torch.as_tensor(pack_residuals(np.asarray(descriptor.qpos0, dtype=np.float64).reshape(1, -1), np.zeros((1, descriptor.nv))), dtype=torch.float32, device=self._device))
        self._qacc = _original013_create('constructor.state._qacc', torch.zeros((self.batch_size, descriptor.nv), dtype=torch.float32, device=self._device))
        self._time = _original013_create('constructor.state._time', torch.zeros((self.batch_size,), dtype=torch.float32, device=self._device))
        self._status = _original013_create('constructor.state._status', torch.zeros((self.batch_size,), dtype=torch.int32, device=self._device))
        nwarn = int(mujoco.mjtWarning.mjNWARNING)
        self._warning_number = _original013_create('constructor.state._warning_number', torch.zeros((self.batch_size, nwarn), dtype=torch.int32, device=self._device))
        self._warning_lastinfo = _original013_create('constructor.state._warning_lastinfo', torch.zeros_like(self._warning_number))
        if self._neq > 0:
            init_eq = np.broadcast_to(self._eq_active0, (self.batch_size, self._neq)).copy()
            self._eq_active = _original013_create('constructor.state._eq_active', _original013_create('constructor.state.upload._eq_active', torch.as_tensor(init_eq, dtype=torch.int32, device=self._device)).clone())
        else:
            self._eq_active = None
        if self._nmocap > 0:
            init_pos = np.broadcast_to(self._mpos0, (self.batch_size, self._nmocap, 3)).copy()
            init_quat = np.broadcast_to(self._mquat0, (self.batch_size, self._nmocap, 4)).copy()
            self._mpos = _original013_create('constructor.state._mpos', _original013_create('constructor.state.upload._mpos', torch.as_tensor(init_pos, dtype=torch.float32, device=self._device)).clone())
            self._mquat = _original013_create('constructor.state._mquat', _original013_create('constructor.state.upload._mquat', torch.as_tensor(init_quat, dtype=torch.float32, device=self._device)).clone())
        else:
            self._mpos = None
            self._mquat = None
        if isinstance(model, mujoco.MjModel):
            self._na = int(model.na)
        else:
            self._na = 0
        if self._na > 0:
            init_act = np.zeros((self.batch_size, self._na), dtype=np.float32)
            self._act = _original013_create('constructor.state._act', _original013_create('constructor.state.upload._act', torch.as_tensor(init_act, dtype=torch.float32, device=self._device)).clone())
        else:
            self._act = None
        self._nhistory = int(getattr(model, 'nhistory', 0)) if isinstance(model, mujoco.MjModel) else 0
        self._nuserdata = int(getattr(model, 'nuserdata', 0)) if isinstance(model, mujoco.MjModel) else 0
        self._npluginstate = int(getattr(model, 'npluginstate', 0)) if isinstance(model, mujoco.MjModel) else 0
        if isinstance(model, mujoco.MjModel):
            reset_data = mujoco.MjData(model)
            mujoco.mj_resetData(model, reset_data)
            history0 = np.asarray(reset_data.history, dtype=np.float32).copy()
            userdata0 = np.asarray(reset_data.userdata, dtype=np.float32).copy()
            plugin0 = np.asarray(reset_data.plugin_state, dtype=np.float32).copy()
        else:
            history0 = np.zeros(self._nhistory, dtype=np.float32)
            userdata0 = np.zeros(self._nuserdata, dtype=np.float32)
            plugin0 = np.zeros(self._npluginstate, dtype=np.float32)
        self._history0 = np.frombuffer(history0.tobytes(), dtype=np.float32).reshape(history0.shape)
        self._userdata0 = np.frombuffer(userdata0.tobytes(), dtype=np.float32).reshape(userdata0.shape)
        self._plugin_state0 = np.frombuffer(plugin0.tobytes(), dtype=np.float32).reshape(plugin0.shape)
        self._history = _original013_create('constructor.state._history', torch.as_tensor(np.broadcast_to(self._history0, (self.batch_size, self._nhistory)).copy(), dtype=torch.float32, device=self._device))
        self._qacc_warmstart = _original013_create('constructor.state._qacc_warmstart', torch.zeros((self.batch_size, descriptor.nv), dtype=torch.float32, device=self._device))
        self._userdata = _original013_create('constructor.state._userdata', torch.as_tensor(np.broadcast_to(self._userdata0, (self.batch_size, self._nuserdata)).copy(), dtype=torch.float32, device=self._device))
        self._plugin_state = _original013_create('constructor.state._plugin_state', torch.as_tensor(np.broadcast_to(self._plugin_state0, (self.batch_size, self._npluginstate)).copy(), dtype=torch.float32, device=self._device))
        self._generation = 0
        self._row_reset_epoch = _original013_create('constructor.state._row_reset_epoch', torch.zeros((self.batch_size,), dtype=torch.int32, device=self._device))
        self._reset_shader = None
        self._clear_rows_shader = None
        self._clear_int_rows_shader = None
        self._update_float_rows_shader = None
        self._copy_int_rows_shader = None
        self._warning_rows_shader = None
        self._invalidate_bool_rows_shader = None
        self._copy_strided_float_rows_shader = None
        self._add_scaled_float_rows_shader = None
        self._copy_masked_packed_rows_shader = None
        self._update_rows_dims = None
        self._clear_rows_dims = None
        self._warning_rows_dims = None
        if self._device.type == 'mps':
            from mujoco_metal.source_identity import compile_metal_shader
            source = Path(__file__).with_name('shaders').joinpath('state_reset.metal').read_text()
            library = compile_metal_shader(source, torch)
            self._reset_shader = library.reset_state_rows
            self._clear_rows_shader = library.clear_float_rows
            self._clear_int_rows_shader = library.clear_int_rows
            self._update_float_rows_shader = library.update_float_rows
            self._copy_int_rows_shader = library.copy_int_rows
            self._warning_rows_shader = library.record_warning_rows
            self._invalidate_bool_rows_shader = library.invalidate_bool_rows
            self._copy_strided_float_rows_shader = library.copy_strided_float_rows
            self._add_scaled_float_rows_shader = library.add_scaled_float_rows
            self._copy_masked_packed_rows_shader = library.copy_masked_packed_rows
            self._clear_rows_dims = _original013_create('constructor.state._clear_rows_dims', torch.zeros((3,), dtype=torch.int32, device=self._device))
            self._strided_copy_dims = _original013_create('constructor.state._strided_copy_dims', torch.zeros((4,), dtype=torch.int32, device=self._device))
            self._copy_packed_dims = _original013_create('constructor.state._copy_packed_dims', torch.zeros((6,), dtype=torch.int32, device=self._device))
            self._update_rows_dims = _original013_create('constructor.state._update_rows_dims', torch.zeros((4,), dtype=torch.int32, device=self._device))
            self._reset_dims = _original013_create('constructor.state._reset_dims', torch.tensor([self.batch_size, descriptor.nq, descriptor.nv, self._neq, self._nmocap, self._na, self._nhistory, self._nuserdata, self._npluginstate, nwarn], dtype=torch.int32, device=self._device))
            self._warning_rows_dims = _original013_create('constructor.state._warning_rows_dims', torch.zeros((4,), dtype=torch.int32, device=self._device))
            self._reset_mask_i32 = _original013_create('constructor.state._reset_mask_i32', torch.zeros((self.batch_size,), dtype=torch.int32, device=self._device))
            self._row_operation_mask_i32 = _original013_create('constructor.state._row_operation_mask_i32', torch.zeros((self.batch_size,), dtype=torch.int32, device=self._device))
            self._reset_dummy_float = _original013_create('constructor.state._reset_dummy_float', torch.zeros((1,), dtype=torch.float32, device=self._device))
            self._reset_dummy_int = _original013_create('constructor.state._reset_dummy_int', torch.zeros((1,), dtype=torch.int32, device=self._device))
            self._reset_defaults = {'qpos0': _original013_create('constructor.state._reset_defaults.qpos0', torch.as_tensor(np.asarray(descriptor.qpos0).copy(), dtype=torch.float32, device=self._device)), 'eq0': _original013_create('constructor.state._reset_defaults.eq0', torch.as_tensor(self._eq_active0.copy(), dtype=torch.int32, device=self._device)), 'mpos0': _original013_create('constructor.state._reset_defaults.mpos0', torch.as_tensor(self._mpos0.copy(), dtype=torch.float32, device=self._device)), 'mquat0': _original013_create('constructor.state._reset_defaults.mquat0', torch.as_tensor(self._mquat0.copy(), dtype=torch.float32, device=self._device)), 'history0': _original013_create('constructor.state._reset_defaults.history0', torch.as_tensor(self._history0.copy(), dtype=torch.float32, device=self._device)), 'userdata0': _original013_create('constructor.state._reset_defaults.userdata0', torch.as_tensor(self._userdata0.copy(), dtype=torch.float32, device=self._device)), 'plugin0': _original013_create('constructor.state._reset_defaults.plugin0', torch.as_tensor(self._plugin_state0.copy(), dtype=torch.float32, device=self._device))}

    @property
    def na(self):
        return self._na

    @property
    def act(self):
        if self._act is None:
            return None
        return self._act.detach().clone()

    @property
    def nmocap(self):
        return self._nmocap

    @property
    def mocap_pos(self):
        if self._mpos is None:
            return None
        return self._mpos.detach().clone()

    @property
    def mocap_quat(self):
        if self._mquat is None:
            return None
        return self._mquat.detach().clone()

    @property
    def neq(self):
        return self._neq

    @property
    def eq_active(self):
        if self._eq_active is None:
            return None
        return self._eq_active.detach().clone()

    @staticmethod
    def _host_values(value, shape, name, *, retain=False):
        array = np.asarray(value)
        if array.shape != shape or array.dtype.kind not in 'fiu':
            raise ValueError(f'{name} must be numeric with shape {shape}')
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            array = np.asarray(array, dtype=np.float32, order='C')
        if not np.all(np.isfinite(array)):
            raise ValueError(f'{name} must be finite and representable as float32')
        if retain:
            from mujoco_metal.model import require_triple_word_domain
            raw = np.asarray(value, dtype=np.float64)
            return require_triple_word_domain(raw, what=name).reshape(shape).copy()
        return array.copy()

    def _validate_qpos(self, qpos):
        for joint, kind in enumerate(self._model.jnt_type):
            start = int(self._model.jnt_qposadr[joint])
            if int(kind) == int(mujoco.mjtJoint.mjJNT_FREE):
                quat_slice = slice(start + 3, start + 7)
            elif int(kind) == int(mujoco.mjtJoint.mjJNT_BALL):
                quat_slice = slice(start, start + 4)
            else:
                continue
            norms = np.linalg.norm(qpos[:, quat_slice], axis=1)
            if np.any(~np.isfinite(norms)) or np.any(np.abs(norms - 1) > 1e-05):
                raise ValueError('qpos free/ball quaternions must be unit length')
        return qpos

    @property
    def device(self):
        return str(self._device)

    @property
    def generation(self):
        return self._generation

    def adopt_descriptor(self, other, *, _r013=None):
        """Adopt model-derived defaults from a compatible state (R7 live update).

    Copies descriptor, fingerprints, profile and compiled defaults
    (equality/mocap/activation shapes must match); live tensors
    (qpos/qvel/qacc/time/status/activity/poses/act) are preserved untouched.
    Raises before mutating on any shape mismatch.
    """
        if (self._neq, self._nmocap, self._na, self._nhistory, self._nuserdata, self._npluginstate) != (other._neq, other._nmocap, other._na, other._nhistory, other._nuserdata, other._npluginstate):
            raise ValueError('descriptor state shapes (neq/nmocap/na/nhistory/nuserdata/npluginstate) do not match')
        if (self._model.nq, self._model.nv) != (other._model.nq, other._model.nv):
            raise ValueError('descriptor dimensions (nq/nv) do not match')
        if self.batch_size != other.batch_size:
            raise ValueError('batch sizes do not match')
        self._precision_default.copy_(other._precision_default)
        self._model = other._model
        self.profile = other.profile
        self._history0 = other._history0.copy()
        self._userdata0 = other._userdata0.copy()
        self._plugin_state0 = other._plugin_state0.copy()
        self._model_fingerprint = other._model_fingerprint
        self._profile_fingerprint = other._profile_fingerprint
        self._eq_active0 = other._eq_active0
        self._mpos0 = other._mpos0
        self._mquat0 = other._mquat0
        if self._reset_shader is not None:
            for name, host in (('qpos0', other._model.qpos0), ('eq0', other._eq_active0), ('mpos0', other._mpos0), ('mquat0', other._mquat0), ('history0', other._history0), ('userdata0', other._userdata0), ('plugin0', other._plugin_state0)):
                value = self._reset_defaults[name]
                if value.numel():
                    value.copy_(self._torch.as_tensor(np.asarray(host).copy(), dtype=value.dtype, device=self._device) if _r013 is None else _r013.created('replacement.default_upload.' + name, self._torch.as_tensor(np.asarray(host).copy(), dtype=value.dtype, device=self._device)))
        self._generation += 1
        return self._generation

    def reset_model_history(self, fresh_state):
        """Reset only compiled history storage from a newly built model state.

    Sensor/actuator delay buffers encode model-specific addresses and timing.
    A lifecycle model replacement starts these rings at the new model's exact
    MuJoCo ``MjData.history`` template while preserving qpos, qvel and user
    state. Both states must have already passed descriptor compatibility.
    """
        if self._nhistory != fresh_state._nhistory or tuple(self._history.shape) != tuple(fresh_state._history.shape) or self._history.dtype != fresh_state._history.dtype or (self._history.device != fresh_state._history.device):
            raise ValueError('compiled history state shapes or devices do not match')
        defaults = getattr(self, '_reset_defaults', {})
        fresh_defaults = getattr(fresh_state, '_reset_defaults', {})
        target = defaults.get('history0')
        fresh_default = fresh_defaults.get('history0')
        if target is not None and fresh_default is not None and (target.shape != fresh_default.shape):
            raise ValueError('compiled history reset templates do not match')
        self._history.copy_(fresh_state._history)
        self._history0 = fresh_state._history0.copy()
        if target is not None and fresh_default is not None:
            target.copy_(fresh_default)

    @property
    def qpos(self):
        return self._qpos.detach().clone()

    @property
    def qvel(self):
        return self._qvel.detach().clone()

    @property
    def qacc(self):
        return self._qacc.detach().clone()

    @property
    def time(self):
        return self._time.detach().clone()

    @property
    def status(self):
        return self._status.detach().clone()

    def _env_ids(self, env_ids):
        if env_ids is None:
            return np.arange(self.batch_size, dtype=np.int64)
        raw = np.asarray(env_ids)
        if raw.size == 0 and raw.ndim == 1:
            return np.empty((0,), dtype=np.int64)
        if raw.dtype.kind not in 'iu':
            raise ValueError('env_ids must contain integers')
        ids = raw.astype(np.int64, copy=False)
        if ids.ndim != 1 or np.unique(ids).size != ids.size:
            raise ValueError('env_ids must be a vector of unique environment indices')
        if np.any(ids < 0) or np.any(ids >= self.batch_size):
            raise ValueError('env_ids are out of range')
        return ids

    def _validate_eq_active(self, value, shape, name='eq_active'):
        arr = np.asarray(value)
        if arr.dtype.kind == 'f':
            raise ValueError(f'{name} must be boolean or integer 0/1, not float')
        if arr.shape != shape or arr.dtype.kind not in 'bi u':
            raise ValueError(f'{name} must be boolean/integer with shape {shape}')
        try:
            as_int = np.asarray(arr, dtype=np.int32)
        except Exception as exc:
            raise ValueError(f'{name} must be representable as int32') from exc
        if np.any((as_int != 0) & (as_int != 1)):
            raise ValueError(f'{name} values must be 0 or 1')
        return np.ascontiguousarray(as_int, dtype=np.int32).copy()

    def set_equality_active(self, values, env_ids=None):
        """Update persistent equality activity for selected environments.

    `values` accepts host boolean/integer arrays with shape `(neq,)` (broadcast
    to all selected worlds) or `(len(env_ids), neq)` (per-world), or contiguous
    int32/bool MPS/CPU tensors with the same shapes (device tensors are copied,
    never borrowed or modified). `env_ids=None` selects all worlds. Validation
    is atomic: bad input leaves all worlds unchanged. Changes take effect on
    the next step/assembly and do not clear sticky failure status.
    """
        if self._neq == 0:
            raise ValueError('model has no equalities')
        ids = self._env_ids(env_ids)
        if not ids.size:
            return self._generation
        count = ids.size
        torch = self._torch
        if isinstance(values, torch.Tensor):
            if values.dtype not in (torch.int32, torch.bool):
                raise ValueError('eq_active tensor must have dtype torch.int32 or torch.bool')
            if not values.is_contiguous():
                raise ValueError('eq_active tensor must be contiguous')
            if tuple(values.shape) == (self._neq,):
                want = (count, self._neq)
                host = values.detach().to('cpu').numpy()
                checked = self._validate_eq_active(host, (self._neq,), 'eq_active')
                checked = np.broadcast_to(checked, want).copy()
            elif tuple(values.shape) == (count, self._neq):
                host = values.detach().to('cpu').numpy()
                checked = self._validate_eq_active(host, (count, self._neq), 'eq_active')
            elif env_ids is None and tuple(values.shape) == (self.batch_size, self._neq):
                host = values.detach().to('cpu').numpy()
                checked = self._validate_eq_active(host, (self.batch_size, self._neq), 'eq_active')
                ids = np.arange(self.batch_size, dtype=np.int64)
                count = self.batch_size
            else:
                raise ValueError(f'eq_active tensor must have shape ({self._neq},) or ({count}, {self._neq})')
        else:
            arr = np.asarray(values)
            if arr.shape == (self._neq,):
                checked = self._validate_eq_active(arr, (self._neq,), 'eq_active')
                checked = np.broadcast_to(checked, (count, self._neq)).copy()
            elif arr.shape == (count, self._neq):
                checked = self._validate_eq_active(arr, (count, self._neq), 'eq_active')
            else:
                raise ValueError(f'eq_active must have shape ({self._neq},) or ({count}, {self._neq}), got {arr.shape}')
        index = torch.as_tensor(ids, dtype=torch.int64, device=self._device)
        value_tensor = torch.as_tensor(checked, dtype=torch.int32, device=self._device)
        next_eq = self._eq_active.clone()
        next_eq.index_copy_(0, index, value_tensor)
        self._eq_active = next_eq
        self._generation += 1
        if hasattr(self, '_on_eq_active_change') and callable(self._on_eq_active_change):
            self._on_eq_active_change(env_ids=ids)
        return self._generation

    def _checked_mocap_pair(self, pos, quat, count):
        """Validate one mocap pose batch; returns float32 copies or raises."""
        pos_arr = np.asarray(pos, dtype=np.float64)
        quat_arr = np.asarray(quat, dtype=np.float64)
        if pos_arr.shape != (count, self._nmocap, 3) or not np.all(np.isfinite(pos_arr)):
            raise ValueError(f'mocap_pos must be finite with shape ({count}, {self._nmocap}, 3)')
        if quat_arr.shape != (count, self._nmocap, 4):
            raise ValueError(f'mocap_quat must have shape ({count}, {self._nmocap}, 4)')
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            pos32 = np.asarray(pos_arr, dtype=np.float32, order='C')
            quat32 = np.asarray(quat_arr, dtype=np.float32, order='C')
        if not np.all(np.isfinite(pos32)) or not np.all(np.isfinite(quat32)):
            raise ValueError('mocap poses must be representable as finite float32')
        norms = np.linalg.norm(quat32.astype(np.float64).reshape(-1, 4), axis=1)
        if np.any(~np.isfinite(norms)) or np.any(np.abs(norms - 1) > 1e-05):
            raise ValueError('mocap_quat must hold unit quaternions')
        return (pos32.copy(), quat32.copy())

    def set_mocap(self, pos, quat=None, env_ids=None):
        """Update prescribed mocap poses for selected environments.

    Accepts host arrays or contiguous float32 MPS/CPU tensors. Shapes follow
    the equality-activity convention: ``(nmocap, 3)``/``(nmocap, 4)`` broadcast
    to all selected worlds, or ``(len(env_ids), nmocap, 3/4)`` per world.
    Alternatively pass a single ``(len(env_ids), nmocap, 7)`` posquat array as
    ``pos`` with ``quat=None``. Inputs are copied, never borrowed or modified;
    validation is atomic and sticky failure status is preserved. Changes take
    effect on the next step/assembly.
    """
        if self._nmocap == 0:
            raise ValueError('model has no mocap bodies')
        ids = self._env_ids(env_ids)
        if not ids.size:
            return self._generation
        count = ids.size
        torch = self._torch
        if quat is None and isinstance(pos, torch.Tensor):
            if pos.dtype != torch.float32 or not pos.is_contiguous():
                raise ValueError('mocap posquat tensor must be contiguous float32')
            if tuple(pos.shape) == (count, self._nmocap, 7):
                host = pos.detach().to('cpu').numpy()
                pos_h, quat_h = (host[..., :3], host[..., 3:])
            elif tuple(pos.shape) == (self._nmocap, 7):
                host = pos.detach().to('cpu').numpy()
                pos_h = np.broadcast_to(host[..., :3], (count, self._nmocap, 3)).copy()
                quat_h = np.broadcast_to(host[..., 3:], (count, self._nmocap, 4)).copy()
            else:
                raise ValueError(f'mocap posquat tensor must have shape ({count}, {self._nmocap}, 7) or ({self._nmocap}, 7)')
            checked_pos, checked_quat = self._checked_mocap_pair(pos_h, quat_h, count)
        elif quat is None:
            arr = np.asarray(pos)
            if arr.shape == (self._nmocap, 7):
                pos_h = np.broadcast_to(arr[..., :3], (count, self._nmocap, 3)).copy()
                quat_h = np.broadcast_to(arr[..., 3:], (count, self._nmocap, 4)).copy()
            elif arr.shape == (count, self._nmocap, 7):
                pos_h, quat_h = (arr[..., :3].copy(), arr[..., 3:].copy())
            else:
                raise ValueError(f'mocap posquat must have shape ({self._nmocap}, 7) or ({count}, {self._nmocap}, 7), got {arr.shape}')
            checked_pos, checked_quat = self._checked_mocap_pair(pos_h, quat_h, count)
        elif isinstance(pos, torch.Tensor) or isinstance(quat, torch.Tensor):
            if not isinstance(pos, torch.Tensor) or not isinstance(quat, torch.Tensor):
                raise ValueError('mocap pos and quat must both be tensors or both arrays')
            for tensor, want, name in ((pos, (count, self._nmocap, 3), 'mocap_pos'), (quat, (count, self._nmocap, 4), 'mocap_quat')):
                if tensor.dtype != torch.float32 or not tensor.is_contiguous():
                    raise ValueError(f'{name} tensor must be contiguous float32')
            pos_shapes = [tuple(pos.shape)]
            quat_shapes = [tuple(quat.shape)]
            if pos_shapes[0] == (self._nmocap, 3) and quat_shapes[0] == (self._nmocap, 4):
                pos_h = pos.detach().to('cpu').numpy()
                quat_h = quat.detach().to('cpu').numpy()
                pos_h = np.broadcast_to(pos_h, (count, self._nmocap, 3)).copy()
                quat_h = np.broadcast_to(quat_h, (count, self._nmocap, 4)).copy()
            elif pos_shapes[0] == (count, self._nmocap, 3) and quat_shapes[0] == (count, self._nmocap, 4):
                pos_h = pos.detach().to('cpu').numpy()
                quat_h = quat.detach().to('cpu').numpy()
            else:
                raise ValueError(f'mocap pos/quat tensors must have shapes ({count}, {self._nmocap}, 3/4) or ({self._nmocap}, 3/4)')
            checked_pos, checked_quat = self._checked_mocap_pair(pos_h, quat_h, count)
        else:
            pos_h = np.asarray(pos)
            quat_h = np.asarray(quat)
            if pos_h.shape == (self._nmocap, 3) and quat_h.shape == (self._nmocap, 4):
                pos_h = np.broadcast_to(pos_h, (count, self._nmocap, 3)).copy()
                quat_h = np.broadcast_to(quat_h, (count, self._nmocap, 4)).copy()
            checked_pos, checked_quat = self._checked_mocap_pair(pos_h, quat_h, count)
        index = torch.as_tensor(ids, dtype=torch.int64, device=self._device)
        pos_tensor = torch.as_tensor(checked_pos, dtype=torch.float32, device=self._device)
        quat_tensor = torch.as_tensor(checked_quat, dtype=torch.float32, device=self._device)
        next_pos = self._mpos.clone()
        next_quat = self._mquat.clone()
        next_pos.index_copy_(0, index, pos_tensor)
        next_quat.index_copy_(0, index, quat_tensor)
        self._mpos, self._mquat = (next_pos, next_quat)
        self._generation += 1
        if hasattr(self, '_on_mocap_change') and callable(self._on_mocap_change):
            self._on_mocap_change(env_ids=ids)
        return self._generation

    def copy_environment(self, src, dst):
        """Copy every state row (qpos/qvel/qacc/time/status/eq/mocap/act) src -> dst."""
        for name, value in (('src', src), ('dst', dst)):
            raw = np.asarray(value)
            if raw.shape != () or raw.dtype.kind not in 'iu':
                raise ValueError('src/dst must be integer environment indices')
        src_i, dst_i = (int(np.asarray(src)), int(np.asarray(dst)))
        for index in (src_i, dst_i):
            if not 0 <= index < self.batch_size:
                raise ValueError('environment index out of range')
        self._precision.synchronize(self._qpos, self._qvel)
        self._precision.words[dst_i] = self._precision.words[src_i].clone()
        for tensor_name in ('_qpos', '_qvel', '_qacc', '_time', '_status', '_warning_number', '_warning_lastinfo', '_history', '_qacc_warmstart', '_userdata', '_plugin_state'):
            current = getattr(self, tensor_name)
            if current.numel() == 0:
                continue
            tensor = current.clone()
            tensor[dst_i] = current[src_i]
            setattr(self, tensor_name, tensor)
        self._precision.bind(self._qpos, self._qvel)
        self._row_reset_epoch[dst_i] = self._row_reset_epoch[src_i]
        if self._eq_active is not None:
            tensor = self._eq_active.clone()
            tensor[dst_i] = self._eq_active[src_i]
            self._eq_active = tensor
        if self._mpos is not None:
            pos = self._mpos.clone()
            quat = self._mquat.clone()
            pos[dst_i] = self._mpos[src_i]
            quat[dst_i] = self._mquat[src_i]
            self._mpos, self._mquat = (pos, quat)
        if self._act is not None:
            act_t = self._act.clone()
            act_t[dst_i] = self._act[src_i]
            self._act = act_t
        self._generation += 1
        if hasattr(self, '_on_environment_copy') and callable(self._on_environment_copy):
            self._on_environment_copy(src=src_i, dst=dst_i)
        return self._generation

    def prepare_reset(self, env_ids=None, qpos=None, qvel=None, eq_active=None, mocap_pos=None, mocap_quat=None, act=None):
        """Validate reset inputs and return normalized rows without mutation."""
        ids = self._env_ids(env_ids)
        if not ids.size:
            return (ids, None, None, None, None, None)
        count = ids.size
        pos_default = np.broadcast_to(self._model.qpos0, (count, self._model.nq)).copy()
        vel_default = np.zeros((count, self._model.nv), dtype=np.float32)
        if qpos is None:
            pos = pos_default
        else:
            arr = np.asarray(qpos)
            if arr.shape == (self._model.nq,):
                arr = np.broadcast_to(arr, (count, self._model.nq)).copy()
            pos = self._host_values(arr, pos_default.shape, 'qpos', retain=True)
        if qvel is None:
            vel = vel_default
        else:
            arr = np.asarray(qvel)
            if arr.shape == (self._model.nv,):
                arr = np.broadcast_to(arr, (count, self._model.nv)).copy()
            vel = self._host_values(arr, vel_default.shape, 'qvel', retain=True)
        pos = self._validate_qpos(pos)
        if self._nmocap == 0:
            if mocap_pos is not None or mocap_quat is not None:
                raise ValueError('model has no mocap bodies')
            mocap_checked = None
        elif mocap_pos is None and mocap_quat is None:
            mocap_checked = (np.broadcast_to(self._mpos0, (count, self._nmocap, 3)).copy(), np.broadcast_to(self._mquat0, (count, self._nmocap, 4)).copy())
        elif mocap_pos is None or mocap_quat is None:
            raise ValueError('mocap_pos and mocap_quat must be given together')
        else:
            pos_h = np.asarray(mocap_pos)
            quat_h = np.asarray(mocap_quat)
            if pos_h.shape == (self._nmocap, 3) and quat_h.shape == (self._nmocap, 4):
                pos_h = np.broadcast_to(pos_h, (count, self._nmocap, 3)).copy()
                quat_h = np.broadcast_to(quat_h, (count, self._nmocap, 4)).copy()
            mocap_checked = self._checked_mocap_pair(pos_h, quat_h, count)
        if self._neq == 0:
            if eq_active is not None:
                raise ValueError('model has no equalities')
            eq_checked = None
        elif eq_active is None:
            eq_checked = np.broadcast_to(self._eq_active0, (count, self._neq)).copy()
        else:
            arr = np.asarray(eq_active)
            if arr.shape == (self._neq,):
                eq_checked = self._validate_eq_active(arr, (self._neq,), 'eq_active')
                eq_checked = np.broadcast_to(eq_checked, (count, self._neq)).copy()
            elif arr.shape == (count, self._neq):
                eq_checked = self._validate_eq_active(arr, (count, self._neq), 'eq_active')
            else:
                raise ValueError(f'eq_active must have shape ({self._neq},) or ({count}, {self._neq}), got {arr.shape}')
        if self._na == 0:
            if act is not None:
                raise ValueError('model has no activation state')
            act_checked = None
        elif act is None:
            act_checked = np.zeros((count, self._na), dtype=np.float32)
        else:
            arr = np.asarray(act)
            if arr.shape == (self._na,):
                arr = np.broadcast_to(arr, (count, self._na)).copy()
            act_checked = self._host_values(arr, (count, self._na), 'act')
        return (ids, pos, vel, mocap_checked, eq_checked, act_checked)

    def reset(self, env_ids=None, qpos=None, qvel=None, eq_active=None, mocap_pos=None, mocap_quat=None, act=None, *, _prepared=None, _r013=None):
        """Reset selected rows atomically from checked host arrays or model defaults.
    
        `eq_active=None` restores compiled defaults for selected worlds; pass an
        explicit `(neq,)` or `(len(env_ids), neq)` boolean/integer array to override.
        `mocap_pos`/`mocap_quat=None` restore compiled reference frames; pass
        explicit `(nmocap, 3/4)` or `(len(env_ids), nmocap, 3/4)` arrays to override.
        `act=None` zeroes activation state for selected worlds; pass explicit
        `(na,)` or `(len(env_ids), na)` arrays to override.
        Unselected worlds keep their activity. Validation is atomic.
        """
    
        def _original013_reset_created(role, tensor):
            if _r013 is not None:
                _r013.created(role, tensor)
            return tensor
        if _prepared is None:
            _prepared = self.prepare_reset(env_ids, qpos, qvel, eq_active, mocap_pos, mocap_quat, act)
        ids, pos, vel, mocap_checked, eq_checked, act_checked = _prepared
        if not ids.size:
            return self._generation
        count = ids.size
        precision_host = pack_residuals(pos, vel)
        index = _original013_reset_created('reset.upload.index', self._torch.as_tensor(ids, dtype=self._torch.int64, device=self._device))
        pos_tensor = _original013_reset_created('reset.upload.qpos', self._torch.as_tensor(pos, dtype=self._torch.float32, device=self._device))
        vel_tensor = _original013_reset_created('reset.upload.qvel', self._torch.as_tensor(vel, dtype=self._torch.float32, device=self._device))
        zero_acc = _original013_reset_created('reset.zero.qacc', self._torch.zeros_like(vel_tensor))
        zero_time = _original013_reset_created('reset.zero.time', self._torch.zeros((count,), dtype=self._torch.float32, device=self._device))
        zero_status = _original013_reset_created('reset.zero.status', self._torch.zeros((count,), dtype=self._torch.int32, device=self._device))
        self._precision.synchronize(self._qpos, self._qvel)
        next_qpos = _original013_reset_created('reset.state._qpos', self._qpos.clone())
        next_qvel = _original013_reset_created('reset.state._qvel', self._qvel.clone())
        next_qacc = _original013_reset_created('reset.state._qacc', self._qacc.clone())
        next_time = _original013_reset_created('reset.state._time', self._time.clone())
        next_status = _original013_reset_created('reset.state._status', self._status.clone())
        next_qpos.index_copy_(0, index, pos_tensor)
        next_qvel.index_copy_(0, index, vel_tensor)
        next_qacc.index_copy_(0, index, zero_acc)
        next_time.index_copy_(0, index, zero_time)
        next_status.index_copy_(0, index, zero_status)
        next_warning_number = _original013_reset_created('reset.state._warning_number', self._warning_number.clone())
        next_warning_lastinfo = _original013_reset_created('reset.state._warning_lastinfo', self._warning_lastinfo.clone())
        next_warning_number.index_fill_(0, index, 0)
        next_warning_lastinfo.index_fill_(0, index, 0)
        self._qpos, self._qvel = (next_qpos, next_qvel)
        self._precision.words.index_copy_(0, index, _original013_reset_created('reset.upload.precision', self._torch.as_tensor(precision_host, dtype=self._torch.float32, device=self._device)))
        self._precision.bind(self._qpos, self._qvel)
        self._qacc, self._time, self._status = (next_qacc, next_time, next_status)
        self._warning_number = next_warning_number
        self._warning_lastinfo = next_warning_lastinfo
        if self._neq > 0:
            next_eq = _original013_reset_created('reset.optional.source_884_22', self._eq_active.clone())
            eq_tensor = _original013_reset_created('reset.optional.source_885_24', self._torch.as_tensor(eq_checked, dtype=self._torch.int32, device=self._device))
            next_eq.index_copy_(0, index, eq_tensor)
            self._eq_active = next_eq
        if self._nmocap > 0:
            next_pos = _original013_reset_created('reset.optional.source_889_23', self._mpos.clone())
            next_quat = _original013_reset_created('reset.optional.source_890_24', self._mquat.clone())
            next_pos.index_copy_(0, index, _original013_reset_created('reset.optional.source_891_43', self._torch.as_tensor(mocap_checked[0], dtype=self._torch.float32, device=self._device)))
            next_quat.index_copy_(0, index, _original013_reset_created('reset.optional.source_892_44', self._torch.as_tensor(mocap_checked[1], dtype=self._torch.float32, device=self._device)))
            self._mpos, self._mquat = (next_pos, next_quat)
        if self._na > 0:
            next_act = _original013_reset_created('reset.optional.source_895_23', self._act.clone())
            next_act.index_copy_(0, index, _original013_reset_created('reset.optional.source_896_43', self._torch.as_tensor(act_checked, dtype=self._torch.float32, device=self._device)))
            self._act = next_act
        for tensor_name, default in (('_history', self._history0), ('_qacc_warmstart', None), ('_userdata', self._userdata0), ('_plugin_state', self._plugin_state0)):
            tensor = _original013_reset_created('reset.state.' + tensor_name, getattr(self, tensor_name).clone())
            if tensor.numel():
                if default is None:
                    tensor.index_fill_(0, index, 0)
                else:
                    init = np.broadcast_to(default, (count, *default.shape)).copy()
                    tensor.index_copy_(0, index, _original013_reset_created('reset.optional.source_905_49', self._torch.as_tensor(init, dtype=self._torch.float32, device=self._device)))
            setattr(self, tensor_name, tensor)
        self._generation += 1
        self._row_reset_epoch[index] += 1
        if hasattr(self, '_on_reset') and callable(self._on_reset):
            self._on_reset(env_ids=ids)
        return self._generation

    def reset_mask(self, mask):
        """Reset rows selected by a device boolean mask without host readback.

    This is the autorecovery boundary used by native check-state operations.
    It applies the persistent ``mj_resetData`` defaults; the owning
    simulation's ``_on_masked_reset`` hook resets its device workspaces and
    stateful plugins with the same mask.
    """
        torch = self._torch
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (self.batch_size,) or (mask.device != self._qvel.device) or (not mask.is_contiguous()):
            raise ValueError('mask must be contiguous bool[batch_size] on the state device')
        self._precision.synchronize(self._qpos, self._qvel)
        self._precision.words.copy_(torch.where(mask[:, None], self._precision_default, self._precision.words))
        if self._reset_shader is not None:
            self._reset_mask_i32.copy_(mask)
            defaults = self._reset_defaults
            dummy_f, dummy_i = (self._reset_dummy_float, self._reset_dummy_int)

            def device_buffer(value, dummy):
                return value.reshape(-1) if value is not None and value.numel() else dummy
            self._reset_shader(self._reset_mask_i32, device_buffer(self._qpos, dummy_f), device_buffer(defaults['qpos0'], dummy_f), device_buffer(self._qvel, dummy_f), device_buffer(self._qacc, dummy_f), self._time, self._status, self._warning_number.reshape(-1), self._warning_lastinfo.reshape(-1), device_buffer(self._eq_active, dummy_i), device_buffer(defaults['eq0'], dummy_i), device_buffer(self._mpos, dummy_f), device_buffer(defaults['mpos0'], dummy_f), device_buffer(self._mquat, dummy_f), device_buffer(defaults['mquat0'], dummy_f), device_buffer(self._act, dummy_f), device_buffer(self._history, dummy_f), device_buffer(defaults['history0'], dummy_f), self._qacc_warmstart.reshape(-1), device_buffer(self._userdata, dummy_f), device_buffer(defaults['userdata0'], dummy_f), device_buffer(self._plugin_state, dummy_f), device_buffer(defaults['plugin0'], dummy_f), self._row_reset_epoch, self._reset_dims, threads=(self.batch_size,), group_size=(min(self.batch_size, 128),))
            self._precision.bind(self._qpos, self._qvel)
            if hasattr(self, '_on_masked_reset') and callable(self._on_masked_reset):
                self._on_masked_reset(mask=mask)
            return self._generation
        row = mask.reshape(self.batch_size, 1)

        def select(current, default):
            if current is None:
                return None
            if current.ndim == 1:
                shaped = mask
            else:
                shaped = row.reshape(self.batch_size, *[1] * (current.ndim - 1))
            current.copy_(torch.where(shaped, default, current))
            return current
        pos0 = torch.as_tensor(np.asarray(self._model.qpos0).copy(), dtype=torch.float32, device=self._device).expand_as(self._qpos)
        self._qpos = select(self._qpos, pos0)
        self._qvel = select(self._qvel, torch.zeros_like(self._qvel))
        self._qacc = select(self._qacc, torch.zeros_like(self._qacc))
        self._time = select(self._time, torch.zeros_like(self._time))
        self._status = select(self._status, torch.zeros_like(self._status))
        self._warning_number = select(self._warning_number, torch.zeros_like(self._warning_number))
        self._warning_lastinfo = select(self._warning_lastinfo, torch.zeros_like(self._warning_lastinfo))
        for name, default in (('_eq_active', self._eq_active0), ('_mpos', self._mpos0), ('_mquat', self._mquat0), ('_act', np.zeros(self._na, dtype=np.float32)), ('_history', self._history0), ('_qacc_warmstart', None), ('_userdata', self._userdata0), ('_plugin_state', self._plugin_state0)):
            current = getattr(self, name)
            if current is None:
                continue
            if default is None:
                default_tensor = torch.zeros_like(current)
            else:
                default_np = np.asarray(default)
                default_tensor = torch.as_tensor(np.broadcast_to(default_np, tuple(current.shape)).copy(), dtype=current.dtype, device=self._device)
            setattr(self, name, select(current, default_tensor))
        self._precision.bind(self._qpos, self._qvel)
        self._row_reset_epoch.copy_(self._row_reset_epoch + mask.to(torch.int32))
        if hasattr(self, '_on_masked_reset') and callable(self._on_masked_reset):
            self._on_masked_reset(mask=mask)
        return self._generation

    def clear_masked_rows(self, value, mask, *, invert=False):
        """Zero selected leading-batch rows without touching healthy rows.

    Native MPS uses predicated MSL writes so healthy storage and mutation
    counters remain unchanged. CPU state is only a test adapter.
    """
        torch = self._torch
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (self.batch_size,) or (mask.device != self._qvel.device) or (not mask.is_contiguous()):
            raise ValueError('mask must be contiguous bool[batch_size] on the state device')
        if not isinstance(value, torch.Tensor) or value.device != self._qvel.device or value.dtype not in (torch.float32, torch.int32) or (value.ndim < 1) or (value.shape[0] != self.batch_size) or (not value.is_contiguous()):
            raise ValueError('value must be contiguous float32 with leading batch dimension')
        width = value.numel() // self.batch_size
        if width == 0:
            return
        if self._clear_rows_shader is not None:
            if self.batch_size * width > (1 << 31) - 1:
                raise ValueError('masked clear exceeds signed int32 kernel indexing')
            self._row_operation_mask_i32.copy_(mask)
            self._clear_rows_dims[0] = self.batch_size
            self._clear_rows_dims[1] = width
            self._clear_rows_dims[2] = int(bool(invert))
            count = self.batch_size * width
            kernel = self._clear_rows_shader if value.dtype == torch.float32 else self._clear_int_rows_shader
            kernel(self._row_operation_mask_i32, value.reshape(-1), self._clear_rows_dims, threads=(count,), group_size=(min(count, 256),))
            return
        selected = ~mask if invert else mask
        expanded = selected.reshape(self.batch_size, *[1] * (value.ndim - 1))
        value.copy_(torch.where(expanded, torch.zeros_like(value), value))

    def update_masked_rows(self, target, source, mask, *, add=True, sign=1):
        """Selected-row float32 add/assignment with no healthy-row writes."""
        torch = self._torch
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (self.batch_size,) or (mask.device != self._qvel.device) or (not mask.is_contiguous()):
            raise ValueError('mask must be contiguous bool[batch_size] on the state device')
        for name, value in (('target', target), ('source', source)):
            if not isinstance(value, torch.Tensor) or value.device != self._qvel.device or value.dtype != torch.float32 or (value.ndim < 1) or (value.shape[0] != self.batch_size) or (not value.is_contiguous()):
                raise ValueError(f'{name} must be contiguous float32 with leading batch dimension')
        if target.shape != source.shape:
            raise ValueError('target and source must have matching shapes')
        width = target.numel() // self.batch_size
        if width == 0:
            return
        if isinstance(sign, bool) or sign not in (-1, 1):
            raise ValueError('sign must be -1 or 1')
        if self._update_float_rows_shader is not None:
            count = self.batch_size * width
            if count > (1 << 31) - 1:
                raise ValueError('masked update exceeds signed int32 kernel indexing')
            self._row_operation_mask_i32.copy_(mask)
            self._update_rows_dims[0] = self.batch_size
            self._update_rows_dims[1] = width
            self._update_rows_dims[2] = 0 if add else 1
            self._update_rows_dims[3] = sign
            self._update_float_rows_shader(self._row_operation_mask_i32, target.reshape(-1), source.reshape(-1), self._update_rows_dims, threads=(count,), group_size=(min(count, 256),))
            return
        expanded = mask.reshape(self.batch_size, *[1] * (target.ndim - 1))
        selected = target + sign * source if add else sign * source
        target.copy_(torch.where(expanded, selected, target))

    def add_masked_scaled_rows(self, target, source, scale, mask, *, sign=-1):
        """Add selected rows of ``source * scale[dof]`` without touching others."""
        torch = self._torch
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (self.batch_size,) or (mask.device != self._qvel.device) or (not mask.is_contiguous()):
            raise ValueError('mask must be contiguous bool[batch_size] on the state device')
        for name, value in (('target', target), ('source', source)):
            if not isinstance(value, torch.Tensor) or value.device != self._qvel.device or value.dtype != torch.float32 or (value.ndim < 1) or (value.shape[0] != self.batch_size) or (not value.is_contiguous()):
                raise ValueError(f'{name} must be contiguous float32 with leading batch dimension')
        width = target.numel() // self.batch_size
        if target.shape != source.shape:
            raise ValueError('target and source must have matching shapes')
        if not isinstance(scale, torch.Tensor) or scale.device != self._qvel.device or scale.dtype != torch.float32 or (tuple(scale.shape) != (width,)) or (not scale.is_contiguous()):
            raise ValueError('scale must be contiguous float32 with one value per row element')
        if width == 0:
            return
        if sign not in (-1, 1) or isinstance(sign, bool):
            raise ValueError('sign must be -1 or 1')
        count = self.batch_size * width
        if count > (1 << 31) - 1:
            raise ValueError('masked scaled update exceeds signed int32 indexing')
        if self._add_scaled_float_rows_shader is not None:
            self._row_operation_mask_i32.copy_(mask)
            self._update_rows_dims[0] = self.batch_size
            self._update_rows_dims[1] = width
            self._update_rows_dims[2] = sign
            self._add_scaled_float_rows_shader(self._row_operation_mask_i32, target.reshape(-1), source.reshape(-1), scale.reshape(-1), self._update_rows_dims, threads=(count,), group_size=(min(count, 256),))
            return
        expanded = mask.reshape(self.batch_size, *[1] * (target.ndim - 1))
        selected = target + sign * source * scale.reshape(1, *[1] * (target.ndim - 1))
        target.copy_(torch.where(expanded, selected, target))

    def copy_masked_rows(self, target, source, mask):
        """Copy selected rows while leaving unselected storage untouched on MPS."""
        torch = self._torch
        if target.dtype == torch.float32 and source.dtype == torch.float32:
            return self.update_masked_rows(target, source, mask, add=False)
        if target.dtype != torch.int32 or source.dtype != torch.int32:
            raise ValueError('masked row copy supports float32 or int32 tensors')
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (self.batch_size,) or (mask.device != self._qvel.device) or (not mask.is_contiguous()):
            raise ValueError('mask must be contiguous bool[batch_size] on the state device')
        for name, value in (('target', target), ('source', source)):
            if not isinstance(value, torch.Tensor) or value.device != self._qvel.device or value.dtype != torch.int32 or (value.ndim < 1) or (value.shape[0] != self.batch_size) or (not value.is_contiguous()):
                raise ValueError(f'{name} must be contiguous int32 with leading batch dimension')
        if target.shape != source.shape:
            raise ValueError('target and source must have matching shapes')
        width = target.numel() // self.batch_size
        if width == 0:
            return
        if self._copy_int_rows_shader is not None:
            count = self.batch_size * width
            if count > (1 << 31) - 1:
                raise ValueError('masked copy exceeds signed int32 kernel indexing')
            self._row_operation_mask_i32.copy_(mask)
            self._update_rows_dims[0] = self.batch_size
            self._update_rows_dims[1] = width
            self._copy_int_rows_shader(self._row_operation_mask_i32, target.reshape(-1), source.reshape(-1), self._update_rows_dims, threads=(count,), group_size=(min(count, 256),))
            return
        expanded = mask.reshape(self.batch_size, *[1] * (target.ndim - 1))
        target.copy_(torch.where(expanded, source, target))

    def record_warning_rows(self, mask, first_bad, warning, *, autoreset):
        """Update one warning entry in selected rows without touching healthy rows."""
        torch = self._torch
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (self.batch_size,) or (mask.device != self._qvel.device) or (not mask.is_contiguous()):
            raise ValueError('warning mask must be contiguous bool[batch_size]')
        if not isinstance(first_bad, torch.Tensor) or first_bad.dtype != torch.int32 or tuple(first_bad.shape) != (self.batch_size,) or (first_bad.device != self._qvel.device) or (not first_bad.is_contiguous()):
            raise ValueError('first_bad must be contiguous int32[batch_size]')
        if isinstance(warning, bool) or not isinstance(warning, int) or (not 0 <= warning < self._warning_number.shape[1]):
            raise ValueError('warning index is out of range')
        if self._warning_rows_shader is not None:
            self._row_operation_mask_i32.copy_(mask)
            self._warning_rows_dims[0] = self.batch_size
            self._warning_rows_dims[1] = self._warning_number.shape[1]
            self._warning_rows_dims[2] = warning
            self._warning_rows_dims[3] = int(bool(autoreset))
            self._warning_rows_shader(self._row_operation_mask_i32, first_bad, self._warning_number.reshape(-1), self._warning_lastinfo.reshape(-1), self._warning_rows_dims, threads=(self.batch_size,), group_size=(min(self.batch_size, 128),))
            return
        rows = torch.arange(self.batch_size, device=self._device)[mask]
        if rows.numel():
            if autoreset:
                self._warning_number[rows, warning] = 1
            else:
                self._warning_number[rows, warning] += 2
            self._warning_lastinfo[rows, warning] = first_bad[rows]

    def invalidate_bool_rows(self, values, mask):
        """Clear selected bool rows with raw writes, preserving record versions."""
        torch = self._torch
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (self.batch_size,) or (mask.device != self._qvel.device) or (not mask.is_contiguous()):
            raise ValueError('mask must be contiguous bool[batch_size]')
        if not isinstance(values, torch.Tensor) or values.dtype != torch.bool or tuple(values.shape) != (self.batch_size,) or (values.device != self._qvel.device) or (not values.is_contiguous()):
            raise ValueError('values must be contiguous bool[batch_size]')
        if self._invalidate_bool_rows_shader is not None:
            self._row_operation_mask_i32.copy_(mask)
            self._clear_rows_dims[0] = self.batch_size
            self._clear_rows_dims[1] = 1
            self._invalidate_bool_rows_shader(self._row_operation_mask_i32, values, self._clear_rows_dims, threads=(self.batch_size,), group_size=(min(self.batch_size, 128),))
        else:
            values.copy_(torch.where(mask, torch.zeros_like(values), values))

    def copy_masked_strided_rows(self, target, source, mask, *, offset):
        """Copy contiguous per-row values into a fixed offset of a wider target."""
        torch = self._torch
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (self.batch_size,) or (mask.device != self._qvel.device) or (not mask.is_contiguous()):
            raise ValueError('mask must be contiguous bool[batch_size]')
        if not isinstance(target, torch.Tensor) or target.dtype != torch.float32 or target.ndim != 2 or (target.shape[0] != self.batch_size) or (target.device != self._qvel.device) or (not target.is_contiguous()):
            raise ValueError('target must be contiguous float32 [B,width]')
        if not isinstance(source, torch.Tensor) or source.dtype != torch.float32 or source.ndim != 2 or (source.shape[0] != self.batch_size) or (source.device != self._qvel.device) or (not source.is_contiguous()):
            raise ValueError('source must be contiguous float32 [B,width]')
        width, target_width = (int(source.shape[1]), int(target.shape[1]))
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0 or (offset + width > target_width):
            raise ValueError('strided row copy offset is out of range')
        if width == 0:
            return
        if self._copy_strided_float_rows_shader is not None:
            self._row_operation_mask_i32.copy_(mask)
            self._strided_copy_dims[0] = self.batch_size
            self._strided_copy_dims[1] = target_width
            self._strided_copy_dims[2] = width
            self._strided_copy_dims[3] = offset
            count = self.batch_size * width
            if count > (1 << 31) - 1:
                raise ValueError('strided row copy exceeds int32 kernel indexing')
            self._copy_strided_float_rows_shader(self._row_operation_mask_i32, target.reshape(-1), source.reshape(-1), self._strided_copy_dims, threads=(count,), group_size=(min(count, 256),))
            return
        target[:, offset:offset + width].copy_(torch.where(mask[:, None], source, target[:, offset:offset + width]))

    def copy_masked_packed_rows(self, target, source, mask, *, row_offset):
        """Copy selected worlds of packed `[B, rows, width]` row families."""
        torch = self._torch
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or tuple(mask.shape) != (self.batch_size,) or (mask.device != self._qvel.device) or (not mask.is_contiguous()):
            raise ValueError('mask must be contiguous bool[batch_size] on the state device')
        for name, value in (('target', target), ('source', source)):
            if not isinstance(value, torch.Tensor) or value.device != self._qvel.device or value.dtype != torch.float32 or (value.ndim != 3) or (value.shape[0] != self.batch_size) or (not value.is_contiguous()):
                raise ValueError(f'{name} must be contiguous float32 [batch, rows, width]')
        if source.shape[2] != target.shape[2]:
            raise ValueError('packed row widths must match')
        if isinstance(row_offset, bool) or not isinstance(row_offset, int) or row_offset < 0 or (row_offset + int(source.shape[1]) > int(target.shape[1])):
            raise ValueError('packed row destination is outside the target')
        batch = self.batch_size
        rows, width = (int(source.shape[1]), int(source.shape[2]))
        source_count = batch * rows * width
        target_count = batch * int(target.shape[1]) * width
        if max(source_count, target_count) > (1 << 31) - 1:
            raise ValueError('packed masked copy exceeds signed int32 indexing')
        if rows == 0 or width == 0:
            return
        if self._copy_masked_packed_rows_shader is not None:
            self._row_operation_mask_i32.copy_(mask)
            dims = self._copy_packed_dims
            dims[0] = batch
            dims[1] = rows
            dims[2] = width
            dims[3] = int(source.shape[1])
            dims[4] = int(target.shape[1])
            dims[5] = row_offset
            self._copy_masked_packed_rows_shader(self._row_operation_mask_i32, target.reshape(-1), source.reshape(-1), dims, threads=(source_count,), group_size=(min(source_count, 256),))
            return
        target[:, row_offset:row_offset + rows].copy_(torch.where(mask[:, None, None], source, target[:, row_offset:row_offset + rows]))

    def snapshot(self):
        """Copy kinematic/equality/mocap/activation rows to a host checkpoint.

    Narrow device-state contract only: retained solver multipliers, held
    per-call inputs and stored sensor samples are NOT included. Use
    :meth:`MetalSimulation.snapshot` for full replayable checkpoints (R03).
    """
        self._precision.synchronize(self._qpos, self._qvel)
        snap = StateSnapshot(model_fingerprint=self._model_fingerprint, profile_fingerprint=self._profile_fingerprint, timestep=self.profile.timestep, nq=self._model.nq, nv=self._model.nv, batch_size=self.batch_size, qpos=self._qpos.detach().cpu().numpy(), qvel=self._qvel.detach().cpu().numpy(), qacc=self._qacc.detach().cpu().numpy(), time=self._time.detach().cpu().numpy(), status=self._status.detach().cpu().numpy(), schema_version=7, precision_words=self._precision.words.detach().cpu().numpy(), neq=self._neq, eq_active=self._eq_active.detach().cpu().numpy() if self._neq else None, nmocap=self._nmocap, mpos=self._mpos.detach().cpu().numpy() if self._nmocap else None, mquat=self._mquat.detach().cpu().numpy() if self._nmocap else None, nact=self._na, act=self._act.detach().cpu().numpy() if self._na else None, warning_number=self._warning_number.detach().cpu().numpy(), warning_lastinfo=self._warning_lastinfo.detach().cpu().numpy(), row_reset_epoch=self._row_reset_epoch.detach().cpu().numpy())
        if hasattr(self, '_on_snapshot') and callable(self._on_snapshot):
            self._on_snapshot(snap)
        return snap

    def validate_snapshot(self, snapshot, env_ids=None, *, _r013=None):
        """Preflight a restore without touching this state's tensors or hooks.

    Full simulation restore uses this before invoking stateful extension
    callbacks. A shallow probe with empty CPU tensor backings runs the exact
    StateSnapshot validators and shape/selection logic while avoiding device
    readbacks or writes to the live state.
    """
        def _run(_v013):
            def _created(role, tensor):
                return tensor if _v013 is None else _v013.created(role,tensor)
            import copy
            import torch
            probe = copy.copy(self)
            probe._device = torch.device('cpu')
            probe._precision = RetainedState(_created('restore.validation.initial_qpos', torch.zeros_like(self._qpos, device='cpu')), _created('restore.validation.initial_qvel', torch.zeros_like(self._qvel, device='cpu'))) if _v013 is None else RetainedState(_created('restore.validation.initial_qpos', torch.zeros_like(self._qpos, device='cpu')), _created('restore.validation.initial_qvel', torch.zeros_like(self._qvel, device='cpu')), _original013_created=_v013.created)
            for name, value in vars(self).items():
                if isinstance(value, torch.Tensor):
                    setattr(probe, name, _created('restore.validation.direct_empty.' + name, torch.empty(tuple(value.shape), dtype=value.dtype, device='cpu')))
                elif name.startswith('_on_'):
                    try:
                        delattr(probe, name)
                    except AttributeError:
                        pass
            probe.restore(snapshot, env_ids=env_ids) if _v013 is None else probe.restore(snapshot, env_ids=env_ids, _r013=_v013)
            return True

        if _r013 is None or getattr(_r013, '_ledger', None) is None:
            return _run(None)
        from mujoco_metal.operation_ownership import operation
        _validation_entry = operation(_r013._ledger._sim(), 'restore_validation', inputs={'state': self, 'snapshot': snapshot, 'env_ids': env_ids}, parent=_r013, parent_edge='restore.validation')
        try:
            with _validation_entry as _v013:
                _v013.preflight_original013_restore_validation()
                return _run(_v013)
        finally:
            _validation_entry.finish_entry_authority()

    def restore(self, snapshot, env_ids=None, *, _r013=None):
        """Restore a matching checkpoint only after validating every field."""

        def _original013_restore_created(role, tensor):
            if _r013 is not None:
                _r013.created(role, tensor)
            return tensor
        if not isinstance(snapshot, StateSnapshot):
            raise TypeError('snapshot must be a StateSnapshot')
        if snapshot.schema_version not in (1, 2, 3, 4, 5, 6, 7):
            raise ValueError('unsupported state snapshot schema')
        if snapshot.model_fingerprint != self._model_fingerprint or snapshot.profile_fingerprint != self._profile_fingerprint or snapshot.timestep != self.profile.timestep or (snapshot.nq != self._model.nq) or (snapshot.nv != self._model.nv) or (snapshot.batch_size != self.batch_size):
            raise ValueError('snapshot model, profile, timestep, or dimensions do not match')
        ids = self._env_ids(env_ids) if env_ids is not None else None
        if ids is not None and ids.size == 0:
            raise ValueError('env_ids must select at least one world')
        if hasattr(self, '_on_validate_restore') and callable(self._on_validate_restore):
            self._on_validate_restore(snapshot, env_ids=ids)
        if self._neq == 0:
            if snapshot.schema_version >= 2 and snapshot.neq != 0:
                raise ValueError('snapshot equality dimensions do not match')
            eq_checked = None
        else:
            if snapshot.schema_version == 1:
                raise ValueError('snapshot schema 1 has no equality activity; refusing to restore into a model with equalities (would silently lose activity)')
            if snapshot.neq != self._neq:
                raise ValueError('snapshot equality dimensions do not match')
            eq_checked = self._validate_eq_active(snapshot.eq_active, (self.batch_size, self._neq), 'eq_active')
        if self._nmocap == 0:
            if snapshot.schema_version >= 3 and (snapshot.nmocap != 0 or snapshot.mpos is not None or snapshot.mquat is not None):
                raise ValueError('snapshot mocap dimensions do not match')
            mocap_checked = None
        else:
            if snapshot.schema_version < 3:
                raise ValueError('snapshot schema <3 has no mocap poses; refusing to restore into a model with mocap bodies (would silently lose poses)')
            if snapshot.nmocap != self._nmocap:
                raise ValueError('snapshot mocap dimensions do not match')
            mocap_checked = self._checked_mocap_pair(snapshot.mpos, snapshot.mquat, self.batch_size)
        if self._na == 0:
            if snapshot.schema_version >= 4 and (snapshot.nact != 0 or snapshot.act is not None):
                raise ValueError('snapshot activation dimensions do not match')
            act_checked = None
        else:
            if snapshot.schema_version < 4:
                raise ValueError('snapshot schema <4 has no activation state; refusing to restore into a model with activation state (would silently lose act)')
            if snapshot.nact != self._na:
                raise ValueError('snapshot activation dimensions do not match')
            act_checked = self._host_values(snapshot.act, (self.batch_size, self._na), 'act')
        qpos = self._validate_qpos(self._host_values(snapshot.qpos, (self.batch_size, self._model.nq), 'qpos'))
        qvel = self._host_values(snapshot.qvel, (self.batch_size, self._model.nv), 'qvel')
        qacc = self._host_values(snapshot.qacc, (self.batch_size, self._model.nv), 'qacc')
        time = self._host_values(snapshot.time, (self.batch_size,), 'time')
        if np.any(time < 0):
            raise ValueError('snapshot time must be nonnegative')
        status = np.asarray(snapshot.status)
        if status.shape != (self.batch_size,) or status.dtype.kind not in 'iu':
            raise ValueError('snapshot status has an invalid shape or dtype')
        if np.any(status < np.iinfo(np.int32).min) or np.any(status > np.iinfo(np.int32).max):
            raise ValueError('snapshot status values must fit in int32')
        nwarn = int(mujoco.mjtWarning.mjNWARNING)
        if snapshot.schema_version >= 5:
            warning_values = []
            for name in ('warning_number', 'warning_lastinfo'):
                raw = getattr(snapshot, name)
                value = np.asarray(raw)
                if value.shape != (self.batch_size, nwarn) or value.dtype.kind not in 'iu':
                    raise ValueError(f'snapshot {name} has an invalid shape or dtype')
                if np.any(value < np.iinfo(np.int32).min) or np.any(value > np.iinfo(np.int32).max):
                    raise ValueError(f'snapshot {name} values must fit in int32')
                warning_values.append(np.asarray(value, dtype=np.int32, order='C'))
        else:
            warning_values = [np.zeros((self.batch_size, nwarn), dtype=np.int32) for _ in range(2)]
        if snapshot.schema_version >= 6:
            row_epoch = np.asarray(snapshot.row_reset_epoch)
            if row_epoch.shape != (self.batch_size,) or row_epoch.dtype.kind not in 'iu' or np.any(row_epoch < 0) or np.any(row_epoch > np.iinfo(np.int32).max):
                raise ValueError('snapshot row_reset_epoch has an invalid shape or value')
            row_epoch = np.asarray(row_epoch, dtype=np.int32, order='C')
        else:
            row_epoch = np.zeros((self.batch_size,), dtype=np.int32)
        if snapshot.schema_version >= 7:
            (precision, pos_represented, _) = validate_residuals(qpos, qvel, snapshot.precision_words)
            self._validate_qpos(pos_represented)
        else:
            precision = np.zeros((self.batch_size, 2 * self._model.nq + 2 * self._model.nv), np.float32)
        precision_tensor = _original013_restore_created('restore.state.as_tensor.source_1308_27', self._torch.as_tensor(precision, dtype=self._torch.float32, device=self._device))
        self._precision.synchronize(self._qpos, self._qvel)
        tensors = (_original013_restore_created('restore.state.as_tensor.source_1310_19', self._torch.as_tensor(qpos, dtype=self._torch.float32, device=self._device)), _original013_restore_created('restore.state.as_tensor.source_1310_96', self._torch.as_tensor(qvel, dtype=self._torch.float32, device=self._device)), _original013_restore_created('restore.state.as_tensor.source_1310_173', self._torch.as_tensor(qacc, dtype=self._torch.float32, device=self._device)), _original013_restore_created('restore.state.as_tensor.source_1310_250', self._torch.as_tensor(time, dtype=self._torch.float32, device=self._device)), _original013_restore_created('restore.state.as_tensor.source_1310_327', self._torch.as_tensor(np.asarray(status, dtype=np.int32).copy(), dtype=self._torch.int32, device=self._device)), _original013_restore_created('restore.state.as_tensor.source_1310_439', self._torch.as_tensor(warning_values[0].copy(), dtype=self._torch.int32, device=self._device)), _original013_restore_created('restore.state.as_tensor.source_1310_534', self._torch.as_tensor(warning_values[1].copy(), dtype=self._torch.int32, device=self._device)))
        if ids is None:
            self._precision.words.copy_(precision_tensor)
            (self._qpos, self._qvel, self._qacc, self._time, self._status, self._warning_number, self._warning_lastinfo) = tensors
            self._row_reset_epoch = _original013_restore_created('restore.state.as_tensor.source_1314_36', self._torch.as_tensor(row_epoch.copy(), dtype=self._torch.int32, device=self._device))
            if self._neq > 0:
                self._eq_active = _original013_restore_created('restore.state.as_tensor.source_1316_34', self._torch.as_tensor(eq_checked, dtype=self._torch.int32, device=self._device))
            if self._nmocap > 0:
                self._mpos = _original013_restore_created('restore.state.as_tensor.source_1318_29', self._torch.as_tensor(mocap_checked[0], dtype=self._torch.float32, device=self._device))
                self._mquat = _original013_restore_created('restore.state.as_tensor.source_1319_30', self._torch.as_tensor(mocap_checked[1], dtype=self._torch.float32, device=self._device))
            if self._na > 0:
                self._act = _original013_restore_created('restore.state.as_tensor.source_1321_28', self._torch.as_tensor(act_checked, dtype=self._torch.float32, device=self._device))
        else:
            index = _original013_restore_created('restore.state.as_tensor.source_1323_20', self._torch.as_tensor(ids, dtype=self._torch.int64, device=self._device))
            self._precision.words[index] = _original013_restore_created('restore.state.selected.source_1324_43', precision_tensor[index])
            self._qpos[index] = _original013_restore_created('restore.state.selected.source_1325_32', tensors[0][index])
            self._qvel[index] = _original013_restore_created('restore.state.selected.source_1326_32', tensors[1][index])
            self._qacc[index] = _original013_restore_created('restore.state.selected.source_1327_32', tensors[2][index])
            self._time[index] = _original013_restore_created('restore.state.selected.source_1328_32', tensors[3][index])
            self._status[index] = _original013_restore_created('restore.state.selected.source_1329_34', tensors[4][index])
            self._warning_number[index] = _original013_restore_created('restore.state.selected.source_1330_42', tensors[5][index])
            self._warning_lastinfo[index] = _original013_restore_created('restore.state.selected.source_1331_44', tensors[6][index])
            self._row_reset_epoch[index] = _original013_restore_created('restore.state.selected.source_1332_43', _original013_restore_created('restore.state.as_tensor.source_1332_43', self._torch.as_tensor(row_epoch.copy(), dtype=self._torch.int32, device=self._device))[index])
            if self._neq > 0:
                self._eq_active[index] = _original013_restore_created('restore.state.selected.source_1334_41', _original013_restore_created('restore.state.as_tensor.source_1334_41', self._torch.as_tensor(eq_checked, dtype=self._torch.int32, device=self._device))[index])
            if self._nmocap > 0:
                self._mpos[index] = _original013_restore_created('restore.state.selected.source_1336_36', _original013_restore_created('restore.state.as_tensor.source_1336_36', self._torch.as_tensor(mocap_checked[0], dtype=self._torch.float32, device=self._device))[index])
                self._mquat[index] = _original013_restore_created('restore.state.selected.source_1337_37', _original013_restore_created('restore.state.as_tensor.source_1337_37', self._torch.as_tensor(mocap_checked[1], dtype=self._torch.float32, device=self._device))[index])
            if self._na > 0:
                self._act[index] = _original013_restore_created('restore.state.selected.source_1339_35', _original013_restore_created('restore.state.as_tensor.source_1339_35', self._torch.as_tensor(act_checked, dtype=self._torch.float32, device=self._device))[index])
        self._generation += 1
        self._precision.bind(self._qpos, self._qvel)
        if hasattr(self, '_on_restore') and callable(self._on_restore):
            self._on_restore(snapshot, env_ids=ids) if _r013 is None else self._on_restore(snapshot, env_ids=ids, _r013=_r013)
        return self._generation

    def reset_to_default(self, env_ids=None):
        """Reset selected worlds to compiled qpos0/eq_active0/mocap reference frames."""
        return self.reset(env_ids=env_ids)
