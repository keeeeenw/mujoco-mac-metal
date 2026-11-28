"""Pure source declarations for the original static no-Coupled lifecycle.

This component does not create an OperationPlan, inspect live tensor values,
allocate device storage or admit a lifecycle. Program/selector/HOST-array and
backend/error custody composition must be completed before runtime use.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ArraySource:
    path: tuple
    shape: tuple
    dtype: str
    owner_kind: str

    @property
    def bytes(self):
        return math.prod(self.shape) * {'float32': 4, 'int32': 4,
                                      'int64': 8, 'bool': 1}[self.dtype]


@dataclass(frozen=True)
class CreationSource:
    role: str
    shape: tuple
    dtype: str
    expression: str

    @property
    def bytes(self):
        return math.prod(self.shape) * {'float32': 4, 'int32': 4,
                                      'int64': 8, 'bool': 1}[self.dtype]


@dataclass(frozen=True)
class StaticLifecycleTerms:
    snapshot_arrays: tuple
    snapshot_none_fields: tuple
    restore_prefix: tuple
    restore_state: tuple
    restore_body: tuple
    reset_body: tuple
    reset_inplace_writes: tuple
    source_sensor_low_owner: tuple
    raw_program_same_owner: bool
    batch: int
    sensor_width: int
    requires_sensor_LOW_creation_binding: bool
    source_complete: bool = False
    backend_and_selector_composed: bool = False
    operation_plan_published: bool = False


def _mapping(rows, label):
    if type(rows) is not tuple or any(type(row) is not tuple or len(row) != 2
                                     for row in rows):
        raise ValueError(label + ' source mapping differs')
    result = dict(rows)
    if len(result) != len(rows):
        raise ValueError(label + ' duplicate source key')
    return result


def declare_static_sensor_lifecycle(context, pieces, *, sensor_sample,
                                   sensor_low, raw_sample, raw_sensor_low, tree_count):
    """Declare extents from constructor terms, never observed storage sizes.

    Presence bits describe independently validated snapshot/source alternatives;
    they cannot size arrays or introduce new optional physical programs. The
    current component covers the original shared ordinary/raw SensorProgram.
    """
    if type(context) is not dict or context.get('profile') != 'integrated_euler_v1' or context.get('device') != 'mps':
        raise ValueError('static lifecycle source profile/device differs')
    counts = _mapping(context.get('model_counts'), 'model')
    lowering = _mapping(context.get('lowering_counts'), 'lowering')
    flags = _mapping(context.get('selection_metadata'), 'selection')
    expected_selection = {'actuation', 'fixed_tendons', 'passive_forces', 'fluid_forces',
                          'coupled_constraints', 'sensor_query', 'euler_damping', 'batch',
                          'coupled_rows', 'component_mass', 'sparse_implicit', 'general_actuation',
                          'transmissions', 'spatial_tendons', 'flex', 'diag_exact',
                          'energy_sensors', 'cable', 'touch_grid', 'raw_sensor_replacement', 'sleep'}
    if set(flags) != expected_selection:
        raise ValueError('static lifecycle selection key source differs')
    if type(tree_count) is not int or tree_count != 0:
        raise ValueError('static lifecycle compiled tree source differs')
    if type(flags.get('coupled_constraints')) is not bool or flags['coupled_constraints']:
        raise ValueError('static lifecycle requires original absent coupled owner')
    batch = flags.get('batch')
    if type(batch) is not int or batch < 1:
        raise ValueError('static lifecycle batch source differs')
    for key in ('nq', 'nv'):
        if type(counts.get(key)) is not int or counts[key] != 0:
            raise ValueError('static lifecycle requires zero source ' + key)
    if any(type(lowering.get(key)) is not int or lowering[key] != 0
           for key in ('nr', 'nr_joint', 'neq')):
        raise ValueError('static lifecycle row source differs')
    for key in ('nu', 'na', 'neq', 'nmocap', 'ntendon', 'nflex',
                'nhistory', 'nuserdata', 'npluginstate'):
        if key in counts and (type(counts[key]) is not int or counts[key] != 0):
            raise ValueError('static lifecycle optional source count: ' + key)
    for name in ('sensor_sample', 'sensor_low', 'raw_sample', 'raw_sensor_low'):
        if type(locals()[name]) is not bool:
            raise ValueError('snapshot presence must be a source boolean: ' + name)
    if flags.get('raw_sensor_replacement') is not False or raw_sample or raw_sensor_low:
        raise ValueError('distinct raw sensor source component remains uncomposed')
    for key in ('actuation', 'fixed_tendons', 'fluid_forces', 'euler_damping',
                'component_mass', 'sparse_implicit', 'general_actuation',
                'transmissions', 'spatial_tendons', 'flex', 'diag_exact',
                'energy_sensors', 'cable', 'touch_grid', 'sleep'):
        if flags.get(key) is not False:
            raise ValueError('static lifecycle optional program source: ' + key)
    if type(pieces) is not tuple or any(type(row) is not tuple or len(row) != 2
                                      for row in pieces):
        raise ValueError('constructor source pieces differ')
    parts = dict(pieces)
    if len(parts) != len(pieces) or 'coupled' in parts or set(parts) != {'state', 'direct', 'core', 'nested', 'energy', 'component', 'implicit', 'secondary', 'sensors', 'flex'}:
        raise ValueError('static lifecycle constructor groups differ')
    state = {term.path: term for term in parts['state'].residents}
    direct = {term.path: term for term in parts['direct'].residents}
    sensor_views = {view.path: view for view in parts['sensors'].views}
    low_path = ('_sensors', '_s_state_out_low')
    low = sensor_views.get(low_path)
    if low is None or low.dtype != 'float32' or len(low.shape) != 2 or low.shape[0] != batch:
        raise ValueError('static lifecycle sensor LOW source owner absent')
    width = low.shape[1]
    if type(width) is not int or width < 0 or batch * max(width, 1) >= 1 << 31:
        raise ValueError('static lifecycle sensor extent exceeds source int32 domain')
    if counts.get('nsensordata') is not None and counts['nsensordata'] != width:
        raise ValueError('compiled sensor width disagrees with constructor view')
    # Original constructor flags select one ordinary/raw owner. Its actual
    # identity remains a required later program-graph check, not authority
    # inferred from observed receiver attributes.
    for path in [('_eq_active',), ('_mpos',), ('_mquat',), ('_act',),
                 ('_history',), ('_userdata',), ('_plugin_state',)]:
        if path in state and math.prod(state[path].shape):
            raise ValueError('static lifecycle optional state source remains uncomposed')
    if math.prod(direct[('_control',)].shape):
        raise ValueError('static lifecycle actuator source remains uncomposed')
    for group, terms in pieces:
        if terms.device != 'mps':
            raise ValueError('static lifecycle constructor source device differs')
        for term in terms.residents:
            width_bytes = {'float32':4, 'int32':4, 'int64':8, 'bool':1, 'uint8':1}.get(term.dtype)
            if width_bytes is None or term.payload_bytes != math.prod(term.shape)*width_bytes:
                raise ValueError('static lifecycle source term payload mismatch')
    arrays = []
    def array(path, term, kind):
        arrays.append(ArraySource(tuple(path), tuple(term.shape), term.dtype, kind))
    for name, attr in (('qpos', '_qpos'), ('qvel', '_qvel'), ('qacc', '_qacc'),
                       ('time', '_time'), ('status', '_status'),
                       ('warning_number', '_warning_number'),
                       ('warning_lastinfo', '_warning_lastinfo'),
                       ('row_reset_epoch', '_row_reset_epoch')):
        array(('device', name), state[(attr,)], 'readonly_state_bytes')
    array(('device', 'precision_words'), state[('_precision', 'words')], 'readonly_state_bytes')
    for name, attr in (('history', '_history'), ('qacc_warmstart', '_qacc_warmstart'),
                       ('userdata', '_userdata'), ('plugin_state', '_plugin_state')):
        array(('native_state', name), state[(attr,)], 'owned_snapshot_copy')
    for name, attr in (('control', '_control'), ('wrench', '_body_wrench'),
                       ('force', '_applied_force')):
        array(('held', name), direct[(attr,)], 'owned_snapshot_copy')
    arrays.extend((ArraySource(('energy_computed',), (batch, 2), 'int32', 'owned_snapshot_copy'),
                   ArraySource(('sensor_plugin_status',), (batch,), 'int32', 'owned_snapshot_copy'),
                   ArraySource(('islands', 'tree_asleep'), (batch,max(tree_count,1)), 'bool', 'owned_snapshot_copy'),
                   ArraySource(('islands', '_stationary_steps'), (batch,max(tree_count,1)), 'int32', 'owned_snapshot_copy')))
    if sensor_sample:
        arrays.append(ArraySource(('sensordata',), (batch, width), 'float32', 'owned_snapshot_copy'))
    if sensor_low:
        arrays.append(ArraySource(('sensordata_low',), tuple(low.shape), low.dtype, 'owned_snapshot_copy'))
    none = [('warmstart',), ('device', 'warmstart_multiplier'), ('raw_sensordata',),
            ('raw_sensordata_low',), ('energy',), ('delay',), ('sleep_schedule',),
            ('flex',), ('device', 'eq_active'), ('device', 'mpos'),
            ('device', 'mquat'), ('device', 'act')]
    if not sensor_sample: none.append(('sensordata',))
    if not sensor_low: none.append(('sensordata_low',))
    prefix = [CreationSource('restore.staging.flags', (batch, 2), 'int32', 'original_as_tensor_HOST'),
              CreationSource('restore.sensor_diagnostics._sensor_plugin_status.staged', (batch,), 'int32', 'original_clone'),
              CreationSource('restore.sensor_diagnostics._sensor_plugin_status.source', (batch,), 'int32', 'original_as_tensor_HOST')]
    from mujoco_metal.operation_source_plans import _ORIGINAL013_STATE_RESTORE_SOURCE_SITES
    restored = []
    for role, kind, path, dtype, mode, guards in _ORIGINAL013_STATE_RESTORE_SOURCE_SITES:
        if mode == 'selected' or any(guard not in state for guard in guards):
            continue
        term = state.get(path)
        if term is None or term.dtype != dtype:
            raise ValueError('state restore source slot differs: ' + role)
        restored.append(CreationSource(role, tuple(term.shape), dtype, 'original_state_full_restore'))
    body = []
    for name, attr in (('history', '_history'), ('qacc_warmstart', '_qacc_warmstart'),
                       ('userdata', '_userdata'), ('plugin_state', '_plugin_state')):
        term = state[(attr,)]
        body.append(CreationSource('restore.body.native_state.' + name, tuple(term.shape), term.dtype, 'original_as_tensor_HOST'))
    for name, attr in (('control', '_control'), ('wrench', '_body_wrench'), ('force', '_applied_force')):
        term = direct[(attr,)]
        body.append(CreationSource('restore.body.held.' + name, tuple(term.shape), term.dtype, 'original_as_tensor_HOST'))
    if sensor_sample:
        # The existing lazy stored sample may need its original allocation;
        # the plan compiler must select that source alternative independently.
        body.append(CreationSource('restore.body.sensordata.source', (batch, width), 'float32', 'original_as_tensor_HOST'))
    if sensor_low:
        body.append(CreationSource('restore.body.sensordata_low.source', tuple(low.shape), low.dtype, 'original_as_tensor_HOST_existing_unbound_site'))
    reset = [CreationSource('reset.upload.index', (batch,), 'int64', 'original_as_tensor_HOST')]
    for role, shape, dtype in [('reset.upload.qpos', (batch, 0), 'float32'),
                               ('reset.upload.qvel', (batch, 0), 'float32'),
                               ('reset.zero.qacc', (batch, 0), 'float32'),
                               ('reset.zero.time', (batch,), 'float32'),
                               ('reset.zero.status', (batch,), 'int32')]:
        reset.append(CreationSource(role, shape, dtype, 'original_reset_factory'))
    for name in ('_qpos', '_qvel', '_qacc', '_time', '_status', '_warning_number',
                 '_warning_lastinfo', '_history', '_qacc_warmstart', '_userdata', '_plugin_state'):
        term = state[(name,)]
        reset.append(CreationSource('reset.state.' + name, tuple(term.shape), term.dtype, 'original_clone'))
    reset.append(CreationSource('reset.upload.precision', (batch, 0), 'float32', 'original_as_tensor_HOST'))
    inplace = [(('_sensors', '_s_state_out_low'), tuple(low.shape), low.dtype),
               (('_sensor_plugin_status',), (batch,), 'int32')]
    for row in (*prefix, *restored, *body, *reset):
        if math.prod(row.shape) >= 1 << 31 or any(type(x) is not int or x < 0 for x in row.shape):
            raise ValueError('lifecycle source extent exceeds unchanged int32 domain')
    if any('warmstart.value' in row.role for row in body):
        raise ValueError('absent coupled source cannot own warmstart upload')
    return StaticLifecycleTerms(tuple(arrays), tuple(none), tuple(prefix),
                                tuple(restored), tuple(body), tuple(reset),
                                tuple(inplace), low_path, True, batch, width,
                                sensor_low)
