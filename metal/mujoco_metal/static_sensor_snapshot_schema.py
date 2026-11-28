"""Metadata-only schema component; no runtime lifecycle admission or values."""
import dataclasses
import numpy as np


def validate_static_sensor_snapshot(snapshot, terms, *, model_fingerprint,
                                    profile_fingerprint, timestep, nbody):
    from mujoco_metal.device_state import StateSnapshot
    from mujoco_metal.operation_source_plans import _ORIGINAL013_NATIVE_SNAPSHOT_SOURCE_GRAMMAR
    grammar = dict(_ORIGINAL013_NATIVE_SNAPSHOT_SOURCE_GRAMMAR)
    if type(snapshot) is not dict or set(snapshot) != set(grammar['snapshot_keys']):
        raise ValueError('static snapshot source key grammar differs')
    device = snapshot['device']
    if type(device) is not StateSnapshot or set(vars(device)) != {f.name for f in dataclasses.fields(StateSnapshot)}:
        raise ValueError('static StateSnapshot source fields differ')
    if terms.source_complete or terms.operation_plan_published:
        raise ValueError('schema component cannot inherit lifecycle admission')
    if type(nbody) is not int or nbody < 1 or not terms.raw_program_same_owner:
        raise ValueError('static snapshot constructor source differs')
    b = terms.batch
    def scalar(actual, expected, name):
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError('static snapshot source scalar differs: ' + name)
    for name, expected in [('schema_version', 1), ('model_fingerprint', model_fingerprint),
                           ('profile_fingerprint', profile_fingerprint), ('batch_size', b),
                           ('nr', 0), ('nsensordata', terms.sensor_width), ('nu', 0),
                           ('nv', 0), ('nbody', nbody), ('sensor_diagnostics_version', 1),
                           ('energy_manual', False)]:
        scalar(snapshot[name], expected, name)
    for name, expected in [('schema_version', 7), ('model_fingerprint', model_fingerprint),
                           ('profile_fingerprint', profile_fingerprint), ('timestep', timestep),
                           ('nq', 0), ('nv', 0), ('batch_size', b), ('neq', 0),
                           ('nmocap', 0), ('nact', 0)]:
        scalar(getattr(device, name), expected, 'device.' + name)
    for root, keys in [('held', [name for name, attr in grammar['held_fields']]),
                       ('native_state', [name for name, attr in grammar['native_fields']]),
                       ('islands', grammar['island_keys']), ('plugins', ())]:
        value = snapshot[root]
        if type(value) is not dict or set(value) != set(keys):
            raise ValueError('static snapshot source mapping differs: ' + root)
    def at(path):
        value = snapshot
        for key in path:
            value = getattr(value, key) if type(value) is StateSnapshot else value[key]
        return value
    for path in terms.snapshot_none_fields:
        if at(path) is not None:
            raise ValueError('static snapshot absent source owner differs: ' + '.'.join(path))
    rows = []
    for row in terms.snapshot_arrays:
        value = at(row.path)
        if (type(value) is not np.ndarray or tuple(value.shape) != row.shape or
                value.dtype != np.dtype(row.dtype) or not value.dtype.isnative or
                not value.flags.c_contiguous or value.nbytes != row.bytes):
            raise ValueError('static snapshot array source layout differs: ' + '.'.join(row.path))
        if row.owner_kind == 'readonly_state_bytes':
            base = value.base
            readonly = (not value.flags.writeable and type(base) is np.ndarray and
                        type(base.base) is bytes and len(base.base) == row.bytes and
                        int(base.ctypes.data) == int(value.ctypes.data))
            owned = value.flags.owndata and value.flags.writeable and value.base is None
            if not (readonly or owned):
                raise ValueError('static state snapshot array lacks original backing kind')
        elif row.owner_kind == 'owned_snapshot_copy':
            if not value.flags.owndata or not value.flags.writeable or value.base is not None:
                raise ValueError('static outer snapshot array is not an owned source copy')
        else:
            raise ValueError('unknown static snapshot array backing kind')
        rows.append((row.path, row.shape, row.dtype, row.bytes, row.owner_kind))
    return dict(source_complete=False, source_input_grammar_complete=True,
                input_array_declarations=tuple(rows),
                caller_owned_input_payload_bytes=sum(row[3] for row in rows),
                no_value_reads=True, no_device_factory=True,
                numerical_validation='Original validators unchanged; not executed by this component',
                runtime_origin_backend_error_and_lifetime_proof=False,
                operation_plan_published=False)
