"""Typed source boundary for a retained independent geometry-distance cache.

No device factory, numerical readback, clone, dispatch, event query, cache reset
or physics input. The unchanged lifecycle selector keeps this tuple by reference;
its budget traversals do visit the independently owned query workspace.
"""
import dataclasses
import math

import numpy as np


def geometry_distance_cache_spec(model, descriptor, batch, geom1, geom2, cutoff, limits):
    """Derive field/cardinality/backing bounds from original HOST lowering."""
    import mujoco
    from .geometry_queries import lower_geometry_distance
    from .common_ccd_bridge import uses_pinned_mjc_convex
    from .metal_kinematics import (
        _FK_OUTPUTS, _FK_INT_INPUTS, _FK_FLOAT_INPUTS, _fk_output_layout,
        _prepare_host_arrays, _pack_fk_constants)
    from .model import snapshot_descriptor
    desc = lower_geometry_distance(model, batch, geom1, geom2, cutoff,
                                   descriptor=descriptor, limits=limits)
    sizes = desc['workspace_sizes']
    query_sizes = {k: n for k, n in sizes.items()
                   if not k.startswith('fk.') and k not in ('stage_mask', 'owned_result')}
    a, b = int(model.geom_type[geom1]), int(model.geom_type[geom2])
    terrain = 1 in (a, b)
    sdf = 8 in (a, b)
    analytic = sdf and min(a, b) >= 2 and 7 not in (a, b)
    libccd = bool(int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD))
    callbacks = sdf or terrain or (libccd and uses_pinned_mjc_convex(a, b))
    model_copy = snapshot_descriptor(descriptor)
    tensors = {}

    def tensor(path, shape, dtype='float32', root=None, offset=0, words=None):
        shape = tuple(shape)
        count = math.prod(shape)
        if count >= 1 << 31 or offset < 0:
            raise ValueError('query cache source layout exceeds int32 ABI')
        tensors[path] = (shape, dtype, path if root is None else root,
                         offset, 4 * (count if words is None else words))

    shapes = dict(hull=(sizes['hull'],), info=(sizes['info'],), pairs=(1, 3),
                  cutoff=(1,), spans=(1, 2), types=(model.ngeom,), dims=(6,),
                  results=(batch, 1, 10), zeros=(batch, max(model.ngeom, 1), 9))
    integer = {'info', 'pairs', 'spans', 'types', 'dims'}
    for name, shape in shapes.items():
        tensor('program/' + name, shape, 'int32' if name in integer else 'float32')
    if callbacks:
        for name in ('terrain_dims', 'terrain_geoms', 'terrain_margins',
                     'terrain_margin_source', 'terrain_sizes', 'terrain_bounds',
                     'terrain_map', 'terrain_status', 'terrain_matrices'):
            shape = ((3, batch, model.ngeom, 9) if name == 'terrain_matrices'
                     else (sizes[name],))
            dtype = 'int32' if name in ('terrain_dims', 'terrain_geoms',
                                       'terrain_map', 'terrain_status') else 'float32'
            tensor('program/_' + name, shape, dtype)
    if sdf:
        for name in ('contact_pair_count', 'contact_pair_records', 'contact_pair_scratch',
                     'contact_sdf_seed_records', 'contact_sdf_seed_valid',
                     'contact_sdf_seed_state', 'contact_sdf_seed_ctrl'):
            tensor('program/_sdf_workspace/' + name, (sizes[name],),
                   'int32' if name in ('contact_pair_count', 'contact_sdf_seed_valid',
                                      'contact_sdf_seed_ctrl') else 'float32')
        tensor('program/_sdf_stage_dims', (5,), 'int32')
        tensor('program/_sdf_resource_dims', (2,), 'int32')
    tensor('mask', (1 + 2 * batch,), 'int32')
    arrays = _prepare_host_arrays(model_copy)
    packed_i, offsets_i = _pack_fk_constants(arrays, _FK_INT_INPUTS, np.int32)
    packed_f, offsets_f = _pack_fk_constants(arrays, _FK_FLOAT_INPUTS, np.float32)
    tensor('fk/_arrays/static_int', (packed_i.size,), 'int32')
    tensor('fk/_arrays/static_float', (packed_f.size,))
    offsets, arena = _fk_output_layout(model_copy, batch)
    prefix = 'fk/_workspace/outputs/'
    tensor(prefix + 'pose_output', (arena,))
    for name, count_name, width in _FK_OUTPUTS:
        tensor(prefix + name, (max(batch * int(getattr(model_copy, count_name)) * width, 1),),
               root=prefix + 'pose_output', offset=offsets[name], words=arena)
    ntree = int(np.max(np.asarray(model_copy.body_treeid), initial=-1)) + 1
    for name in ('dims', 'auxiliary', 'position_words', 'qpos',
                 'tree_awake', 'tree_awake_cast', 'all_world_mask'):
        shape = ((batch, max(ntree, 1)) if name in ('tree_awake', 'tree_awake_cast')
                 else (sizes['fk.' + name],))
        tensor(prefix + name, shape,
               'int32' if name in ('dims', 'tree_awake', 'tree_awake_cast', 'all_world_mask')
               else 'float32')
    mocap_words = batch * model_copy.nmocap * 7 if model_copy.nmocap else 1
    valid = mocap_words + 2 * model_copy.nbody + batch * max(ntree, 1)
    aux_words = sizes['fk.auxiliary']
    tensor(prefix + 'cache_valid', (batch,), root=prefix + 'auxiliary',
           offset=valid, words=aux_words)
    tensor(prefix + 'pose_mismatch', (batch, max(ntree, 1)), 'int32',
           root=prefix + 'auxiliary', offset=valid + batch, words=aux_words)
    root_bytes = sum(row[4] for path, row in tensors.items() if row[2] == path)
    expected = 4 * (sum(sizes.values()) - sizes['owned_result'])
    if root_bytes != expected:
        raise ValueError('query cache source roots differ from original admission')
    base_fields = {'workspace_sizes', '_completion', '_torch', 'model', 'batch_size',
                   'count', *shapes, '_sdf', '_analytic_sdf', '_seed_tile', '_terrain',
                   '_callbacks', '_libccd'}
    if callbacks:
        base_fields.update('_' + name for name in (
            'terrain_dims', 'terrain_geoms', 'terrain_margins', 'terrain_margin_source',
            'terrain_sizes', 'terrain_bounds', 'terrain_map', 'terrain_status', 'terrain_matrices'))
    if sdf:
        base_fields.update(('_sdf_count', '_sdf_iterations', '_sdf_workspace',
                            '_sdf_stage_dims', '_sdf_resource_dims', '_sdf_resource_owner'))
    return dict(tensors=tensors, owner_bytes=expected, sizes=sizes,
                program_sizes=query_sizes, program_fields=frozenset(base_fields),
                descriptor=model_copy, offsets={**offsets_i, **offsets_f}, ntree=ntree,
                selections=dict(_sdf=sdf, _analytic_sdf=analytic, _seed_tile=32 if analytic else 0,
                                _terrain=terrain, _callbacks=callbacks, _libccd=libccd))


def validate_geometry_distance_cache(sim, *, simulation_tensors=()):
    """Validate the complete native cache graph before original lifecycle traversal.

    The returned reference is held only by the active source component. No query
    owner is adopted as simulation lambda, cloned or added to persistent storage.
    """
    import torch
    import mujoco
    from .geometry_queries import GeometryDistanceQuery, GeometryQueryProgram
    from .metal_kinematics import MetalKinematics
    from .operation_source_plans import SourcePlanIncomplete
    cache = object.__getattribute__(sim, '__dict__').get('_geometry_distance_query')
    if cache is None:
        return None

    def int_mapping(actual, expected):
        return (type(actual) is dict and set(actual) == set(expected)
                and all(type(k) is str and type(actual[k]) is int
                        and 0 <= actual[k] < 1 << 31 and actual[k] == expected[k]
                        for k in expected))

    def require(condition, label):
        if not condition:
            raise SourcePlanIncomplete('retained geometry query source differs: ' + label)

    require(type(cache) is tuple and len(cache) == 2, 'cache tuple')
    key, owner = cache
    require(type(key) is tuple and len(key) == 4, 'key tuple')
    model = sim._mjmodel
    require(type(model) is mujoco.MjModel and type(key[0]) is int and key[0] == id(model), 'model key')
    require(all(type(g) is int and 0 <= g < model.ngeom for g in key[1:3]), 'geom key')
    require(type(key[3]) is float and math.isfinite(key[3]) and
            abs(key[3]) <= np.finfo(np.float32).max and float(np.float32(key[3])) == key[3], 'cutoff key')
    require(type(owner) is GeometryDistanceQuery, 'query class')
    require(set(vars(owner)) == {'model', 'batch_size', 'workspace_sizes', 'program', 'fk', 'mask'}, 'query fields')
    batch = sim.batch_size
    require(type(owner.batch_size) is int and owner.batch_size == batch and owner.model is model, 'query model/batch')
    p, fk = owner.program, owner.fk
    require(type(p) is GeometryQueryProgram and type(fk) is MetalKinematics, 'program/FK class')
    spec = geometry_distance_cache_spec(model, sim.state._model, batch, *key[1:], sim.limits)
    require(int_mapping(owner.workspace_sizes, spec['sizes']), 'workspace sizes')
    require(set(vars(p)) == spec['program_fields'], 'program fields')
    require(p.model is model and p._torch is torch and type(p.batch_size) is int and p.batch_size == batch
            and type(p.count) is int and p.count == 1, 'program model/batch/count')
    require(int_mapping(p.workspace_sizes, spec['program_sizes']), 'program sizes')
    for name, value in spec['selections'].items():
        require(type(getattr(p, name)) is type(value) and getattr(p, name) == value, name)
    if p._sdf:
        require(type(p._sdf_count) is int and p._sdf_count == max(0, int(model.opt.sdf_initpoints))
                and type(p._sdf_iterations) is int and p._sdf_iterations == int(model.opt.sdf_iterations), 'SDF work')
        require(type(p._sdf_workspace) is dict and set(p._sdf_workspace) == {
            path.rsplit('/', 1)[1] for path in spec['tensors'] if path.startswith('program/_sdf_workspace/')}, 'SDF fields')
        r = p._sdf_resource_owner
        require(type(r) is tuple and len(r) == 5 and r[0] is p.hull and r[1] is p.info
                and r[2] is p._sdf_resource_dims and type(r[3]) is int and type(r[4]) is int
                and (r[3], r[4]) == (spec['sizes']['hull'], spec['sizes']['info']), 'SDF resource aliases')
    require(type(p._completion) is torch.mps.Event and set(vars(p._completion)) == {'_Event__eventId'}
            and type(vars(p._completion)['_Event__eventId']) is int
            and vars(p._completion)['_Event__eventId'] >= 0, 'ordering Event')
    require(set(vars(fk)) == {'model', '_torch', '_device', '_library', '_kernel',
                            '_prepare_rows_kernel', '_arrays', '_static_offsets', '_workspace'}, 'FK fields')
    require(fk._torch is torch and type(fk._device) is torch.device and fk._device == torch.device('mps'), 'FK torch/device')
    require(type(fk._library) is torch._C._mps_ShaderLibrary
            and type(fk._kernel) is torch._C._mps_MetalKernel
            and type(fk._prepare_rows_kernel) is torch._C._mps_MetalKernel, 'native FK compiler owners')

    def equal_host(actual, expected):
        if type(actual) is not type(expected):
            return False
        if isinstance(expected, np.ndarray):
            return (not actual.flags.writeable and actual.dtype == expected.dtype
                    and actual.shape == expected.shape and actual.tobytes() == expected.tobytes())
        if dataclasses.is_dataclass(expected):
            return (set(vars(actual)) == {f.name for f in dataclasses.fields(expected)}
                    and all(equal_host(getattr(actual, f.name), getattr(expected, f.name))
                            for f in dataclasses.fields(expected)))
        if type(expected) is tuple:
            return len(actual) == len(expected) and all(equal_host(a, b) for a, b in zip(actual, expected))
        return actual == expected

    require(equal_host(fk.model, spec['descriptor']), 'immutable FK descriptor')
    require(int_mapping(fk._static_offsets, spec['offsets']), 'FK constant offsets')
    require(type(fk._arrays) is dict and set(fk._arrays) == {'static_int', 'static_float'}, 'FK arrays')
    require(type(fk._workspace) is dict and set(fk._workspace) == {'batch_size', 'outputs'}
            and type(fk._workspace['batch_size']) is int and fk._workspace['batch_size'] == batch, 'FK workspace')
    outputs = fk._workspace['outputs']
    prefix = 'fk/_workspace/outputs/'
    require(type(outputs) is dict and set(outputs) == {'ntree'} | {
        path[len(prefix):] for path in spec['tensors'] if path.startswith(prefix)}, 'FK output fields')
    require(type(outputs['ntree']) is int and outputs['ntree'] == spec['ntree'], 'FK ntree')
    def contiguous_stride(shape):
        result = []
        step = 1
        for extent in reversed(shape):
            result.append(step)
            step *= max(extent, 1)
        return tuple(reversed(result))

    roots = {}
    role_tokens = {}
    tensor_objects = set()
    for path, (shape, dtype, root, offset, size) in spec['tensors'].items():
        value = owner
        for name in path.split('/'):
            value = value[name] if type(value) is dict else object.__getattribute__(value, '__dict__')[name]
        require(type(value) is torch.Tensor and value.device.type == 'mps' and value.device.index in (None, 0)
                and value.dtype == getattr(torch, dtype) and tuple(value.shape) == shape
                and value.layout == torch.strided and value.is_contiguous()
                and tuple(value.stride()) == contiguous_stride(shape)
                and not value.is_conj() and not value.is_neg()
                and value.storage_offset() == offset and value.element_size() == 4, path)
        storage = value.untyped_storage()
        require(storage.nbytes() == size, path + ' full backing')
        token = int(storage._cdata)
        require(root not in role_tokens or role_tokens[root] == token, path + ' alias')
        require(token not in roots or roots[token] == root, path + ' distinct root')
        role_tokens[root] = token
        roots[token] = root
        tensor_objects.add(id(value))
    require(len(roots) == sum(row[2] == path for path, row in spec['tensors'].items()), 'root union')
    for value in simulation_tensors:
        require(type(value) is torch.Tensor, 'simulation source tensor')
        if value.device.type == 'mps':
            require(int(value.untyped_storage()._cdata) not in roots,
                    'query backing aliases a typed simulation source')
    require(sum(row[4] for path, row in spec['tensors'].items() if row[2] == path) == spec['owner_bytes'], 'owner bytes')
    return dict(cache_reference=cache, owner_bytes=spec['owner_bytes'], tensor_source_paths=tuple(spec['tensors']),
                tensor_object_upper=len(spec['tensors']), backing_upper=sum(row[2] == path for path, row in spec['tensors'].items()),
                disjoint_from_typed_simulation_sources=True,
                selector_retains_tuple_reference=True, selector_clone_bytes=0,
                numerical_values_read=False, native_work_added=False)


def geometry_distance_creation_rows(spec, model, batch, *, cache_miss, missing_poses=()):
    """Original allocation sites; bounds never come from observed buffer sizes."""
    rows = []
    if cache_miss:
        for path, (shape, dtype, root, offset, size) in spec['tensors'].items():
            if path != root:
                continue
            if path.startswith('program/'):
                role = 'constructor.sensors.geometry_distance_query.program.' + path[8:].replace('/', '.')
            elif path.startswith('fk/'):
                role = 'constructor.nested.geometry_distance_query.fk.' + path[3:].replace('/', '.')
            else:
                role = 'geometry_distance_query.mask'
            rows.append((role, size, (shape, dtype, 'mps:0')))
        if model.nbody:
            for field in ('body_treeid', 'body_mocapid'):
                rows.append(('constructor.nested.pending.geometry_distance_query.fk.only_aux_upload.' + field,
                             4 * model.nbody, ((model.nbody,), 'float32', 'mps:0')))
    for name, width in missing_poses:
        if batch > 1 and width < 9 and model.ngeom:
            shape = (batch, model.ngeom * width)
            rows.append(('geometry_distance_query.pose_fallback.' + name,
                         4 * math.prod(shape), (shape, 'float32', 'mps:0')))
    if spec['selections']['_analytic_sdf']:
        seeds = max(0, int(model.opt.sdf_initpoints))
        iterations = max(0, int(model.opt.sdf_iterations))
        count = 1 if seeds == 0 else ((seeds + 31) // 32) * (iterations + 2)
        # Reject the creation-table payload before materializing a large table.
        from .capacity import CapacityOverflow
        if count * 20 > (1 << 31) - 1:
            raise CapacityOverflow('geometry-distance stage control source exceeds int32 payload')
        rows.extend(('sdf.stage.control', 20, ((5,), 'int32', 'mps:0')) for _ in range(count))
    rows.extend((('geometry_distance_query.result', 40 * batch, ((batch, 10), 'float32', 'mps:0')),
                 ('geometry_distance_query.status', 4 * batch, ((batch,), 'int32', 'mps:0'))))
    return tuple(rows)


def geometry_distance_query_plan(provider, inputs, checked, sim, state, context):
    """Metadata-only admission before every original query device factory."""
    import torch
    import torch.utils.deterministic
    from .capacity import CapacityOverflow
    from .operation_ownership import OperationPlan
    from .operation_source_plans import SourcePlanIncomplete
    if (set(inputs) != {'geom1', 'geom2', 'cutoff', 'dynamics'} or
            set(checked) != {'phase'} or checked['phase'] != 'geometry_distance'):
        raise SourcePlanIncomplete('exact geometry-distance source phase required')
    if (provider._constructor_empty_fill_mode != (
            bool(torch.are_deterministic_algorithms_enabled()),
            bool(torch.utils.deterministic.fill_uninitialized_memory)) or
            torch.are_deterministic_algorithms_enabled()):
        raise SourcePlanIncomplete('geometry-distance deterministic source mode differs')
    if torch.version.git_version != '5811a8d7da873dd699ff6687092c225caffcf1bb':
        raise SourcePlanIncomplete('geometry-distance backend source differs')
    model, batch = sim._mjmodel, state.batch_size
    spec = geometry_distance_cache_spec(model, state._model, batch,
                                        inputs['geom1'], inputs['geom2'], inputs['cutoff'], sim.limits)
    key = (id(model), inputs['geom1'], inputs['geom2'], inputs['cutoff'])
    cached = vars(sim).get('_geometry_distance_query')
    if cached is not None:
        terms = validate_geometry_distance_cache(sim)
        check_geometry_distance_publication(sim, terms)
    cache_miss = cached is None or cached[0] != key
    missing = []
    if inputs['dynamics'] is not None:
        poses = inputs['dynamics']['poses']
        for name, width in (('geom_pos', 3), ('geom_pos_low', 3), ('geom_pos_tail', 3),
                            ('geom_quat', 4), ('geom_xmat', 9), ('geom_xmat_low', 9),
                            ('geom_xmat_tail', 9), ('geom_quat_low', 4), ('geom_quat_tail', 4)):
            value = poses.get(name)
            if value is None:
                if name in ('geom_pos', 'geom_quat'):
                    raise ValueError('missing ' + name)
                missing.append((name, width))
            elif (type(value) is not torch.Tensor or value.device.type != 'mps' or
                  value.dtype != torch.float32 or value.numel() != batch * model.ngeom * width or
                  not value.is_contiguous()):
                raise ValueError(name + ' must be contiguous float32 MPS geometry poses')
    seeds = max(0, int(model.opt.sdf_initpoints))
    iterations = max(0, int(model.opt.sdf_iterations))
    controls = ((1 if seeds == 0 else ((seeds + 31) // 32) * (iterations + 2))
                if spec['selections']['_analytic_sdf'] else 0)
    # Pinned backend data/encoded-argument attribution is reviewed separately.
    # All source-visible MPS factories are creation rows. The strided status
    # cast and precision copy retain conservative gather operand payloads.
    backend = (20 if cache_miss else 0) + (20 if inputs['dynamics'] is None and batch > 1 else 0)
    backend += 12 if batch > 1 else 0
    backend += 8 if inputs['dynamics'] is None else 0
    backend += 20 * sum(batch > 1 and width < 9 and model.ngeom > 0 for name, width in missing)
    backend += 8 * (1 + int(spec['selections']['_callbacks']) +
                    5 * int(spec['selections']['_callbacks'] and spec['selections']['_libccd']))
    estimate = ((spec['owner_bytes'] + 8 * model.nbody) if cache_miss else 0) + 20 * controls + 44 * batch + backend
    estimate += sum(4 * batch * model.ngeom * width for name, width in missing
                    if batch > 1 and width < 9 and model.ngeom)
    limit = sim.limits.memory_budget_bytes if sim.limits is not None else (1 << 30)
    if estimate > limit:
        raise CapacityOverflow('geometry-distance source work exceeds unchanged memory budget')
    if inputs['dynamics'] is None and state._precision._kernel is None:
        raise SourcePlanIncomplete('geometry-distance non-native retained reconcile needs source composition')
    rows = geometry_distance_creation_rows(spec, model, batch, cache_miss=cache_miss,
                                           missing_poses=tuple(missing))
    return OperationPlan(source_seal=provider.source_seal, operation='geometry_distance_query',
                         creations=tuple((r, n) for r, n, layout in rows),
                         creation_layouts=tuple(layout for r, n, layout in rows),
                         additional_bytes=sum(n for r, n, layout in rows) + backend,
                         reservation_device='mps:0', completion='query_final_sync',
                         transfers=((('geometry_distance_query.cache_miss' if cache_miss else 'geometry_distance_query.cache_hit'), 'resident'),
                                    ('geometry_distance_query.output', 'export')))


def _geometry_query_value(owner, path):
    value = owner
    for name in path.split('/'):
        value = value[name] if type(value) is dict else vars(value)[name]
    return value


def publish_geometry_distance_cache(scope, sim, *, cache_miss):
    """Publish only source-born cache backing roots, using weak receipts."""
    import weakref
    from .operation_ownership import TorchBackingAdapter
    terms = validate_geometry_distance_cache(sim)
    cache = terms['cache_reference']
    owner = cache[1]
    spec = geometry_distance_cache_spec(sim._mjmodel, sim.state._model, sim.batch_size,
                                        *cache[0][1:], sim.limits)
    roots = []
    bindings = []
    for path, row in spec['tensors'].items():
        if row[2] != path:
            continue
        value = _geometry_query_value(owner, path)
        if path.startswith('program/'):
            role = 'constructor.sensors.geometry_distance_query.program.' + path[8:].replace('/', '.')
        elif path.startswith('fk/'):
            role = 'constructor.nested.geometry_distance_query.fk.' + path[3:].replace('/', '.')
        else:
            role = 'geometry_distance_query.mask'
        if cache_miss:
            scope.verify_created(role, value)
        token, size, device = TorchBackingAdapter.observe(value, placeholder=True)
        roots.append(value)
        bindings.append((path, weakref.ref(value), token, size, device))
    if not cache_miss:
        check_geometry_distance_publication(sim, terms)
    scope.transfer('geometry_distance_query.cache_miss' if cache_miss else 'geometry_distance_query.cache_hit', tuple(roots))
    provider = scope._ledger._plan_source
    provider._original013_distance_query_publication = (
        provider.source_seal, cache[0], weakref.ref(owner), weakref.ref(owner.program),
        weakref.ref(owner.fk), weakref.ref(owner.program._completion), tuple(bindings))


def check_geometry_distance_publication(sim, terms):
    """Verify exact query/cache origins and their active ledger residency."""
    import weakref
    from .operation_ownership import TorchBackingAdapter
    from .operation_source_plans import SourcePlanIncomplete
    owner = terms['cache_reference'][1]
    ledger = vars(sim)['_original013_ownership']
    provider = ledger._plan_source
    publication = getattr(provider, '_original013_distance_query_publication', None)
    if (type(publication) is not tuple or len(publication) != 7 or
            publication[0] != provider.source_seal or publication[1] is not terms['cache_reference'][0] or
            any(type(reference) is not weakref.ReferenceType for reference in publication[2:6]) or
            publication[2]() is not owner or publication[3]() is not owner.program or
            publication[4]() is not owner.fk or publication[5]() is not owner.program._completion):
        raise SourcePlanIncomplete('geometry-distance cache lacks exact source publication')
    spec = geometry_distance_cache_spec(sim._mjmodel, sim.state._model, sim.batch_size,
                                        *terms['cache_reference'][0][1:], sim.limits)
    expected_paths = tuple(path for path, row in spec['tensors'].items() if row[2] == path)
    if (type(publication[6]) is not tuple or
            any(type(row) is not tuple or len(row) != 5 or type(row[1]) is not weakref.ReferenceType
                for row in publication[6]) or
            tuple(row[0] for row in publication[6]) != expected_paths):
        raise SourcePlanIncomplete('geometry-distance publication root source paths differ')
    for path, reference, token, size, device in publication[6]:
        value = _geometry_query_value(owner, path)
        if reference() is not value or TorchBackingAdapter.observe(value, placeholder=True) != (token, size, device):
            raise SourcePlanIncomplete('geometry-distance cache source birth binding changed')
        row = ledger._backings.get(token)
        if row is None or not row['resident'] or (row['bytes'], row['device']) != (size, device):
            raise SourcePlanIncomplete('geometry-distance cache source backing not resident')
