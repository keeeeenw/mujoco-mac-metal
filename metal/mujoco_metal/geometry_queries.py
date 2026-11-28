"""Native distance queries over complete compiled collision operands.

Each source-ordered body/geom pair owns its CCD workspace. A separate reduction
publishes sensor outputs, so query ordering cannot alias scratch or omit assets
which physical collision masks exclude.
"""
from pathlib import Path
from functools import lru_cache
import mujoco
import numpy as np

def lower_geometry_queries(model, batch_size=1, limits=None, *, query_pairs=None, cutoff=None):
    from mujoco_metal.capacity import CapacityLimits, CapacityOverflow
    from mujoco_metal.sensors import _sensor_geoms
    from mujoco_metal.coupled_constraints import lower_collision_geometry
    from mujoco_metal.common_ccd_bridge import production_upload_sizes, uses_pinned_mjc_convex
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError('geometry-query batch size must be a positive integer')
    if not isinstance(model, mujoco.MjModel):
        raise TypeError('geometry queries require a compiled MuJoCo model')
    direct = query_pairs is not None
    if direct:
        raw = np.asarray(query_pairs)
        if raw.ndim != 2 or raw.shape[1] != 2 or raw.dtype.kind not in 'iu' or (not len(raw)):
            raise ValueError('query_pairs must be a nonempty integer[N,2] array')
        if np.any(raw < 0) or np.any(raw >= model.ngeom):
            raise ValueError('query_pairs must identify compiled geoms')
        bounds = np.asarray(cutoff, dtype=np.float64)
        if bounds.ndim == 0:
            bounds = np.full(len(raw), bounds, dtype=np.float64)
        if bounds.shape != (len(raw),) or not np.all(np.isfinite(bounds)) or np.any(np.abs(bounds) > np.finfo(np.float32).max):
            raise ValueError('cutoff must be finite float32-representable scalar or [N]')
        pairs = [(k, int(a), int(b)) for k, (a, b) in enumerate(raw)]
        nsensor = len(pairs)
        nsensordata = 0
        spans = np.column_stack((np.arange(nsensor, dtype=np.int32), np.ones(nsensor, np.int32)))
    else:
        if cutoff is not None:
            raise ValueError('cutoff requires explicit query_pairs')
        kinds = {int(getattr(mujoco.mjtSensor, 'mjSENS_' + name)) for name in ('GEOMDIST', 'GEOMNORMAL', 'GEOMFROMTO')}
        pairs = []
        bounds = []
        nsensor = model.nsensor
        nsensordata = model.nsensordata
        spans = np.zeros((nsensor, 2), np.int32)
        for sensor in range(nsensor):
            if int(model.sensor_type[sensor]) not in kinds:
                continue
            start = len(pairs)
            for a in _sensor_geoms(model, model.sensor_objtype[sensor], model.sensor_objid[sensor]):
                for b in _sensor_geoms(model, model.sensor_reftype[sensor], model.sensor_refid[sensor]):
                    pairs.append((sensor, a, b))
                    bounds.append(float(model.sensor_cutoff[sensor]))
            spans[sensor] = (start, len(pairs) - start)
    count = len(pairs)
    if batch_size * count * 10 >= 1 << 31:
        raise CapacityOverflow('geometry-query result storage exceeds int32 addressing')
    scene = lower_collision_geometry(model, [(a, b) for _, a, b in pairs], limits=limits)
    common_sizes = production_upload_sizes(model, scene.mesh_hull, scene.mesh_hull_info, batch_size, count)
    common_bytes = 4 * sum(common_sizes.values())
    terrain = any((int(model.geom_type[a]) == 1 or int(model.geom_type[b]) == 1 for _, a, b in pairs))
    sdf = any((int(model.geom_type[a]) == 8 or int(model.geom_type[b]) == 8 for _, a, b in pairs))
    analytic_sdf = any((8 in (int(model.geom_type[a]), int(model.geom_type[b])) and min(int(model.geom_type[a]), int(model.geom_type[b])) >= 2 and (7 not in (int(model.geom_type[a]), int(model.geom_type[b]))) for _, a, b in pairs))
    seed_tile = 32 if analytic_sdf else 0
    if batch_size * count * max(50 * 37, seed_tile * 159) >= 1 << 31:
        raise CapacityOverflow('geometry-query SDF workspace exceeds int32 addressing')
    callbacks = sdf or terrain or (bool(int(model.opt.disableflags) & 131072) and any((uses_pinned_mjc_convex(int(model.geom_type[a]), int(model.geom_type[b])) for _, a, b in pairs)))
    workspace_sizes = {**common_sizes, 'pairs': 3 * count, 'cutoff': count, 'spans': 2 * nsensor, 'types': model.ngeom, 'dims': 6, 'results': batch_size * count * 10, 'zeros': batch_size * max(model.ngeom, 1) * 9}
    if callbacks:
        workspace_sizes.update(terrain_dims=12 + 51 * count + batch_size, terrain_geoms=2 * count, terrain_margins=2 * count, terrain_margin_source=3 * count, terrain_sizes=3 * model.ngeom, terrain_bounds=model.ngeom, terrain_map=batch_size * count, terrain_status=batch_size, terrain_matrices=27 * batch_size * model.ngeom)
    if sdf:
        slots = batch_size * count * seed_tile
        workspace_sizes.update(contact_pair_count=max(batch_size * count, 1), contact_pair_records=max(batch_size * count * 50 * 37, 1), contact_pair_scratch=max(batch_size * count * 50 * 12, 1), contact_sdf_seed_records=max(slots * 37, 1), contact_sdf_seed_valid=max(slots, 1), contact_sdf_seed_state=max(slots * 159, 1), contact_sdf_seed_ctrl=max(slots, 1), sdf_stage_dims=5, sdf_resource_dims=2)
    from mujoco_metal.capacity import _check_i32_elements
    for name, elements in workspace_sizes.items():
        _check_i32_elements('geometry_query.' + name, elements)
    bytes_total = 4 * sum(workspace_sizes.values())
    budget = CapacityLimits().memory_budget_bytes if limits is None else limits.memory_budget_bytes
    if bytes_total > budget:
        raise CapacityOverflow(f'geometry-query workspace {bytes_total} bytes exceeds budget {budget}')
    return {'scene': scene, 'pairs': np.asarray(pairs, np.int32).reshape(-1, 3), 'cutoff': np.asarray(bounds, np.float32), 'spans': spans, 'nsensor': nsensor, 'nsensordata': nsensordata, 'direct': direct, 'common_bytes': common_bytes, 'bytes_total': bytes_total, 'terrain': terrain, 'callbacks': callbacks, 'sdf': sdf, 'analytic_sdf': analytic_sdf, 'seed_tile': seed_tile, 'workspace_sizes': workspace_sizes}

@lru_cache(maxsize=2)
def _library(libccd):
    import torch
    from mujoco_metal.source_identity import compile_metal_shader
    root = Path(__file__).parent / 'shaders'
    source = f'#define COMMON_CCD_USE_LIBCCD {int(libccd)}\n'
    for name in ('collision_primitives', 'common_ccd_core', 'common_native_ccd_support', 'convex_narrowphase', 'plugin_sdf', 'sdf_narrowphase', 'libccd_mpr', 'common_ccd_production', 'geometry_queries'):
        source += '\n' + (root / (name + '.metal')).read_text()
    return compile_metal_shader(source, torch)

@lru_cache(maxsize=2)
def _sdf_library(libccd):
    import torch
    from mujoco_metal.coupled_constraints import _coupled_shader_source
    from mujoco_metal.source_identity import compile_metal_shader
    return compile_metal_shader(_coupled_shader_source(libccd=libccd), torch)

class GeometryQueryProgram:

    def __init__(self, model, batch_size, limits=None, *, query_pairs=None, cutoff=None, _original013_created=None, _original013_owner='_geometry_queries'):

        def _original013_create(field, tensor):
            if _original013_created is not None:
                _original013_created('constructor.sensors.' + _original013_owner + '.' + field, tensor)
            return tensor
        desc = lower_geometry_queries(model, batch_size, limits, query_pairs=query_pairs, cutoff=cutoff)
        from mujoco_metal.common_ccd_bridge import append_production_workspace
        scene = desc['scene']
        count = len(desc['pairs'])
        hull, info, _ = append_production_workspace(model, scene.mesh_hull, scene.mesh_hull_info, batch_size, count)
        if hull.nbytes + info.nbytes != desc['common_bytes']:
            raise RuntimeError('geometry-query preflight and actual allocation disagree')
        import torch
        if not torch.backends.mps.is_available() or not hasattr(torch.mps, 'compile_shader'):
            raise RuntimeError('geometry queries require native MPS compile_shader')
        self.workspace_sizes = desc['workspace_sizes']
        self._completion = torch.mps.Event()
        self._torch = torch
        self.model = model
        self.batch_size = batch_size
        self.count = count
        tensor = lambda a: torch.tensor(np.asarray(a), device='mps')
        self.hull = _original013_create('hull', tensor(hull))
        self.info = _original013_create('info', tensor(info))
        self.pairs = _original013_create('pairs', tensor(desc['pairs']))
        self.cutoff = _original013_create('cutoff', tensor(desc['cutoff']))
        self.spans = _original013_create('spans', tensor(desc['spans']))
        self.types = _original013_create('types', tensor(np.asarray(model.geom_type, np.int32)))
        flags = int(model.opt.disableflags)
        if desc['direct']:
            flags &= ~int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        self.dims = _original013_create('dims', tensor(np.asarray([batch_size, count, model.ngeom, desc['nsensor'], desc['nsensordata'], flags], np.int32)))
        self.results = _original013_create('results', torch.zeros((batch_size, count, 10), dtype=torch.float32, device='mps'))
        self.zeros = _original013_create('zeros', torch.zeros((batch_size, max(model.ngeom, 1), 9), dtype=torch.float32, device='mps'))
        self._sdf = desc['sdf']
        self._analytic_sdf = desc['analytic_sdf']
        self._seed_tile = desc['seed_tile']
        self._terrain = desc['terrain']
        self._callbacks = desc['callbacks']
        if self._callbacks:
            from mujoco_metal.coupled_constraints import _pack_contact_dims_offsets
            flags = int(model.opt.disableflags)
            packed = _pack_contact_dims_offsets([model.nv, count, 50 * count, batch_size, 0, int(model.opt.cone), model.ngeom, 0, int(bool(flags & 1 << 19)), 1], np.arange(count + 1, dtype=np.int32) * 50, np.zeros(50 * count, np.int32))
            ptr = 10 + count + 1 + 50 * count
            packed = np.concatenate([packed[:ptr], np.asarray([ptr + 1], np.int32), np.ones(batch_size, np.int32)])
            self._terrain_dims = _original013_create('_terrain_dims', tensor(packed))
            canonical = desc['pairs'][:, 1:].copy()
            for row in canonical:
                if int(model.geom_type[row[0]]) > int(model.geom_type[row[1]]):
                    row[0], row[1] = (row[1], row[0])
            self._terrain_geoms = _original013_create('_terrain_geoms', tensor(canonical.reshape(-1)))
            self._terrain_margins = _original013_create('_terrain_margins', tensor(np.stack([desc['cutoff'], np.zeros(count, np.float32)], 1).reshape(-1)))
            from mujoco_metal.coupled_constraints import _source_float_words
            self._terrain_margin_source = _original013_create('_terrain_margin_source', tensor(_source_float_words(desc['cutoff'])))
            self._terrain_sizes = _original013_create('_terrain_sizes', tensor(np.asarray(model.geom_size, np.float32).reshape(-1)))
            self._terrain_bounds = _original013_create('_terrain_bounds', tensor(np.asarray(model.geom_rbound, np.float32).reshape(-1)))
            self._terrain_map = _original013_create('_terrain_map', torch.zeros(batch_size * count, dtype=torch.int32, device='mps'))
            self._terrain_status = _original013_create('_terrain_status', torch.zeros(batch_size, dtype=torch.int32, device='mps'))
            self._terrain_matrices = _original013_create('_terrain_matrices', torch.zeros((3, batch_size, model.ngeom, 9), dtype=torch.float32, device='mps'))
        if self._sdf:
            self._sdf_count = max(0, int(model.opt.sdf_initpoints))
            self._sdf_iterations = int(model.opt.sdf_iterations)

            def empty(count, dtype=torch.float32):
                return torch.zeros(max(count, 1), dtype=dtype, device='mps')
            slots = batch_size * count * self._seed_tile
            self._sdf_workspace = {'contact_pair_count': _original013_create('_sdf_workspace.contact_pair_count', empty(batch_size * count, torch.int32)), 'contact_pair_records': _original013_create('_sdf_workspace.contact_pair_records', empty(batch_size * count * 50 * 37)), 'contact_pair_scratch': _original013_create('_sdf_workspace.contact_pair_scratch', empty(batch_size * count * 50 * 12)), 'contact_sdf_seed_records': _original013_create('_sdf_workspace.contact_sdf_seed_records', empty(slots * 37)), 'contact_sdf_seed_valid': _original013_create('_sdf_workspace.contact_sdf_seed_valid', empty(slots, torch.int32)), 'contact_sdf_seed_state': _original013_create('_sdf_workspace.contact_sdf_seed_state', empty(slots * 159)), 'contact_sdf_seed_ctrl': _original013_create('_sdf_workspace.contact_sdf_seed_ctrl', empty(slots, torch.int32))}
            self._sdf_stage_dims = _original013_create('_sdf_stage_dims', empty(5, torch.int32))
            from mujoco_metal.sdf_dispatch import make_sdf_resource_dims
            self._sdf_resource_dims, self._sdf_resource_owner = make_sdf_resource_dims(torch, self.hull, self.info, _original013_created=_original013_created, _original013_role='constructor.sensors.' + _original013_owner + '._sdf_resource_dims')
        self._libccd = bool(int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD))

    def validate_resource_binding(self):
        if self._sdf:
            from mujoco_metal.sdf_dispatch import _validate_sdf_resource_binding
            _validate_sdf_resource_binding(self._torch, {'mesh_hull': self.hull, 'mesh_hull_info': self.info, 'sdf_resource_dims': self._sdf_resource_dims}, self._sdf_resource_owner)

    @property
    def unsupported_query_pairs(self):
        """Source-empty pairs as ``(pair, sensor, geom1, geom2)`` tuples.

        This reads only compiled integer query configuration, never poses or
        physical results. An empty distance/status result does not by itself
        distinguish this unsupported source callback from a supported miss.
        """
        if not (self._terrain and self._sdf):
            return ()
        types = self.types.detach().cpu().tolist()
        pairs = self.pairs.detach().cpu().tolist()
        return tuple((index, int(sensor), int(a), int(b))
                     for index, (sensor, a, b) in enumerate(pairs)
                     if sorted((types[a], types[b])) == [1, 8])

    def _warn_unsupported_queries(self, stage_mask):
        """Deliver source diagnostics before query kernels write results.

        The bounded HOST copies contain existing integer configuration and
        stage/sensor/world predicates only. Programs without both terrain and SDF take no
        diagnostic copy. There is no HOST geometry or plugin evaluation.
        A registered MuJoCo warning callback receives each source-active
        warning; otherwise Python RuntimeWarning filters apply. Exceptions
        propagate, so callers can treat unsupported queries as errors.
        """
        pairs = self.unsupported_query_pairs
        if not pairs:
            return
        import warnings
        dims = self.dims.detach().cpu().tolist()
        batch, count, ngeom, nsensor, _, flags = dims
        width = max(nsensor, 1)
        expected = 1 + batch * width + batch
        if (batch != self.batch_size or count != self.count or
                ngeom != self.model.ngeom or nsensor < 0 or
                stage_mask.device.type != 'mps' or
                stage_mask.dtype != self._torch.int32 or
                tuple(stage_mask.shape) != (expected,) or
                not stage_mask.is_contiguous()):
            raise ValueError('unsupported-query diagnostic predicates differ from query layout')
        if flags & int(mujoco.mjtDisableBit.mjDSBL_SENSOR):
            return
        mask = stage_mask.detach().cpu().tolist()
        if not mask[0] & (1 << int(mujoco.mjtStage.mjSTAGE_POS)):
            return
        message = 'HField vs SDF collision not yet supported!'
        for world in range(batch):
            if not mask[1 + batch * width + world]:
                continue
            for _, sensor, _, _ in pairs:
                if not mask[1 + world * width + sensor]:
                    continue
                callback = mujoco.get_mju_user_warning()
                if callback is None:
                    warnings.warn(message, RuntimeWarning, stacklevel=3)
                else:
                    callback(message)

    def run(self, poses, metadata, stage_mask, out, *, _original013_created=None):
        if not self.count:
            return out
        self.validate_resource_binding()
        t = self._torch
        b = self.batch_size
        ng = self.model.ngeom
        has_matrix = int(poses.get('geom_xmat') is not None)
        args = []
        for name, width in (('geom_pos', 3), ('geom_pos_low', 3), ('geom_pos_tail', 3), ('geom_quat', 4), ('geom_xmat', 9), ('geom_xmat_low', 9), ('geom_xmat_tail', 9), ('geom_quat_low', 4), ('geom_quat_tail', 4)):
            value = poses.get(name)
            if value is None:
                if name in ('geom_pos', 'geom_quat'):
                    raise ValueError(f'missing {name}')
                value = self.zeros.reshape(b, max(ng, 1) * 9)[:, :ng * width].contiguous()
                if _original013_created is not None and b > 1 and width < 9 and ng:
                    _original013_created('geometry_distance_query.pose_fallback.' + name, value)
            if not isinstance(value, t.Tensor) or value.device.type != 'mps' or value.dtype != t.float32 or (value.numel() != b * ng * width) or (not value.is_contiguous()):
                raise ValueError(f'{name} must be contiguous float32 MPS geometry poses')
            args.append(value.reshape(-1))
        self._warn_unsupported_queries(stage_mask)
        library = _library(self._libccd)
        library.geometry_query_pairs(*args[:7], self.types, self.pairs.reshape(-1), self.cutoff, self.hull, self.info, self.results.reshape(-1), stage_mask, self.dims, has_matrix, threads=(b * self.count,), group_size=(1,))
        if self._callbacks:
            self._terrain_status.zero_()
            library.geometry_query_prepare_terrain(args[3], args[4], args[5], args[6], self._terrain_matrices.reshape(-1), self._terrain_map, self.pairs.reshape(-1), stage_mask, self.dims, has_matrix, threads=(max(b * ng, b * self.count),), group_size=(1,))
            candidate_args = (args[0], args[3], args[1], args[2], *[self._terrain_matrices[i].reshape(-1) for i in range(3)], self._terrain_sizes, self.types, self._terrain_bounds, self._terrain_geoms, self._terrain_margins, self._terrain_dims, self._terrain_map, self.hull, self.info, self._terrain_status)
            if self._terrain:
                library.common_ccd_hfield_mesh_candidates(*candidate_args, self._terrain_margin_source, threads=(b * self.count,), group_size=(1,))
                t.mps.synchronize()
            if self._libccd:
                for phase in range(5):
                    library.common_ccd_rigid_convex_candidates(*candidate_args[:9], *candidate_args[10:], phase, self._terrain_margin_source, threads=(b * self.count,), group_size=(1,))
            library.geometry_query_finish_terrain(self.types, self.pairs.reshape(-1), self.cutoff, self.hull, self.info, self.results.reshape(-1), stage_mask, self.dims, threads=(b * self.count,), group_size=(1,))
            if self._sdf:
                self._completion.record()
                self._completion.wait()
                from mujoco_metal.sdf_dispatch import dispatch_staged_sdf, StagedSdfKernels
                sdf_library = _sdf_library(self._libccd)
                geometry = {'geom_size': self._terrain_sizes, 'geom_type': self.types, 'pair_geoms': self._terrain_geoms, 'mesh_hull': self.hull, 'mesh_hull_info': self.info, 'sdf_resource_dims': self._sdf_resource_dims}
                prepared = dict(zip(('geom_pos', 'geom_pos_low', 'geom_pos_tail', 'geom_quat', 'geom_xmat', 'geom_xmat_low', 'geom_xmat_tail', 'geom_quat_low', 'geom_quat_tail'), args))
                for i, name in enumerate(('geom_xmat', 'geom_xmat_low', 'geom_xmat_tail')):
                    prepared[name] = self._terrain_matrices[i].reshape(-1)
                self._sdf_workspace['contact_pair_count'].zero_()
                self._completion.record()
                self._completion.wait()
                if self._analytic_sdf:
                    dispatch_staged_sdf(StagedSdfKernels.from_library(sdf_library), t, prepared, geometry, self._terrain_dims, self._terrain_map, self._sdf_workspace, self._sdf_stage_dims, batch_size=b, npairs=self.count, seed_count=self._sdf_count, seed_tile=self._seed_tile, max_iterations=self._sdf_iterations, resource_owner=self._sdf_resource_owner, _original013_created=_original013_created)
                sdf_library.contact_produce_mesh_sdf(args[0], args[3], self._terrain_sizes, self.types, self._terrain_geoms, self._terrain_dims, self._terrain_map, self.hull, self.info, self._sdf_workspace['contact_pair_count'], self._sdf_workspace['contact_pair_records'], self._sdf_workspace['contact_pair_scratch'], args[1], args[2], *[self._terrain_matrices[i].reshape(-1) for i in range(3)], self._sdf_resource_dims, threads=(b * self.count,), group_size=(1,))
                self._completion.record()
                self._completion.synchronize()
                library.geometry_query_finish_sdf(self.types, self.pairs.reshape(-1), self.cutoff, self._sdf_workspace['contact_pair_count'], self._sdf_workspace['contact_pair_records'], self.results.reshape(-1), stage_mask, self.dims, threads=(b * self.count,), group_size=(1,))
        if metadata is not None:
            library.geometry_query_reduce(self.results.reshape(-1), self.spans.reshape(-1), metadata, out.reshape(-1), stage_mask, self.dims, threads=(b * max(self.model.nsensor, 1),), group_size=(1,))
        self._completion.record()
        self._completion.wait()
        return self.results if metadata is None else out

def lower_geometry_distance(model, batch_size, geom1, geom2, distmax, *, limits=None, descriptor=None):
    """Host-only admission for an independent public distance query."""
    from numbers import Integral, Real
    from mujoco_metal.capacity import CapacityLimits, CapacityOverflow, _check_i32_elements
    from mujoco_metal.model import load_model
    from mujoco_metal.metal_kinematics import kinematics_workspace_sizes
    for name, geom in (('geom1', geom1), ('geom2', geom2)):
        if isinstance(geom, (bool, np.bool_)) or not isinstance(geom, Integral) or (not 0 <= geom < model.ngeom):
            raise ValueError(f'{name} must identify a compiled geom')
    if isinstance(distmax, (bool, np.bool_)) or not isinstance(distmax, Real):
        raise ValueError('distmax must be a finite float32-representable scalar')
    desc = lower_geometry_queries(model, batch_size, limits, query_pairs=np.asarray([[geom1, geom2]], np.int32), cutoff=distmax)
    descriptor = load_model(model) if descriptor is None else descriptor
    sizes = {**desc['workspace_sizes'], **{'fk.' + name: words for name, words in kinematics_workspace_sizes(descriptor, batch_size).items()}, 'stage_mask': 1 + 2 * batch_size}
    sizes['owned_result'] = 11 * batch_size
    for name, words in sizes.items():
        _check_i32_elements('geometry_distance.' + name, words)
    required = 4 * sum(sizes.values())
    budget = (CapacityLimits() if limits is None else limits).memory_budget_bytes
    if required > budget:
        raise CapacityOverflow(f'geometry-distance workspace {required} bytes exceeds budget {budget}')
    return {'bytes_total': required, 'workspace_sizes': sizes, 'descriptor': descriptor, 'pairs': np.asarray([[geom1, geom2]], np.int32), 'cutoff': float(np.float32(distmax))}

class GeometryDistanceQuery:
    """Independent source CCD/FK owners: queries never overwrite stepping stages."""

    def __init__(self, model, batch_size, geom1, geom2, distmax, *, limits=None, descriptor=None, _original013_created=None):
        desc = lower_geometry_distance(model, batch_size, geom1, geom2, distmax, limits=limits, descriptor=descriptor)
        from mujoco_metal.metal_kinematics import MetalKinematics
        self.model = model
        self.batch_size = batch_size
        self.workspace_sizes = desc['workspace_sizes']
        self.program = GeometryQueryProgram(model, batch_size, limits, query_pairs=desc['pairs'], cutoff=desc['cutoff'], _original013_created=_original013_created, _original013_owner='geometry_distance_query.program')
        self.fk = MetalKinematics(desc['descriptor'], batch_size, _original013_created=_original013_created, _original013_owner='geometry_distance_query.fk')
        self.mask = self.program._torch.ones(1 + 2 * batch_size, dtype=self.program._torch.int32, device='mps')
        if _original013_created is not None:
            _original013_created('geometry_distance_query.mask', self.mask)
        self.mask[0] = 2

    def run(self, sim, dynamics=None, *, _original013_created=None):
        self.program.validate_resource_binding()
        if dynamics is None:
            state = sim.state
            words = sim._position_words_for(state._qpos)
            poses = self.fk.run_device(state._qpos, state._mpos if state._model.nmocap else None, state._mquat if state._model.nmocap else None, qpos_words=words)
        else:
            poses = dynamics['poses']
        self.program.results.zero_()
        result = self.program.run(poses, None, self.mask, None, _original013_created=_original013_created)[:, 0].clone()
        if _original013_created is not None:
            _original013_created('geometry_distance_query.result', result)
        status = result[:, 0].to(self.program._torch.int32)
        if _original013_created is not None:
            _original013_created('geometry_distance_query.status', status)
        return {'status': status, 'distance': result[:, 1], 'distance_low': result[:, 2], 'distance_tail': result[:, 3], 'fromto': result[:, 4:10]}
