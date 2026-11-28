"""One staged source SDF search shared by simulation and geometry queries."""
from dataclasses import dataclass

@dataclass(frozen=True)
class StagedSdfKernels:
    seed_init: object
    phase_reset: object
    descent_prepare: object
    line_search: object
    publish_normal: object
    publish_contact: object
    finalize: object

    @classmethod
    def from_library(cls, library):
        return cls(library.contact_sdf_seed_init, library.contact_sdf_phase_reset, library.contact_sdf_descent_prepare, library.contact_sdf_line_search, library.contact_sdf_publish_normal, library.contact_sdf_publish_contact, library.contact_finalize_sdf)

def _sdf_resource_tensors(torch, hull, info):
    for value, dtype, name in ((hull, torch.float32, 'mesh_hull'), (info, torch.int32, 'mesh_hull_info')):
        if not isinstance(value, torch.Tensor) or value.dtype != dtype or value.device.type != 'mps' or (not value.is_contiguous()):
            raise ValueError(f'{name} must be contiguous typed MPS storage')
        if value.numel() >= 1 << 31:
            raise ValueError(f'{name} exceeds signed-int32 addressing')
    if hull.device != info.device:
        raise ValueError('SDF resource storage must share one device')
    return (int(hull.numel()), int(info.numel()))

def make_sdf_resource_dims(torch, hull, info, *, _original013_created=None, _original013_role=None):
    """Own explicit allocation extents beside immutable geometry buffers."""
    hull_words, info_words = _sdf_resource_tensors(torch, hull, info)
    dims = torch.tensor([hull_words, info_words], dtype=torch.int32, device=hull.device)
    if _original013_created is not None:
        _original013_created(_original013_role, dims)
    return (dims, (hull, info, dims, hull_words, info_words))

def _validate_sdf_resource_binding(torch, geometry, owner):
    hull, info = (geometry['mesh_hull'], geometry['mesh_hull_info'])
    hull_words, info_words = _sdf_resource_tensors(torch, hull, info)
    dims = geometry['sdf_resource_dims']
    if not isinstance(owner, tuple) or len(owner) != 5 or owner[0] is not hull or (owner[1] is not info) or (owner[2] is not dims) or (owner[3] != hull_words) or (owner[4] != info_words):
        raise ValueError('SDF resource extents belong to different storage')
    if not isinstance(dims, torch.Tensor) or dims.dtype != torch.int32 or dims.device != hull.device or (tuple(dims.shape) != (2,)) or (not dims.is_contiguous()):
        raise ValueError('SDF resource extents must be contiguous MPS int32[2]')

def dispatch_staged_sdf(kernels, torch, poses, geometry, pair_dims, logical_map, w, stage_dims, *, batch_size, npairs, seed_count, seed_tile, max_iterations, resource_owner, _original013_created=None):
    """Publish complete source-ordered minima using bounded per-seed scratch.

  Caller owns all persistent buffers and admitted geometry. The logical map
  and pair header carry GPU world selection; no host readback determines a
  numerical branch. Each dispatch retains the production search order.
  """
    _validate_sdf_resource_binding(torch, geometry, resource_owner)
    b = batch_size
    seed_capacity = seed_tile
    seed_starts = range(0, seed_count, seed_tile) if seed_count else (0,)
    for seed_start in seed_starts:
        tile_count = min(seed_tile, max(0, seed_count - seed_start))
        thread_count = b * npairs * max(tile_count, 1)

        def set_sdf_stage(mode, step):
            control = torch.tensor([tile_count, seed_start, seed_capacity, mode, step], dtype=torch.int32, device=stage_dims.device)
            if _original013_created is not None:
                _original013_created('sdf.stage.control', control)
            stage_dims.copy_(control)
        if tile_count == 0:
            set_sdf_stage(0, 0)
            kernels.finalize(geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, w['contact_sdf_seed_records'], w['contact_sdf_seed_valid'], w['contact_pair_count'], w['contact_pair_records'], stage_dims, threads=(b * npairs,), group_size=(1,))
            continue
        set_sdf_stage(2, 0)
        kernels.seed_init(poses['geom_pos'], poses['geom_quat'], geometry['geom_size'], geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, geometry['mesh_hull'], geometry['mesh_hull_info'], w['contact_sdf_seed_valid'], w['contact_sdf_seed_state'], w['contact_sdf_seed_ctrl'], stage_dims, poses['geom_pos_low'], poses['geom_pos_tail'], poses['geom_quat_low'], poses['geom_quat_tail'], poses['geom_xmat'], poses['geom_xmat_low'], poses['geom_xmat_tail'], geometry['sdf_resource_dims'], threads=(thread_count,), group_size=(1,))
        for step in range(max_iterations):
            set_sdf_stage(2, step)
            kernels.descent_prepare(poses['geom_pos'], poses['geom_quat'], geometry['geom_size'], geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, geometry['mesh_hull'], geometry['mesh_hull_info'], w['contact_sdf_seed_valid'], w['contact_sdf_seed_state'], w['contact_sdf_seed_ctrl'], stage_dims, geometry['sdf_resource_dims'], threads=(thread_count,), group_size=(1,))
            kernels.line_search(poses['geom_pos'], poses['geom_quat'], geometry['geom_size'], geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, geometry['mesh_hull'], geometry['mesh_hull_info'], w['contact_sdf_seed_valid'], w['contact_sdf_seed_state'], w['contact_sdf_seed_ctrl'], stage_dims, geometry['sdf_resource_dims'], threads=(thread_count,), group_size=(1,))
        set_sdf_stage(0, 0)
        kernels.phase_reset(poses['geom_pos'], poses['geom_quat'], geometry['geom_size'], geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, w['contact_sdf_seed_valid'], w['contact_sdf_seed_state'], w['contact_sdf_seed_ctrl'], stage_dims, threads=(thread_count,), group_size=(1,))
        kernels.descent_prepare(poses['geom_pos'], poses['geom_quat'], geometry['geom_size'], geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, geometry['mesh_hull'], geometry['mesh_hull_info'], w['contact_sdf_seed_valid'], w['contact_sdf_seed_state'], w['contact_sdf_seed_ctrl'], stage_dims, geometry['sdf_resource_dims'], threads=(thread_count,), group_size=(1,))
        kernels.line_search(poses['geom_pos'], poses['geom_quat'], geometry['geom_size'], geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, geometry['mesh_hull'], geometry['mesh_hull_info'], w['contact_sdf_seed_valid'], w['contact_sdf_seed_state'], w['contact_sdf_seed_ctrl'], stage_dims, geometry['sdf_resource_dims'], threads=(thread_count,), group_size=(1,))
        kernels.publish_normal(poses['geom_pos'], poses['geom_quat'], geometry['geom_size'], geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, geometry['mesh_hull'], geometry['mesh_hull_info'], w['contact_sdf_seed_valid'], w['contact_sdf_seed_state'], stage_dims, geometry['sdf_resource_dims'], threads=(thread_count,), group_size=(1,))
        kernels.publish_contact(poses['geom_pos'], poses['geom_quat'], geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, w['contact_sdf_seed_records'], w['contact_sdf_seed_valid'], w['contact_sdf_seed_state'], stage_dims, poses['geom_pos_low'], poses['geom_pos_tail'], poses['geom_xmat'], poses['geom_xmat_low'], poses['geom_xmat_tail'], threads=(thread_count,), group_size=(1,))
        kernels.finalize(geometry['geom_type'], geometry['pair_geoms'], pair_dims, logical_map, w['contact_sdf_seed_records'], w['contact_sdf_seed_valid'], w['contact_pair_count'], w['contact_pair_records'], stage_dims, threads=(b * npairs,), group_size=(1,))
