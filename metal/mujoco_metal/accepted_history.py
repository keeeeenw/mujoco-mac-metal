"""Uninstalled history component. No simulation package imports or physics.

Shared/world/packed roles are explicit for current native returns. Existing
None and optional-schema behavior is retained pending the full
integration contract. History context epochs are descriptive and invalid for
execution; live producer tokens remain untouched. This component is not
eligible for package installation.
"""
from mujoco_metal.operation_ownership import created as _original013_created
from dataclasses import fields, is_dataclass, replace
import numpy as np
import torch
ROOT_WORLD = frozenset('qacc qacc_low qfrc_constraint status solver_diagnostics\nsolver_history dof_island row_island midpoint_blocked_body midpoint_blocked_tree\nW W_regularized R ar ar_low rhs lambda lo hi J contact_mask contact_distance\ncontact_velocity contact_reference contact_impedance contact_force contact_normal\ncontact_tangent1 contact_tangent2 contact_position contact_force_rows\ncontact_solver_rows contact_wrench contact_jacobian joint_force mass_matrix\nmass_matrix_low active row_impedance mass_blocks mass_blocks_low\ntendon_armature_blocks flex_contact_row_force'.split())
ROOT_SHARED = frozenset(('contact_friction', 'contact_condim', 'jacobian_layout', 'jacobian_pattern', 'mass_block_layout'))
ROOT_NESTED = frozenset(('position_context', 'exact_impedance', 'flex_contact_result', 'flex_contact_rows'))
FLEX_SHARED = frozenset('canonical_row_offset condim cone contact_ordinal elem1 elem2 feature1 feature2\nflex1 flex2 friction gap geom kind margin nodes1 nodes2 row_span row_start\nslot_id solimp solref vert1 vert2'.split())
FLEX_WORLD = frozenset('R active active_tree_link_overflow active_tree_links aref barycentric1\nbarycentric2 ccd_trace dist frame geom_point_spatial_jacobian gjk_trace hi\njacobian_weights1 jacobian_weights2 lo narrowphase_status normal pos\nposition_context raw_active relative_spatial_jacobian row_active row_cone\nrow_friction row_local row_owner side1_spatial_jacobian side2_spatial_jacobian\nsurface_velocity workspace_J'.split())
FLEX_ROW_WORLD = frozenset(('R', 'aref', 'lo', 'hi', 'active', 'position_context', 'row_owner', 'row_local', 'row_cone', 'row_friction', 'surface_velocity', 'workspace_J'))
FLEX_ROW_SHARED = frozenset(('row_start', 'row_span', 'canonical_row_offset'))

def clone_owned(value, *, _r013=None):
    if isinstance(value, np.ndarray) and value.dtype.kind in 'biufc':
        result = value.copy(order='K')
        if not value.flags.writeable:
            result.flags.writeable = False
        return result
    if isinstance(value, torch.Tensor):
        return value.detach().clone() if _r013 is None else _original013_created(_r013, 'history_tensor_result_may_alias', value.detach().clone())
    if isinstance(value, dict):
        return {k: clone_owned(v, _r013=_r013) for (k, v) in value.items()}
    if is_dataclass(value) and (not isinstance(value, type)):
        return replace(value, **{f.name: clone_owned(getattr(value, f.name), _r013=_r013) for f in fields(value) if f.init})
    if isinstance(value, (tuple, list)):
        return type(value)((clone_owned(v, _r013=_r013) for v in value))
    return value

def field_role(path):
    if len(path) == 1:
        name = path[0]
        if name in ROOT_WORLD:
            return 'world'
        if name in ROOT_SHARED:
            return 'shared'
        if name == 'J_packed':
            return 'packed'
        if name in ROOT_NESTED:
            return 'nested'
    elif len(path) == 2:
        (parent, name) = path
        if parent == 'position_context':
            if name in ('position_context', 'surface_velocity', 'extra_aref'):
                return 'world'
            if name in ('_owner', '_epoch', '_eq_jdot_inputs_valid'):
                return 'shared'
        elif parent == 'exact_impedance':
            if name in ('R', 'diagonal', 'diagA', 'contact_mu', 'mass_status', 'status'):
                return 'world'
        elif parent == 'flex_contact_result':
            if name in ('packed_source_jacobian', 'jacobian_packed'):
                return 'packed'
            if name in FLEX_SHARED:
                return 'shared'
            if name in FLEX_WORLD:
                return 'world'
        elif parent == 'flex_contact_rows':
            if name in FLEX_ROW_SHARED:
                return 'shared'
            if name in FLEX_ROW_WORLD:
                return 'world'
            if name == 'jacobian_packed':
                return 'packed'
    return 'legacy'

def _world_mask(mask, value, batch):
    return mask.reshape(batch, *[1] * (value.ndim - 1))

def _packed_values(value, batch, layout):
    if layout is None:
        return value.reshape(batch, value.numel() // batch)
    return value.view(batch, layout.stride_words)[:, layout.values_offset:]

def _initial(source, mask, batch, path, layout, *, _r013=None):
    if path == ('position_context', '_epoch'):
        return -1
    role = field_role(path)
    if role == 'shared':
        return clone_owned(source, _r013=_r013)
    if isinstance(source, torch.Tensor):
        out = source.detach().clone() if _r013 is None else _original013_created(_r013, 'history_tensor_result_may_alias', source.detach().clone())
        if role == 'packed':
            src = _packed_values(source, batch, layout)
            dst = _packed_values(out, batch, layout)
            torch.where(mask[:, None], src, torch.zeros_like(src) if _r013 is None else _original013_created(_r013, 'history_tensor_result_may_alias', torch.zeros_like(src)), out=dst)
        elif source.ndim and source.shape[0] == batch:
            torch.where(_world_mask(mask, source, batch), source, torch.zeros_like(source) if _r013 is None else _original013_created(_r013, 'history_tensor_result_may_alias', torch.zeros_like(source)), out=out)
        return out
    if isinstance(source, dict):
        return {k: _initial(v, mask, batch, path + (k,), layout, _r013=_r013) for (k, v) in source.items()}
    if is_dataclass(source) and (not isinstance(source, type)):
        return replace(source, **{f.name: _initial(getattr(source, f.name), mask, batch, path + (f.name,), layout, _r013=_r013) for f in fields(source) if f.init})
    if isinstance(source, (list, tuple)):
        return type(source)((_initial(v, mask, batch, path + (i,), layout, _r013=_r013) for (i, v) in enumerate(source)))
    return clone_owned(source, _r013=_r013)

def initial(source, mask, batch, *, _r013=None):
    layout = source.get('jacobian_layout') if isinstance(source, dict) else None
    return _initial(source, mask, batch, (), layout, _r013=_r013)

def _merge(target, source, mask, batch, path, layout, *, _r013=None):
    if path == ('position_context', '_epoch'):
        return -1
    if source is None:
        return target
    if target is None:
        return _initial(source, mask, batch, path, layout, _r013=_r013)
    role = field_role(path)
    if isinstance(source, torch.Tensor):
        if not isinstance(target, torch.Tensor) or target.shape != source.shape or target.dtype != source.dtype:
            return _initial(source, mask, batch, path, layout, _r013=_r013)
        if role == 'shared':
            return target
        if role == 'packed':
            src = _packed_values(source, batch, layout)
            dst = _packed_values(target, batch, layout)
            torch.where(mask[:, None], src, dst, out=dst)
        elif source.ndim and source.shape[0] == batch:
            torch.where(_world_mask(mask, source, batch), source, target, out=target)
        return target
    if role == 'shared':
        return target
    if isinstance(source, dict):
        if not isinstance(target, dict):
            return _initial(source, mask, batch, path, layout, _r013=_r013)
        for k in tuple(target):
            if k not in source:
                del target[k]
        for (k, v) in source.items():
            target[k] = _merge(target.get(k), v, mask, batch, path + (k,), layout, _r013=_r013)
        return target
    if is_dataclass(source) and (not isinstance(source, type)):
        if type(target) is not type(source):
            return _initial(source, mask, batch, path, layout, _r013=_r013)
        return replace(target, **{f.name: _merge(getattr(target, f.name), getattr(source, f.name), mask, batch, path + (f.name,), layout, _r013=_r013) for f in fields(source) if f.init})
    if isinstance(source, (list, tuple)):
        if type(target) is not type(source) or len(target) != len(source):
            return _initial(source, mask, batch, path, layout, _r013=_r013)
        values = [_merge(a, b, mask, batch, path + (i,), layout, _r013=_r013) for (i, (a, b)) in enumerate(zip(target, source))]
        if isinstance(target, list):
            target[:] = values
            return target
        return type(source)(values)
    return target

def merge(target, source, mask, batch, *, _r013=None):
    layout = source.get('jacobian_layout') if isinstance(source, dict) else None
    return _merge(target, source, mask, batch, (), layout, _r013=_r013)
