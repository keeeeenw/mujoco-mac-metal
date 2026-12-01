"""Exact per-component mass factorization and multi-RHS application."""
from pathlib import Path
import numpy as np
from mujoco_metal.metal_kinematics import _validate_workspace_index_capacity
_SHADER = Path(__file__).parent / 'shaders' / 'component_solve.metal'

def _component_layout_array(layout, nv):
    """Validate and pack the static layout consumed by the factor shader."""
    i32max = np.iinfo(np.int32).max
    for name in ('ncomponent', 'nnz'):
        value = layout[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f'{name} must be an integer')
        if int(value) > i32max:
            raise ValueError(f'{name} exceeds the Metal int32 dimension limit')
    ncomponent, nnz = (int(layout['ncomponent']), int(layout['nnz']))
    raw = {name: np.asarray(layout[key]) for name, key in (('component DOF offsets', 'component_dof_offsets'), ('component DOF ids', 'component_dof_ids'), ('component mass offsets', 'component_mass_offsets'))}
    for name, value in raw.items():
        if value.dtype.kind not in 'iu':
            raise ValueError(f'{name} must use integer storage')
        if value.size and (np.any(value < 0) or np.any(value > i32max)):
            raise ValueError(f'{name} exceeds the Metal int32 index range')
    offsets = raw['component DOF offsets'].astype(np.int64, copy=False)
    dof_ids = raw['component DOF ids'].astype(np.int64, copy=False)
    mass_offsets = raw['component mass offsets'].astype(np.int64, copy=False)
    if ncomponent < 0 or nnz < 0 or nv < 0:
        raise ValueError('component layout dimensions must be nonnegative')
    if offsets.shape != (ncomponent + 1,) or offsets[0] != 0 or offsets[-1] != nv or np.any(np.diff(offsets) < 0):
        raise ValueError('component DOF offsets must partition all nv DOFs')
    if dof_ids.shape != (nv,) or np.any(dof_ids < 0) or np.any(dof_ids >= nv) or (not np.array_equal(np.sort(dof_ids), np.arange(nv))):
        raise ValueError('component DOF ids must be a permutation of [0,nv)')
    if mass_offsets.shape != (ncomponent,) or np.any(mass_offsets < 0):
        raise ValueError('component mass offsets must have shape [ncomponent]')
    expected_mass_offset = 0
    for component in range(ncomponent):
        width = int(offsets[component + 1] - offsets[component])
        start = int(mass_offsets[component])
        if start != expected_mass_offset:
            raise ValueError('component mass blocks must densely partition nnz')
        if start + width * width > nnz:
            raise ValueError('component mass block exceeds its compiled backing')
        expected_mass_offset += width * width
    if expected_mass_offset != nnz:
        raise ValueError('component mass blocks must densely partition nnz')
    ids = dof_ids.astype(np.int32) if nv else np.zeros(1, dtype=np.int32)
    mass = mass_offsets.astype(np.int32) if ncomponent else np.zeros(1, dtype=np.int32)
    packed = np.concatenate((offsets.astype(np.int32), ids, mass))
    return (ncomponent, nnz, packed)

def component_solver_workspace_sizes(*, batch, nv, ncomponent, nnz, rhs_capacity, layout_size):
    """Actual and input backing sizes used by ``MetalComponentMassSolver``."""
    values = {}
    for name, value in (('batch', batch), ('nv', nv), ('ncomponent', ncomponent), ('nnz', nnz), ('rhs_capacity', rhs_capacity), ('layout_size', layout_size)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f'{name} must be an integer')
        values[name] = int(value)
    batch, nv = (values['batch'], values['nv'])
    ncomponent, nnz = (values['ncomponent'], values['nnz'])
    rhs_capacity, layout_size = (values['rhs_capacity'], values['layout_size'])
    if batch <= 0 or min(nv, ncomponent, nnz, rhs_capacity, layout_size) < 0:
        raise ValueError('component workspace dimensions must be nonnegative with positive batch')
    maxnv = max(nv, 1)
    return {'component_mass_dof_mask': batch * maxnv, 'component_mass_all_world_mask': batch, 'component_mass_factor_dof_mask': batch * maxnv, 'component_mass_factor': max(batch * nnz, 1), 'component_mass_zero_rhs_low': batch * maxnv, 'component_mass_output_pair': 2 * batch * rhs_capacity * maxnv, 'component_mass_single_output_pair': 2 * batch * maxnv, 'component_mass_matvec_output': batch * maxnv, 'component_mass_retained_matrix': batch * max(nnz, 1), 'component_mass_retained_matrix_low': batch * max(nnz, 1), 'component_mass_status': batch * max(ncomponent, 1), 'component_mass_factor_status': batch * max(ncomponent, 1), 'component_mass_zero_blocks': max(batch * nnz, 1), 'component_mass_layout': max(layout_size, 1), 'component_mass_default_dof_ids': batch * maxnv, 'component_mass_default_counts': batch * 3, 'component_mass_diagonal_add': batch * maxnv, 'component_mass_retained_diagonal_add': batch * maxnv, 'component_mass_damping_mask': maxnv, 'component_mass_euler_dt': 1, 'component_mass_allow_indefinite': 1, 'component_mass_phase': 1, 'component_mass_dims': 6, 'component_mass_single_dims': 6, 'component_mass_merge_dims': 2, 'component_mass_row_dims': 3, 'component_mass_row_index': 1}

def build_euler_diagonal_cpu(q_deriv, timestep, euler_eligible, awake_dof):
    """CPU oracle for the pinned awake Euler ``dt*qDeriv`` diagonal.

  Eligibility is a per-world branch trigger. Once any awake DOF triggers the
  implicit damping solve, MuJoCo adds the derivative for every awake DOF.
  """
    q_deriv = np.asarray(q_deriv, dtype=np.float64)
    eligible = np.asarray(euler_eligible, dtype=bool)
    awake = np.asarray(awake_dof, dtype=bool)
    if q_deriv.ndim != 2 or eligible.shape != (q_deriv.shape[1],):
        raise ValueError('q_deriv and euler_eligible shapes do not match')
    if awake.shape != q_deriv.shape:
        raise ValueError('awake_dof must have shape [batch,nv]')
    if isinstance(timestep, (bool, np.bool_)) or not isinstance(timestep, (int, float, np.integer, np.floating)) or (not np.isfinite(timestep)) or (float(timestep) <= 0):
        raise ValueError('timestep must be finite and positive')
    trigger = np.any(awake & eligible[None, :], axis=1)
    return np.where(awake & trigger[:, None], float(timestep) * q_deriv, 0.0)

def solve_component_blocks_cpu(mass_blocks, layout, rhs, *, active_dof=None, tendon_armature_blocks=None, diagonal_add=None, allow_indefinite=False):
    """CPU oracle for the exact packed-component ``M^-1 rhs`` operation."""
    mass_blocks = np.asarray(mass_blocks, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    offsets = np.asarray(layout['component_dof_offsets'], dtype=np.int64)
    dofs = np.asarray(layout['component_dof_ids'], dtype=np.int64)
    mass_offsets = np.asarray(layout['component_mass_offsets'], dtype=np.int64)
    nv, ncomponent = (int(layout['nv']), int(layout['ncomponent']))
    if rhs.ndim != 3 or rhs.shape[0] != mass_blocks.shape[0] or rhs.shape[2] != nv:
        raise ValueError('rhs must have shape [batch,nrhs,nv]')
    batch, nrhs = rhs.shape[:2]
    nnz = int(layout['nnz'])
    if mass_blocks.shape != (batch, nnz):
        raise ValueError('mass_blocks shape does not match the compiled layout')
    if tendon_armature_blocks is None:
        tendon_armature_blocks = np.zeros_like(mass_blocks)
    else:
        tendon_armature_blocks = np.asarray(tendon_armature_blocks, dtype=np.float64)
        if tendon_armature_blocks.shape != mass_blocks.shape:
            raise ValueError('tendon armature block shape does not match mass_blocks')
    if active_dof is None:
        active_dof = np.ones((batch, nv), dtype=bool)
    else:
        active_dof = np.asarray(active_dof, dtype=bool)
        if active_dof.shape != (batch, nv):
            raise ValueError('active_dof must have shape [batch,nv]')
    if diagonal_add is None:
        diagonal_add = np.zeros((batch, nv), dtype=np.float64)
    else:
        diagonal_add = np.asarray(diagonal_add, dtype=np.float64)
        if diagonal_add.shape != (batch, nv):
            raise ValueError('diagonal_add must have shape [batch,nv]')
    output = np.zeros_like(rhs)
    status = np.zeros((batch, ncomponent), dtype=np.int32)
    float32_limit = np.finfo(np.float32).max
    symmetry_factor = 32.0 * np.finfo(np.float32).eps
    for world in range(batch):
        for component in range(ncomponent):
            begin, end = (int(offsets[component]), int(offsets[component + 1]))
            component_dofs = dofs[begin:end]
            awake = active_dof[world, component_dofs]
            if not np.any(awake):
                continue
            width = end - begin
            block_offset = int(mass_offsets[component])
            mass_block = mass_blocks[world, block_offset:block_offset + width * width].reshape(width, width)
            armature_block = tendon_armature_blocks[world, block_offset:block_offset + width * width].reshape(width, width)
            active_mass = mass_block[np.ix_(awake, awake)]
            active_armature = armature_block[np.ix_(awake, awake)]
            active_diagonal = diagonal_add[world, component_dofs[awake]]
            active_rhs = rhs[world][:, component_dofs[awake]]
            if not (np.all(np.isfinite(active_mass)) and np.all(np.isfinite(active_armature)) and np.all(np.isfinite(active_diagonal)) and np.all(np.isfinite(active_rhs))):
                status[world, component] = 1
                continue
            with np.errstate(over='ignore', invalid='ignore'):
                active_block = active_mass + active_armature
                active_block[np.diag_indices_from(active_block)] += active_diagonal
            if not np.all(np.isfinite(active_block)) or np.any(np.abs(active_block) > float32_limit):
                status[world, component] = 1
                continue
            scale = float(np.max(np.abs(active_block), initial=0.0))
            tolerance = scale * symmetry_factor
            if np.any(np.abs(active_block - active_block.T) > tolerance):
                status[world, component] = 1
                continue
            active_block = (0.5 * active_block + 0.5 * active_block.T).astype(np.float64)
            try:
                if allow_indefinite:
                    width_active = active_block.shape[0]
                    with np.errstate(over='ignore', invalid='ignore'):
                        factor = active_block.astype(np.float32)
                        rhs32 = active_rhs.astype(np.float32)
                    if not (np.all(np.isfinite(factor)) and np.all(np.isfinite(rhs32))):
                        status[world, component] = 1
                        continue
                    failed = False
                    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                        for k in range(width_active - 1, -1, -1):
                            pivot = np.float32(factor[k, k])
                            if not np.isfinite(pivot) or pivot == 0:
                                failed = True
                                break
                            for i in range(k - 1, -1, -1):
                                multiplier = np.float32(factor[k, i] / pivot)
                                if not np.isfinite(multiplier):
                                    failed = True
                                    break
                                for j in range(i + 1):
                                    product = np.float32(multiplier * factor[k, j])
                                    value = np.float32(factor[i, j] - product)
                                    if not np.isfinite(product) or not np.isfinite(value):
                                        failed = True
                                        break
                                    factor[i, j] = value
                                if failed:
                                    break
                            if failed:
                                break
                            for j in range(k):
                                value = np.float32(factor[k, j] / pivot)
                                if not np.isfinite(value):
                                    failed = True
                                    break
                                factor[k, j] = value
                            if failed:
                                break
                    if failed:
                        status[world, component] = 1
                        continue
                    solved = np.zeros_like(active_rhs, dtype=np.float32)
                    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                        for row in range(active_rhs.shape[0]):
                            values = rhs32[row].copy()
                            for i in range(width_active - 1, -1, -1):
                                value = values[i]
                                for j in range(i):
                                    product = np.float32(factor[i, j] * value)
                                    updated = np.float32(values[j] - product)
                                    if not np.isfinite(product) or not np.isfinite(updated):
                                        failed = True
                                        break
                                    values[j] = updated
                                if failed:
                                    break
                            if failed:
                                break
                            for i in range(width_active):
                                value = np.float32(values[i] / factor[i, i])
                                if not np.isfinite(value):
                                    failed = True
                                    break
                                values[i] = value
                            if failed:
                                break
                            for i in range(width_active):
                                value = values[i]
                                for j in range(i):
                                    product = np.float32(factor[i, j] * values[j])
                                    value = np.float32(value - product)
                                    if not np.isfinite(product) or not np.isfinite(value):
                                        failed = True
                                        break
                                if failed:
                                    break
                                values[i] = value
                            if failed or not np.all(np.isfinite(values)):
                                failed = True
                                break
                            solved[row] = values
                    if failed:
                        status[world, component] = 1
                        continue
                    solved = solved.astype(np.float64)
                else:
                    np.linalg.cholesky(active_block)
                    solved = np.linalg.solve(active_block, active_rhs.T).T
            except np.linalg.LinAlgError:
                status[world, component] = 1
                continue
            if not np.all(np.isfinite(solved)) or np.any(np.abs(solved) > float32_limit):
                status[world, component] = 1
                continue
            output[world][:, component_dofs[awake]] = solved
    return (output, status)

def component_mass_matvec_cpu(mass_blocks, layout, vector, *, active_dof=None, tendon_armature_blocks=None, diagonal_add=None):
    """Apply compiled component mass blocks to a vector on the CPU oracle."""
    mass_blocks = np.asarray(mass_blocks, dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64)
    offsets = np.asarray(layout['component_dof_offsets'], dtype=np.int64)
    dofs = np.asarray(layout['component_dof_ids'], dtype=np.int64)
    mass_offsets = np.asarray(layout['component_mass_offsets'], dtype=np.int64)
    nv, ncomponent, nnz = (int(layout['nv']), int(layout['ncomponent']), int(layout['nnz']))
    if mass_blocks.ndim != 2 or mass_blocks.shape[1] != nnz or vector.ndim != 2 or (vector.shape != (mass_blocks.shape[0], nv)):
        raise ValueError('mass blocks/vector shapes do not match the compiled layout')
    batch = mass_blocks.shape[0]
    if tendon_armature_blocks is None:
        tendon_armature_blocks = np.zeros_like(mass_blocks)
    else:
        tendon_armature_blocks = np.asarray(tendon_armature_blocks, dtype=np.float64)
        if tendon_armature_blocks.shape != mass_blocks.shape:
            raise ValueError('tendon armature block shape does not match mass_blocks')
    if active_dof is None:
        active_dof = np.ones((batch, nv), dtype=bool)
    else:
        active_dof = np.asarray(active_dof, dtype=bool)
        if active_dof.shape != (batch, nv):
            raise ValueError('active_dof must have shape [batch,nv]')
    if diagonal_add is None:
        diagonal_add = np.zeros((batch, nv), dtype=np.float64)
    else:
        diagonal_add = np.asarray(diagonal_add, dtype=np.float64)
        if diagonal_add.shape != (batch, nv):
            raise ValueError('diagonal_add must have shape [batch,nv]')
    output = np.zeros_like(vector)
    for world in range(batch):
        for component in range(ncomponent):
            begin, end = (int(offsets[component]), int(offsets[component + 1]))
            ids = dofs[begin:end]
            active = active_dof[world, ids]
            width = end - begin
            base = int(mass_offsets[component])
            block = (mass_blocks[world, base:base + width * width] + tendon_armature_blocks[world, base:base + width * width]).reshape(width, width)
            if np.any(active):
                active_ids = ids[active]
                active_block = block[np.ix_(active, active)]
                output[world, active_ids] = active_block @ vector[world, active_ids] + diagonal_add[world, active_ids] * vector[world, active_ids]
    return output

def component_mass_residual_reference(matrix, solution, rhs, *, rhs_low=None):
    """Return the rounded residual of the exact f32-input mass equation.

  This is an independent CPU oracle for the residual refinement performed by
  ``factor_apply_components``.  Inputs are first interpreted as their actual
  float32 device values, then the dot product is evaluated in float64 so the
  reference does not reproduce the shader's sequential-rounding error.
  """
    matrix = np.asarray(matrix, dtype=np.float32)
    solution = np.asarray(solution, dtype=np.float32)
    rhs = np.asarray(rhs, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or solution.shape != (matrix.shape[1],) or (rhs.shape != (matrix.shape[0],)):
        raise ValueError('matrix, solution, and rhs must describe one square system')
    if rhs_low is None:
        rhs_low = np.zeros_like(rhs)
    else:
        rhs_low = np.asarray(rhs_low, dtype=np.float32)
        if rhs_low.shape != rhs.shape:
            raise ValueError('rhs_low must have the same shape as rhs')
    exact = rhs.astype(np.float64) + rhs_low.astype(np.float64) - matrix.astype(np.float64) @ solution.astype(np.float64)
    return exact.astype(np.float32)

def component_mass_residual_pair_cpu(matrix, solution, rhs, *, rhs_low=None):
    """Emulate the shader's two-word residual accumulator on the CPU."""
    matrix = np.asarray(matrix, dtype=np.float32)
    solution = np.asarray(solution, dtype=np.float32)
    rhs = np.asarray(rhs, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or solution.shape != (matrix.shape[1],) or (rhs.shape != (matrix.shape[0],)):
        raise ValueError('matrix, solution, and rhs must describe one square system')
    if rhs_low is None:
        rhs_low = np.zeros_like(rhs)
    else:
        rhs_low = np.asarray(rhs_low, dtype=np.float32)
        if rhs_low.shape != rhs.shape:
            raise ValueError('rhs_low must have the same shape as rhs')

    def renormalize(hi, lo):
        total = np.float32(hi + lo)
        virtual_lo = np.float32(total - hi)
        error = np.float32(np.float32(hi - np.float32(total - virtual_lo)) + np.float32(lo - virtual_lo))
        return (total, error)

    def add(a, b):
        total = np.float32(a[0] + b[0])
        virtual_b = np.float32(total - a[0])
        error = np.float32(np.float32(a[0] - np.float32(total - virtual_b)) + np.float32(b[0] - virtual_b))
        error = np.float32(error + np.float32(a[1] + b[1]))
        return renormalize(total, error)

    def product(a, b):
        high = np.float32(a * b)
        low = np.float32(float(a) * float(b) - float(high))
        return (high, low)
    result = np.empty_like(rhs)
    for row in range(matrix.shape[0]):
        residual = (rhs[row], rhs_low[row])
        for col in range(matrix.shape[1]):
            term = product(matrix[row, col], solution[col])
            residual = add(residual, (-term[0], -term[1]))
        result[row] = np.float32(residual[0] + residual[1])
    return result

class MetalComponentMassSolver:
    """Apply exact component-wise ``M^-1`` to a fixed-capacity RHS batch.

  The static block layout comes from :func:`compile_tree_mass_layout` and
  includes every sparse mass coupling the pinned compiler can emit. ``rhs``
  may contain a gathered set of canonical constraint rows; its second axis is
  caller-owned and is never reordered here.
  """

    def __init__(self, model, layout, *, batch_size, rhs_capacity, euler_damping_dofs=None, _original013_created=None):

        def _original013_create(field, tensor, *, temporary=False, skip=False):
            if _original013_created is not None and (not skip):
                role = 'constructor.component.pending.' + field if temporary else 'constructor.component._component_solver.' + field
                _original013_created(role, tensor)
            return tensor
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        if isinstance(rhs_capacity, (bool, np.bool_)) or not isinstance(rhs_capacity, (int, np.integer)) or rhs_capacity <= 0:
            raise ValueError('rhs_capacity must be a positive integer')
        batch_size, rhs_capacity = (int(batch_size), int(rhs_capacity))
        self.model = model
        self.nv = int(model.nv)
        self.ncomponent, self.nnz, packed = _component_layout_array(layout, self.nv)
        self._packed_host = np.array(packed, dtype=np.int32, copy=True)
        self.batch_size = batch_size
        self.rhs_capacity = rhs_capacity
        self._workspace_sizes = component_solver_workspace_sizes(batch=batch_size, nv=self.nv, ncomponent=self.ncomponent, nnz=self.nnz, rhs_capacity=rhs_capacity, layout_size=packed.size)
        _validate_workspace_index_capacity(batch_size, self._workspace_sizes, {'nv': self.nv, 'nbody': int(model.nbody), 'ncomponent': self.ncomponent, 'nnz': self.nnz, 'rhs_capacity': rhs_capacity})
        for name, elements in self._workspace_sizes.items():
            if elements > np.iinfo(np.int32).max:
                raise ValueError(f'{name} exceeds the Metal int32 address range ({elements})')
        if euler_damping_dofs is not None:
            damping_eligible = np.asarray(euler_damping_dofs)
            if damping_eligible.dtype.kind != 'b' or damping_eligible.shape != (self.nv,):
                raise ValueError('euler_damping_dofs must be boolean [nv]')
            has_euler_damping_mask = True
        elif all((hasattr(model, name) for name in ('dof_damping', 'dof_dampingpoly', 'dof_jntid', 'jnt_actuatorid', 'opt'))):
            from mujoco_metal.stepping import _euler_damping_dofs
            damping_eligible = _euler_damping_dofs(model)
            has_euler_damping_mask = True
        else:
            damping_eligible = np.zeros(self.nv, dtype=bool)
            has_euler_damping_mask = False
        import torch
        self._torch = torch
        self._device = torch.device('mps')
        from mujoco_metal.source_identity import compile_metal_shader
        self._library = compile_metal_shader(_SHADER.read_text(), torch)
        self._merge_dims = _original013_create('_merge_dims', torch.tensor([self.ncomponent, batch_size], dtype=torch.int32, device=self._device))
        self._component_layout = _original013_create('_component_layout', torch.as_tensor(packed, dtype=torch.int32, device=self._device))
        self._dims = _original013_create('_dims', torch.tensor([self.nv, self.ncomponent, batch_size, self.nnz, rhs_capacity, 0], dtype=torch.int32, device=self._device))
        self._single_dims = _original013_create('_single_dims', torch.tensor([self.nv, self.ncomponent, batch_size, self.nnz, 1, 0], dtype=torch.int32, device=self._device))
        self._row_dims = _original013_create('_row_dims', torch.tensor([self.nv, rhs_capacity, batch_size], dtype=torch.int32, device=self._device))
        self._row_index = _original013_create('_row_index', torch.zeros(1, dtype=torch.int32, device=self._device))
        maxnv = max(self.nv, 1)
        output_pair = _original013_create('_workspace.output_pair', torch.zeros((2, batch_size, rhs_capacity, maxnv), dtype=torch.float32, device=self._device))
        single_output_pair = _original013_create('_workspace.single_output_pair', torch.zeros((2, batch_size, maxnv), dtype=torch.float32, device=self._device))
        self._workspace = {'all_world_mask': _original013_create('_workspace.all_world_mask', torch.ones((batch_size,), dtype=torch.int32, device=self._device)), 'dof_mask': _original013_create('_workspace.dof_mask', torch.zeros((batch_size, maxnv), dtype=torch.int32, device=self._device)), 'factor': _original013_create('_workspace.factor', torch.empty(max(batch_size * self.nnz, 1), dtype=torch.float32, device=self._device)), 'output_pair': output_pair, 'output': output_pair[0], 'output_low': output_pair[1], 'single_output_pair': single_output_pair, 'single_output': single_output_pair[0], 'single_output_low': single_output_pair[1], 'matvec_output': _original013_create('_workspace.matvec_output', torch.empty((batch_size, maxnv), dtype=torch.float32, device=self._device)), 'status': _original013_create('_workspace.status', torch.zeros((batch_size, max(self.ncomponent, 1)), dtype=torch.int32, device=self._device)), 'factor_status': _original013_create('_workspace.factor_status', torch.zeros((batch_size, max(self.ncomponent, 1)), dtype=torch.int32, device=self._device)), 'zero_blocks': _original013_create('_workspace.zero_blocks', torch.zeros(max(batch_size * self.nnz, 1), dtype=torch.float32, device=self._device)), 'zero_rhs_low': _original013_create('_workspace.zero_rhs_low', torch.zeros((batch_size, maxnv), dtype=torch.float32, device=self._device))}
        self._all_dof_ids = _original013_create('_all_dof_ids', _original013_create('default_ids_base' if batch_size > 1 else '_all_dof_ids', torch.arange(maxnv, dtype=torch.int32, device=self._device), temporary=batch_size > 1).expand(batch_size, -1).contiguous(), skip=batch_size == 1)
        self._all_counts = _original013_create('_all_counts', torch.tensor(np.tile(np.asarray([[model.nbody - 1, model.nbody - 1, self.nv]], dtype=np.int32), (batch_size, 1)), dtype=torch.int32, device=self._device))
        self._has_euler_damping_mask = has_euler_damping_mask
        damping_mask = np.zeros(maxnv, dtype=np.int32)
        damping_mask[:self.nv] = damping_eligible.astype(np.int32)
        self._euler_damping_mask = _original013_create('_euler_damping_mask', torch.as_tensor(damping_mask, dtype=torch.int32, device=self._device))
        self._euler_dt = _original013_create('_euler_dt', torch.zeros(1, dtype=torch.float32, device=self._device))
        self._allow_indefinite = _original013_create('_allow_indefinite', torch.zeros(1, dtype=torch.int32, device=self._device))
        self._phase = _original013_create('_phase', torch.zeros(1, dtype=torch.int32, device=self._device))
        self._factorized = False
        self._workspace['diagonal_add'] = _original013_create('_workspace.diagonal_add', torch.zeros((batch_size, maxnv), dtype=torch.float32, device=self._device))
        self._workspace['retained_diagonal_add'] = _original013_create('_workspace.retained_diagonal_add', torch.zeros((batch_size, maxnv), dtype=torch.float32, device=self._device))
        self._workspace['factor_dof_mask'] = _original013_create('_workspace.factor_dof_mask', torch.zeros((batch_size, maxnv), dtype=torch.int32, device=self._device))
        self._workspace['retained_matrix_low'] = _original013_create('_workspace.retained_matrix_low', torch.zeros((batch_size, max(self.nnz, 1)), dtype=torch.float32, device=self._device))
        self._workspace['retained_matrix'] = _original013_create('_workspace.retained_matrix', torch.zeros((batch_size, max(self.nnz, 1)), dtype=torch.float32, device=self._device))

    def _validate_mass_lows(self, mass_blocks_low, tendon_armature_blocks_low):
        """Validate borrowed matrix residuals before mutating retained solver state."""
        torch = self._torch
        shape = (self.batch_size, self.nnz)
        zero = self._workspace['zero_blocks'][:self.batch_size * self.nnz].reshape(shape)
        checked = []
        for name, value in (('mass_blocks_low', mass_blocks_low), ('tendon_armature_blocks_low', tendon_armature_blocks_low)):
            if value is None:
                value = zero
            elif not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != torch.float32 or (value.device.type != 'mps') or (not value.is_contiguous()):
                raise ValueError(f'{name} must be contiguous float32 MPS [batch,nnz]')
            checked.append(value)
        return tuple(checked)

    def _validate_rhs_low(self, rhs_low):
        """Accept either the legacy last-row residual or every canonical row.

    Validation does not write dimensions or factors. Both forms are borrowed
    contiguous inputs; no expansion or transient device allocation is needed.
    """
        if rhs_low is None:
            return (self._workspace['zero_rhs_low'], False)
        torch = self._torch
        if not isinstance(rhs_low, torch.Tensor) or rhs_low.dtype != torch.float32 or rhs_low.device.type != 'mps' or (not rhs_low.is_contiguous()) or (tuple(rhs_low.shape) not in ((self.batch_size, self.nv), (self.batch_size, self.rhs_capacity, self.nv))):
            raise ValueError('rhs_low must be contiguous float32 MPS [batch,nv] or [batch,rhs_capacity,nv]')
        return (rhs_low, rhs_low.ndim == 3)

    def run_device(self, mass_blocks, rhs, *, dof_ids=None, counts=None, tendon_armature_blocks=None, diagonal_add=None, allow_indefinite=False, rhs_low=None, world_mask=None, mass_blocks_low=None, tendon_armature_blocks_low=None):
        """Return borrowed ``(solution, per-component status)`` MPS tensors.

    ``rhs_low`` is optional. Its legacy ``[batch,nv]`` layout applies to the
    final RHS row only; ``[batch,rhs_capacity,nv]`` retains a residual for
    every row. Optional matrix/armature low words enter the original operator
    used for residual refinement; the factor remains a rounded preconditioner.
    The solution pair represents the sum of both input planes.
    """
        torch = self._torch
        if not isinstance(mass_blocks, torch.Tensor) or tuple(mass_blocks.shape) != (self.batch_size, self.nnz) or mass_blocks.dtype != torch.float32 or (mass_blocks.device.type != 'mps') or (not mass_blocks.is_contiguous()):
            raise ValueError('mass_blocks must be contiguous float32 MPS [batch,nnz]')
        if not isinstance(rhs, torch.Tensor) or rhs.ndim != 3 or tuple(rhs.shape) != (self.batch_size, self.rhs_capacity, self.nv) or (rhs.dtype != torch.float32) or (rhs.device.type != 'mps') or (not rhs.is_contiguous()):
            raise ValueError('rhs must be contiguous float32 MPS [batch,rhs_capacity,nv]')
        if dof_ids is None:
            dof_ids, counts = (self._all_dof_ids, self._all_counts)
        if not isinstance(dof_ids, torch.Tensor) or tuple(dof_ids.shape) != (self.batch_size, max(self.nv, 1)) or dof_ids.dtype != torch.int32 or (dof_ids.device.type != 'mps') or (not dof_ids.is_contiguous()):
            raise ValueError('dof_ids must be contiguous MPS int32 [batch,max(nv,1)]')
        if not isinstance(counts, torch.Tensor) or tuple(counts.shape) != (self.batch_size, 3) or counts.dtype != torch.int32 or (counts.device.type != 'mps') or (not counts.is_contiguous()):
            raise ValueError('counts must be contiguous MPS int32 [batch,3]')
        if tendon_armature_blocks is None:
            tendon_armature_blocks = self._workspace['zero_blocks'][:self.batch_size * self.nnz].reshape(self.batch_size, self.nnz)
        elif not isinstance(tendon_armature_blocks, torch.Tensor) or tuple(tendon_armature_blocks.shape) != (self.batch_size, self.nnz) or tendon_armature_blocks.dtype != torch.float32 or (tendon_armature_blocks.device.type != 'mps') or (not tendon_armature_blocks.is_contiguous()):
            raise ValueError('tendon_armature_blocks must be contiguous float32 MPS [batch,nnz]')
        mass_blocks_low, tendon_armature_blocks_low = self._validate_mass_lows(mass_blocks_low, tendon_armature_blocks_low)
        diagonal_add = self._validate_diagonal_add(diagonal_add)
        rhs_low, full_rhs_low = self._validate_rhs_low(rhs_low)
        if not isinstance(allow_indefinite, (bool, np.bool_)):
            raise ValueError('allow_indefinite must be a boolean')
        if world_mask is None:
            world_mask = self._workspace['all_world_mask']
        elif not isinstance(world_mask, torch.Tensor) or tuple(world_mask.shape) != (self.batch_size,) or world_mask.dtype != torch.int32 or (world_mask.device.type != 'mps') or (not world_mask.is_contiguous()):
            raise ValueError('world_mask must be contiguous MPS int32 [batch]')
        self._factorized = False
        self._dims[5] = int(full_rhs_low)
        self._allow_indefinite.fill_(int(allow_indefinite))
        self._phase.fill_(2)
        output, output_low = (self._workspace['output'], self._workspace['output_low'])
        status, workspace = (self._workspace['status'], self._workspace)
        tg_b = min(64, max(self.batch_size, 1))
        tg_comp = min(64, max(self.batch_size * self.ncomponent, 1))
        if self.nv:
            self._library.build_dof_awake_mask(dof_ids.reshape(-1), counts.reshape(-1), workspace['dof_mask'].reshape(-1), self._dims, world_mask, threads=(self.batch_size,), group_size=(tg_b,))
        if self.ncomponent:
            self._library.factor_apply_components(mass_blocks.reshape(-1), tendon_armature_blocks.reshape(-1), rhs.reshape(-1), workspace['dof_mask'].reshape(-1), self._component_layout, workspace['factor'], output.reshape(-1), status.reshape(-1), self._dims, diagonal_add.reshape(-1), self._allow_indefinite, self._phase, status.reshape(-1), output_low.reshape(-1), rhs_low.reshape(-1), world_mask.reshape(-1), mass_blocks_low.reshape(-1), tendon_armature_blocks_low.reshape(-1), threads=(self.batch_size * self.ncomponent,), group_size=(tg_comp,))
        return (output[:, :, :self.nv], status[:, :self.ncomponent])

    def solve_single_rhs_device(self, mass_blocks, rhs, *, dof_ids=None, counts=None, tendon_armature_blocks=None, diagonal_add=None, allow_indefinite=False, rhs_low=None, world_mask=None, mass_blocks_low=None, tendon_armature_blocks_low=None, fast_math=False):
        """Factor and solve a single ``[batch, nv]`` RHS without ``nr + 1`` row staging."""
        if fast_math and dof_ids is None and counts is None and world_mask is None and rhs_low is None and mass_blocks_low is None and tendon_armature_blocks_low is None:
            workspace = self._workspace
            output = workspace['single_output']
            status = workspace['status']
            if self.nv == 0 or self.ncomponent == 0:
                return (output[:, :self.nv], status[:, :self.ncomponent])
            flags = int(bool(allow_indefinite))
            if tendon_armature_blocks is not None:
                flags |= 2
                arm_in = tendon_armature_blocks
            else:
                arm_in = workspace['zero_blocks']
            if diagonal_add is not None:
                flags |= 4
                diag_in = diagonal_add
            else:
                diag_in = workspace['diagonal_add']
            self._library.solve_components_fast_f32(
                mass_blocks.reshape(-1),
                arm_in.reshape(-1),
                rhs.reshape(-1),
                self._component_layout,
                workspace['factor'],
                output.reshape(-1),
                status.reshape(-1),
                self._single_dims,
                diag_in.reshape(-1),
                flags,
                threads=(self.batch_size * self.ncomponent * 32,),
                group_size=(32,),
            )
            return (output[:, :self.nv], status[:, :self.ncomponent])
        torch = self._torch
        if not isinstance(mass_blocks, torch.Tensor) or tuple(mass_blocks.shape) != (self.batch_size, self.nnz) or mass_blocks.dtype != torch.float32 or (mass_blocks.device.type != 'mps') or (not mass_blocks.is_contiguous()):
            raise ValueError('mass_blocks must be contiguous float32 MPS [batch,nnz]')
        if not isinstance(rhs, torch.Tensor) or rhs.ndim != 2 or tuple(rhs.shape) != (self.batch_size, self.nv) or (rhs.dtype != torch.float32) or (rhs.device.type != 'mps') or (not rhs.is_contiguous()):
            raise ValueError('rhs must be contiguous float32 MPS [batch,nv]')
        if dof_ids is None:
            dof_ids, counts = (self._all_dof_ids, self._all_counts)
        if not isinstance(dof_ids, torch.Tensor) or tuple(dof_ids.shape) != (self.batch_size, max(self.nv, 1)) or dof_ids.dtype != torch.int32 or (dof_ids.device.type != 'mps') or (not dof_ids.is_contiguous()):
            raise ValueError('dof_ids must be contiguous MPS int32 [batch,max(nv,1)]')
        if not isinstance(counts, torch.Tensor) or tuple(counts.shape) != (self.batch_size, 3) or counts.dtype != torch.int32 or (counts.device.type != 'mps') or (not counts.is_contiguous()):
            raise ValueError('counts must be contiguous MPS int32 [batch,3]')
        if tendon_armature_blocks is None:
            tendon_armature_blocks = self._workspace['zero_blocks'][:self.batch_size * self.nnz].reshape(self.batch_size, self.nnz)
        elif not isinstance(tendon_armature_blocks, torch.Tensor) or tuple(tendon_armature_blocks.shape) != (self.batch_size, self.nnz) or tendon_armature_blocks.dtype != torch.float32 or (tendon_armature_blocks.device.type != 'mps') or (not tendon_armature_blocks.is_contiguous()):
            raise ValueError('tendon_armature_blocks must be contiguous float32 MPS [batch,nnz]')
        mass_blocks_low, tendon_armature_blocks_low = self._validate_mass_lows(mass_blocks_low, tendon_armature_blocks_low)
        diagonal_add = self._validate_diagonal_add(diagonal_add)
        if rhs_low is None:
            rhs_low = self._workspace['zero_rhs_low']
        elif not isinstance(rhs_low, torch.Tensor) or tuple(rhs_low.shape) != (self.batch_size, self.nv) or rhs_low.dtype != torch.float32 or (rhs_low.device.type != 'mps') or (not rhs_low.is_contiguous()):
            raise ValueError('rhs_low must be contiguous float32 MPS [batch,nv]')
        if not isinstance(allow_indefinite, (bool, np.bool_)):
            raise ValueError('allow_indefinite must be a boolean')
        if world_mask is None:
            world_mask = self._workspace['all_world_mask']
        elif not isinstance(world_mask, torch.Tensor) or tuple(world_mask.shape) != (self.batch_size,) or world_mask.dtype != torch.int32 or (world_mask.device.type != 'mps') or (not world_mask.is_contiguous()):
            raise ValueError('world_mask must be contiguous MPS int32 [batch]')
        self._factorized = False
        self._allow_indefinite.fill_(int(allow_indefinite))
        self._phase.fill_(2)
        output, output_low = (self._workspace['single_output'], self._workspace['single_output_low'])
        status, workspace = (self._workspace['status'], self._workspace)
        tg_b = min(64, max(self.batch_size, 1))
        tg_comp = min(64, max(self.batch_size * self.ncomponent, 1))
        if self.nv:
            self._library.build_dof_awake_mask(dof_ids.reshape(-1), counts.reshape(-1), workspace['dof_mask'].reshape(-1), self._single_dims, world_mask, threads=(self.batch_size,), group_size=(tg_b,))
        if self.ncomponent:
            self._library.factor_apply_components(mass_blocks.reshape(-1), tendon_armature_blocks.reshape(-1), rhs.reshape(-1), workspace['dof_mask'].reshape(-1), self._component_layout, workspace['factor'], output.reshape(-1), status.reshape(-1), self._single_dims, diagonal_add.reshape(-1), self._allow_indefinite, self._phase, status.reshape(-1), output_low.reshape(-1), rhs_low.reshape(-1), world_mask.reshape(-1), mass_blocks_low.reshape(-1), tendon_armature_blocks_low.reshape(-1), threads=(self.batch_size * self.ncomponent,), group_size=(tg_comp,))
        return (output[:, :self.nv], status[:, :self.ncomponent])

    def publish_single_solution_rows(self, target, target_low, *, world_mask):
        """Commit the single-RHS paired solution without touching unselected worlds."""
        self._row_index.fill_(-1)
        tg_b = min(64, max(self.batch_size, 1))
        self._library.publish_component_solution(self._workspace['single_output'].reshape(-1), self._workspace['single_output_low'].reshape(-1), target.reshape(-1), target_low.reshape(-1), world_mask, self._row_dims, self._row_index, threads=(self.batch_size,), group_size=(tg_b,))

    @property
    def factor_active_dof_mask(self):
        """Borrowed `[batch,max(nv,1)]` int mask used by retained factors."""
        return self._workspace['factor_dof_mask']

    @property
    def paired_output(self):
        """Borrowed `[2,batch,rhs_capacity,max(nv,1)]` hi/lo result backing.

    Plane zero is the existing high result returned by :meth:`run_device`;
    plane one is its mass-equation residual correction. The backing remains
    valid until this solver is invoked again.
    """
        return self._workspace['output_pair']

    def factorize_device(self, mass_blocks, *, dof_ids=None, counts=None, tendon_armature_blocks=None, diagonal_add=None, allow_indefinite=False, mass_blocks_low=None, tendon_armature_blocks_low=None):
        """Factor the active component mass blocks once for repeated RHS solves.

    The returned status is borrowed device memory. The retained factors are
    valid until this solver performs another factorization or fused
    ``run_device`` call. The original mass/armature high and low words,
    diagonal addition and active-DOF set are retained in owned buffers; later
    caller mutation does not change the equation used for refinement.
    """
        torch = self._torch
        if not isinstance(mass_blocks, torch.Tensor) or tuple(mass_blocks.shape) != (self.batch_size, self.nnz) or mass_blocks.dtype != torch.float32 or (mass_blocks.device.type != 'mps') or (not mass_blocks.is_contiguous()):
            raise ValueError('mass_blocks must be contiguous float32 MPS [batch,nnz]')
        if dof_ids is None:
            dof_ids, counts = (self._all_dof_ids, self._all_counts)
        if not isinstance(dof_ids, torch.Tensor) or tuple(dof_ids.shape) != (self.batch_size, max(self.nv, 1)) or dof_ids.dtype != torch.int32 or (dof_ids.device.type != 'mps') or (not dof_ids.is_contiguous()):
            raise ValueError('dof_ids must be contiguous MPS int32 [batch,max(nv,1)]')
        if not isinstance(counts, torch.Tensor) or tuple(counts.shape) != (self.batch_size, 3) or counts.dtype != torch.int32 or (counts.device.type != 'mps') or (not counts.is_contiguous()):
            raise ValueError('counts must be contiguous MPS int32 [batch,3]')
        if tendon_armature_blocks is None:
            tendon_armature_blocks = self._workspace['zero_blocks'][:self.batch_size * self.nnz].reshape(self.batch_size, self.nnz)
        elif not isinstance(tendon_armature_blocks, torch.Tensor) or tuple(tendon_armature_blocks.shape) != (self.batch_size, self.nnz) or tendon_armature_blocks.dtype != torch.float32 or (tendon_armature_blocks.device.type != 'mps') or (not tendon_armature_blocks.is_contiguous()):
            raise ValueError('tendon_armature_blocks must be contiguous float32 MPS [batch,nnz]')
        mass_blocks_low, tendon_armature_blocks_low = self._validate_mass_lows(mass_blocks_low, tendon_armature_blocks_low)
        diagonal_add = self._validate_diagonal_add(diagonal_add)
        if not isinstance(allow_indefinite, (bool, np.bool_)):
            raise ValueError('allow_indefinite must be a boolean')
        self._factorized = False
        self._allow_indefinite.fill_(int(allow_indefinite))
        self._phase.fill_(0)
        workspace = self._workspace
        workspace['output'].zero_()
        workspace['output_low'].zero_()
        tg_b = min(64, max(self.batch_size, 1))
        tg_comp = min(64, max(self.batch_size * self.ncomponent, 1))
        if self.nv:
            self._library.build_dof_awake_mask(dof_ids.reshape(-1), counts.reshape(-1), workspace['dof_mask'].reshape(-1), self._dims, workspace['all_world_mask'], threads=(self.batch_size,), group_size=(tg_b,))
        workspace['factor_dof_mask'].copy_(workspace['dof_mask'])
        workspace['retained_diagonal_add'][:, :self.nv].copy_(diagonal_add[:, :self.nv])
        if self.nnz:
            self._library.retain_component_matrix(mass_blocks.reshape(-1), tendon_armature_blocks.reshape(-1), mass_blocks_low.reshape(-1), tendon_armature_blocks_low.reshape(-1), workspace['retained_matrix'].reshape(-1), workspace['retained_matrix_low'].reshape(-1), self._dims, threads=(self.batch_size * self.nnz,), group_size=(64,))
        if self.ncomponent:
            self._library.factor_apply_components(workspace['retained_matrix'].reshape(-1), workspace['zero_blocks'].reshape(-1), workspace['output'].reshape(-1), workspace['factor_dof_mask'].reshape(-1), self._component_layout, workspace['factor'], workspace['output'].reshape(-1), workspace['factor_status'].reshape(-1), self._dims, diagonal_add.reshape(-1), self._allow_indefinite, self._phase, workspace['factor_status'].reshape(-1), workspace['output_low'].reshape(-1), workspace['zero_rhs_low'].reshape(-1), workspace['all_world_mask'], workspace['retained_matrix_low'].reshape(-1), workspace['zero_blocks'].reshape(-1), threads=(self.batch_size * self.ncomponent,), group_size=(tg_comp,))
        self._factorized = True
        return workspace['factor_status'][:, :self.ncomponent]

    def solve_factored_device(self, rhs, *, rhs_low=None):
        """Apply retained component factors to a new fixed-capacity RHS batch."""
        torch = self._torch
        if not self._factorized:
            raise RuntimeError('component factors are unavailable; call factorize_device first')
        if not isinstance(rhs, torch.Tensor) or rhs.ndim != 3 or tuple(rhs.shape) != (self.batch_size, self.rhs_capacity, self.nv) or (rhs.dtype != torch.float32) or (rhs.device.type != 'mps') or (not rhs.is_contiguous()):
            raise ValueError('rhs must be contiguous float32 MPS [batch,rhs_capacity,nv]')
        rhs_low, full_rhs_low = self._validate_rhs_low(rhs_low)
        self._dims[5] = int(full_rhs_low)
        self._phase.fill_(1)
        output, output_low, status, workspace = (self._workspace['output'], self._workspace['output_low'], self._workspace['status'], self._workspace)
        output.zero_()
        output_low.zero_()
        tg_comp = min(64, max(self.batch_size * self.ncomponent, 1))
        if self.ncomponent:
            self._library.factor_apply_components(workspace['retained_matrix'].reshape(-1), self._workspace['zero_blocks'].reshape(-1), rhs.reshape(-1), workspace['factor_dof_mask'].reshape(-1), self._component_layout, workspace['factor'], output.reshape(-1), status.reshape(-1), self._dims, self._workspace['retained_diagonal_add'].reshape(-1), self._allow_indefinite, self._phase, workspace['factor_status'].reshape(-1), output_low.reshape(-1), rhs_low.reshape(-1), workspace['all_world_mask'], self._workspace['retained_matrix_low'].reshape(-1), self._workspace['zero_blocks'].reshape(-1), threads=(self.batch_size * self.ncomponent,), group_size=(tg_comp,))
        return (output[:, :, :self.nv], status[:, :self.ncomponent])

    def solve_factored_vector_device(self, rhs, *, rhs_low=None):
        """Apply retained factors to one canonical ``[batch,nv]`` RHS.

    This fixed single-vector path lets restarted or full GMRES reuse the same
    factorization without requiring its Krylov dimension to fit the caller's
    row-batch RHS capacity.
    """
        torch = self._torch
        if not self._factorized:
            raise RuntimeError('component factors are unavailable; call factorize_device first')
        if not isinstance(rhs, torch.Tensor) or tuple(rhs.shape) != (self.batch_size, self.nv) or rhs.dtype != torch.float32 or (rhs.device.type != 'mps') or (not rhs.is_contiguous()):
            raise ValueError('rhs must be contiguous float32 MPS [batch,nv]')
        self._phase.fill_(1)
        if rhs_low is None:
            rhs_low = self._workspace['zero_rhs_low']
        elif not isinstance(rhs_low, torch.Tensor) or tuple(rhs_low.shape) != (self.batch_size, self.nv) or rhs_low.dtype != torch.float32 or (rhs_low.device.type != 'mps') or (not rhs_low.is_contiguous()):
            raise ValueError('rhs_low must be contiguous float32 MPS [batch,nv]')
        output = self._workspace['single_output']
        output_low = self._workspace['single_output_low']
        output.zero_()
        output_low.zero_()
        status = self._workspace['status']
        tg_comp = min(64, max(self.batch_size * self.ncomponent, 1))
        if self.ncomponent:
            self._library.factor_apply_components(self._workspace['retained_matrix'].reshape(-1), self._workspace['zero_blocks'].reshape(-1), rhs.reshape(-1), self._workspace['factor_dof_mask'].reshape(-1), self._component_layout, self._workspace['factor'], output.reshape(-1), status.reshape(-1), self._single_dims, self._workspace['retained_diagonal_add'].reshape(-1), self._allow_indefinite, self._phase, self._workspace['factor_status'].reshape(-1), output_low.reshape(-1), rhs_low.reshape(-1), self._workspace['all_world_mask'], self._workspace['retained_matrix_low'].reshape(-1), self._workspace['zero_blocks'].reshape(-1), threads=(self.batch_size * self.ncomponent,), group_size=(tg_comp,))
        return (output[:, :self.nv], status[:, :self.ncomponent])

    def merge_world_status(self, component_status, world_status, *, world_mask=None, replace=False):
        """Max-reduce component failures into the caller's per-world status.

    This is a device-only merge so a staged component solve can contribute to
    an existing transaction status without a host readback. With ``replace=True``,
    selected worlds start a fresh reduction; unselected worlds are preserved.
    """
        torch = self._torch
        if not isinstance(component_status, torch.Tensor) or tuple(component_status.shape) != (self.batch_size, self.ncomponent) or component_status.dtype != torch.int32 or (component_status.device.type != 'mps') or (not component_status.is_contiguous()):
            raise ValueError('component_status must be contiguous MPS int32 [batch,ncomponent]')
        if not isinstance(world_status, torch.Tensor) or tuple(world_status.shape) != (self.batch_size,) or world_status.dtype != torch.int32 or (world_status.device.type != 'mps') or (not world_status.is_contiguous()):
            raise ValueError('world_status must be contiguous MPS int32 [batch]')
        if world_mask is None:
            world_mask = self._workspace['all_world_mask']
        elif not isinstance(world_mask, torch.Tensor) or tuple(world_mask.shape) != (self.batch_size,) or world_mask.dtype != torch.int32 or (world_mask.device.type != 'mps') or (not world_mask.is_contiguous()):
            raise ValueError('world_mask must be contiguous MPS int32 [batch]')
        if self.ncomponent or replace:
            kernel = self._library.reduce_component_world_status if replace else self._library.merge_component_world_status
            kernel(component_status.reshape(-1), world_status, self._merge_dims, world_mask, threads=(self.batch_size,), group_size=(min(64, max(self.batch_size, 1)),))
        return world_status

    def stage_rhs_rows(self, source, target, *, rhs_index, world_mask):
        """Write only selected world RHS rows into a retained solver workspace."""
        self._row_index.fill_(int(rhs_index))
        self._library.stage_component_rhs(source.reshape(-1), target.reshape(-1), world_mask, self._row_dims, self._row_index, threads=(self.batch_size,), group_size=(1,))

    def publish_solution_rows(self, source, source_low, target, target_low, *, rhs_index, world_mask):
        """Commit one paired solved RHS without touching unselected worlds."""
        self._row_index.fill_(int(rhs_index))
        self._library.publish_component_solution(source.reshape(-1), source_low.reshape(-1), target.reshape(-1), target_low.reshape(-1), world_mask, self._row_dims, self._row_index, threads=(self.batch_size,), group_size=(1,))

    def _validate_diagonal_add(self, diagonal_add):
        torch = self._torch
        if diagonal_add is None:
            diagonal_add = self._workspace['diagonal_add']
            diagonal_add.zero_()
        elif not isinstance(diagonal_add, torch.Tensor) or tuple(diagonal_add.shape) != (self.batch_size, self.nv) or diagonal_add.dtype != torch.float32 or (diagonal_add.device.type != 'mps') or (not diagonal_add.is_contiguous()):
            raise ValueError('diagonal_add must be contiguous float32 MPS [batch,nv]')
        return diagonal_add

    def build_euler_diagonal_device(self, q_deriv, timestep, *, dof_ids=None, counts=None):
        """Build awake ``dt*qDeriv`` entries admitted by pinned ``mj_EulerSkip``."""
        torch = self._torch
        if not self._has_euler_damping_mask:
            raise ValueError('Euler diagonal needs euler_damping_dofs when model metadata does not include the pinned eligibility inputs')
        if not isinstance(q_deriv, torch.Tensor) or tuple(q_deriv.shape) != (self.batch_size, self.nv) or q_deriv.dtype != torch.float32 or (q_deriv.device.type != 'mps') or (not q_deriv.is_contiguous()):
            raise ValueError('q_deriv must be contiguous float32 MPS [batch,nv]')
        if isinstance(timestep, (bool, np.bool_)) or not isinstance(timestep, (int, float, np.integer, np.floating)) or (not np.isfinite(timestep)) or (float(timestep) <= 0):
            raise ValueError('timestep must be finite and positive')
        if dof_ids is None:
            dof_ids, counts = (self._all_dof_ids, self._all_counts)
        if not isinstance(dof_ids, torch.Tensor) or tuple(dof_ids.shape) != (self.batch_size, max(self.nv, 1)) or dof_ids.dtype != torch.int32 or (dof_ids.device.type != 'mps') or (not dof_ids.is_contiguous()):
            raise ValueError('dof_ids must be contiguous MPS int32 [batch,max(nv,1)]')
        if not isinstance(counts, torch.Tensor) or tuple(counts.shape) != (self.batch_size, 3) or counts.dtype != torch.int32 or (counts.device.type != 'mps') or (not counts.is_contiguous()):
            raise ValueError('counts must be contiguous MPS int32 [batch,3]')
        self._euler_dt.fill_(float(timestep))
        output = self._workspace['diagonal_add']
        output.zero_()
        if self.nv:
            self._library.build_euler_damping_diagonal(dof_ids.reshape(-1), counts.reshape(-1), self._euler_damping_mask, q_deriv.reshape(-1), output.reshape(-1), self._dims, self._euler_dt, self._workspace['all_world_mask'], threads=(self.batch_size,), group_size=(1,))
        return output[:, :self.nv]

    def run_mass_matvec_device(self, mass_blocks, vector, *, dof_ids=None, counts=None, tendon_armature_blocks=None, diagonal_add=None, mass_blocks_low=None, tendon_armature_blocks_low=None):
        """Apply the exact compiled sparse mass operator to one vector per world.

    This operator is a reusable primitive for future acceleration-space CG/
    Newton work. Its presence does not claim that those solver paths consume
    sparse storage yet.
    """
        torch = self._torch
        if not isinstance(mass_blocks, torch.Tensor) or tuple(mass_blocks.shape) != (self.batch_size, self.nnz) or mass_blocks.dtype != torch.float32 or (mass_blocks.device.type != 'mps') or (not mass_blocks.is_contiguous()):
            raise ValueError('mass_blocks must be contiguous float32 MPS [batch,nnz]')
        if not isinstance(vector, torch.Tensor) or tuple(vector.shape) != (self.batch_size, self.nv) or vector.dtype != torch.float32 or (vector.device.type != 'mps') or (not vector.is_contiguous()):
            raise ValueError('vector must be contiguous float32 MPS [batch,nv]')
        if dof_ids is None:
            dof_ids, counts = (self._all_dof_ids, self._all_counts)
        if not isinstance(dof_ids, torch.Tensor) or tuple(dof_ids.shape) != (self.batch_size, max(self.nv, 1)) or dof_ids.dtype != torch.int32 or (dof_ids.device.type != 'mps') or (not dof_ids.is_contiguous()):
            raise ValueError('dof_ids must be contiguous MPS int32 [batch,max(nv,1)]')
        if not isinstance(counts, torch.Tensor) or tuple(counts.shape) != (self.batch_size, 3) or counts.dtype != torch.int32 or (counts.device.type != 'mps') or (not counts.is_contiguous()):
            raise ValueError('counts must be contiguous MPS int32 [batch,3]')
        if tendon_armature_blocks is None:
            tendon_armature_blocks = self._workspace['zero_blocks'][:self.batch_size * self.nnz].reshape(self.batch_size, self.nnz)
        elif not isinstance(tendon_armature_blocks, torch.Tensor) or tuple(tendon_armature_blocks.shape) != (self.batch_size, self.nnz) or tendon_armature_blocks.dtype != torch.float32 or (tendon_armature_blocks.device.type != 'mps') or (not tendon_armature_blocks.is_contiguous()):
            raise ValueError('tendon_armature_blocks must be contiguous float32 MPS [batch,nnz]')
        mass_blocks_low, tendon_armature_blocks_low = self._validate_mass_lows(mass_blocks_low, tendon_armature_blocks_low)
        diagonal_add = self._validate_diagonal_add(diagonal_add)
        output = self._workspace['matvec_output']
        output.zero_()
        if self.nv:
            self._library.build_dof_awake_mask(dof_ids.reshape(-1), counts.reshape(-1), self._workspace['dof_mask'].reshape(-1), self._dims, self._workspace['all_world_mask'], threads=(self.batch_size,), group_size=(1,))
        if self.ncomponent:
            self._library.apply_component_mass(mass_blocks.reshape(-1), tendon_armature_blocks.reshape(-1), vector.reshape(-1), self._workspace['dof_mask'].reshape(-1), self._component_layout, output.reshape(-1), self._dims, diagonal_add.reshape(-1), self._workspace['all_world_mask'], mass_blocks_low.reshape(-1), tendon_armature_blocks_low.reshape(-1), threads=(self.batch_size * self.ncomponent,), group_size=(1,))
        return output[:, :self.nv]

    def run_mass_matvec_pair_device(self, mass_blocks, vector_hi, vector_low, *, dof_ids=None, counts=None, tendon_armature_blocks=None, diagonal_add=None, world_mask=None, mass_blocks_low=None, tendon_armature_blocks_low=None):
        """Apply the compiled mass map to a two-word vector without collapsing.

    The returned buffers are the component solver's single-RHS pair scratch;
    callers that keep the values across another component solve must clone
    them first.
    """
        torch = self._torch
        shape = (self.batch_size, self.nv)
        for name, value in (('vector_hi', vector_hi), ('vector_low', vector_low)):
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != torch.float32 or (value.device.type != 'mps') or (not value.is_contiguous()):
                raise ValueError(f'{name} must be contiguous float32 MPS {shape}')
        if not isinstance(mass_blocks, torch.Tensor) or tuple(mass_blocks.shape) != (self.batch_size, self.nnz) or mass_blocks.dtype != torch.float32 or (mass_blocks.device.type != 'mps') or (not mass_blocks.is_contiguous()):
            raise ValueError('mass_blocks must be contiguous float32 MPS [batch,nnz]')
        if dof_ids is None:
            dof_ids, counts = (self._all_dof_ids, self._all_counts)
        if not isinstance(dof_ids, torch.Tensor) or tuple(dof_ids.shape) != (self.batch_size, max(self.nv, 1)) or dof_ids.dtype != torch.int32 or (dof_ids.device.type != 'mps') or (not dof_ids.is_contiguous()):
            raise ValueError('dof_ids must be contiguous MPS int32 [batch,max(nv,1)]')
        if not isinstance(counts, torch.Tensor) or tuple(counts.shape) != (self.batch_size, 3) or counts.dtype != torch.int32 or (counts.device.type != 'mps') or (not counts.is_contiguous()):
            raise ValueError('counts must be contiguous MPS int32 [batch,3]')
        if tendon_armature_blocks is None:
            tendon_armature_blocks = self._workspace['zero_blocks'][:self.batch_size * self.nnz].reshape(self.batch_size, self.nnz)
        elif not isinstance(tendon_armature_blocks, torch.Tensor) or tuple(tendon_armature_blocks.shape) != (self.batch_size, self.nnz) or tendon_armature_blocks.dtype != torch.float32 or (tendon_armature_blocks.device.type != 'mps') or (not tendon_armature_blocks.is_contiguous()):
            raise ValueError('tendon_armature_blocks must be contiguous float32 MPS')
        if world_mask is None:
            world_mask = self._workspace['all_world_mask']
        elif not isinstance(world_mask, torch.Tensor) or tuple(world_mask.shape) != (self.batch_size,) or world_mask.dtype != torch.int32 or (world_mask.device.type != 'mps') or (not world_mask.is_contiguous()):
            raise ValueError('world_mask must be contiguous MPS int32 [batch]')
        mass_blocks_low, tendon_armature_blocks_low = self._validate_mass_lows(mass_blocks_low, tendon_armature_blocks_low)
        diagonal_add = self._validate_diagonal_add(diagonal_add)
        if self.nv:
            self._library.build_dof_awake_mask(dof_ids.reshape(-1), counts.reshape(-1), self._workspace['dof_mask'].reshape(-1), self._dims, world_mask, threads=(self.batch_size,), group_size=(1,))
        high, low = (self._workspace['single_output'], self._workspace['single_output_low'])
        if self.ncomponent:
            self._library.apply_component_mass_pair(mass_blocks.reshape(-1), tendon_armature_blocks.reshape(-1), vector_hi.reshape(-1), vector_low.reshape(-1), self._workspace['dof_mask'].reshape(-1), self._component_layout, high.reshape(-1), low.reshape(-1), self._dims, diagonal_add.reshape(-1), world_mask, mass_blocks_low.reshape(-1), tendon_armature_blocks_low.reshape(-1), threads=(self.batch_size * self.ncomponent,), group_size=(1,))
        return (high[:, :self.nv], low[:, :self.nv])
