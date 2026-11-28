"""Private metadata-only static variants of original validation source tables.

Original numerical validators remain unchanged and still execute normally.
Baseline operation_source_plans.py SHA256 6e9a870832ba5505e6541ca27b936a4abb069dd64cbee1d7793929debf2aab2e
"""
from mujoco_metal.operation_source_plans import SourcePlanIncomplete
from mujoco_metal.capacity import CapacityLimits

class StaticValidationSources:

    def simple_validation_sources(self, schema):
        """Original explicit conversion/copy families; not total HOST peak.

        Shapes/dtypes derive solely from complete source input declarations.
        Complex precision/linalg/ufunc and CPU-backend/metadata temporaries
        remain separately uncomposed and keep the entire entry unsupported.
        """
        import math
        source = {row[0]: row for row in schema['input_array_declarations']}
        rows = []

        def add(label, shape, dtype, operation, alias=None):
            width = {'float64': 8, 'float32': 4, 'int32': 4, 'bool': 1}[dtype]
            rows.append((label, shape, dtype, math.prod(shape) * width, operation, alias))

        def outer(label, copied):
            shape = source[label][1]
            add(label + '.original_float64', shape, 'float64', 'original_np_asarray_cast')
            add(label + '.original_float32', shape, 'float32', 'original_np_asarray_cast')
            if copied:
                add(label + '.original_checked_copy', shape, 'float32', 'original_ndarray_copy')
            for suffix in ('float64', 'float32'):
                add(label + '.' + suffix + '.finite', shape, 'bool', 'original_np_isfinite')
                add(label + '.' + suffix + '.all', (), 'bool', 'original_np_all_result')
        outer('snapshot.sensordata_low', True)
        for label in source:
            if label.startswith(('held.', 'native_state.')):
                outer(label, True)
        flags = source['snapshot.energy_computed'][1]
        add('flags.eager_default', flags, 'int32', 'original_np_zeros_default_evaluated_with_present_key')
        add('flags.checked_copy', flags, 'int32', 'original_astype_copy')
        status = source['snapshot.sensor_plugin_status'][1]
        add('diagnostic_status.checked_copy', status, 'int32', 'original_astype_copy')
        for phase in ('CPU_validation', 'MPS_state_restore'):
            for name in ('qpos', 'qvel', 'qacc', 'time'):
                shape = source['device.' + name][1]
                add(phase + '.' + name + '.host_values_copy', shape, 'float32', 'original_ndarray_copy')
                add(phase + '.' + name + '.finite', shape, 'bool', 'original_np_isfinite')
                add(phase + '.' + name + '.all', (), 'bool', 'original_np_all_result')
            for name in ('status', 'warning_number', 'warning_lastinfo', 'row_reset_epoch'):
                shape = source['device.' + name][1]
                add(phase + '.' + name + '.upload_HOST_copy', shape, 'int32', 'original_ndarray_copy')
            shape = source['device.precision_words'][1]
            add(phase + '.precision_words.validation_copy', shape, 'float32', 'original_validate_residuals_raw_copy')
        return dict(source_complete=False, source_simple_array_terms=tuple(rows), simple_family_total_allocation_payload_bytes=sum((row[3] for row in rows)), CPU_as_tensor_alias_policy='original CPU restore views share validated NumPy buffers; source ownership transfer required, no double data charge', remaining=('all precision/triple-word/linalg/ufunc internal data and scalar/helper allocations', 'all prefix scalar/range/status predicates and callback HOST validation', 'CPU RetainedState fallback and Torch internal scalar/copy auxiliaries', 'Python/container/array wrapper metadata and all original error lifetimes'), complete_HOST_bound=False, whole_entry_eligible=False)

    def precision_validation_sources(self, schema, sim, state):
        """Original explicit precision/norm/CPU data source families only.

            This describes existing work and never computes numerical values.
            Masked cardinality is source-bounded, not replaced with a new iterate.
            Library iterator/transfer/scalar-wrapper metadata and error/lifetimes
            still prevent a complete entry Plan or native activation.
            """
        import math
        import numpy as np
        import mujoco
        if np.__version__ != '2.5.3' or np.version.git_revision != 'dd88c0c19b54ad9ed3533224221285bf0873249a':
            raise SourcePlanIncomplete('original precision validation NumPy source route not composed')
        source = {row[0]: row for row in schema['input_array_declarations']}
        b, nq = source['device.qpos'][1]
        bv, nv = source['device.qvel'][1]
        if bv != b or type(b) is not int or b < 1 or (b != state.batch_size) or (sim._coupled_constraints is not None) or (b > (sim.limits or CapacityLimits()).max_batch) or (nq != 0) or (nv != 0):
            raise SourcePlanIncomplete('precision validation original input source dimensions differ')
        rows, aliases = ([], [])

        def add(label, shape, dtype, operation, cardinality='exact_source_shape', domain='HOST_NumPy'):
            size = math.prod(shape) * {'float64': 8, 'float32': 4, 'int32': 4, 'bool': 1}[dtype]
            rows.append((label, shape, dtype, size, operation, cardinality, domain))

        def finite(label, shape):
            add(label + '.finite', shape, 'bool', 'original_isfinite')
            add(label + '.finite_all', (), 'bool', 'original_all_result')

        def split(label, shape):
            finite(label, shape)
            add(label + '.magnitude', shape, 'float64', 'original_abs')
            add(label + '.magnitude_range', shape, 'bool', 'original_compare_f32_max')
            add(label + '.range_any', (), 'bool', 'original_any_result')
            for word in ('high', 'low', 'tail'):
                add(label + '.' + word + '.f32', shape, 'float32', 'original_astype_copy')
                add(label + '.' + word + '.f64', shape, 'float64', 'original_astype_copy')
            for result in ('first', 'second', 'final_remainder'):
                add(label + '.' + result, shape, 'float64', 'original_subtract')
            add(label + '.exact_mask', shape, 'bool', 'original_equal_zero')
            add(label + '.exact_all', (), 'bool', 'original_all_result')
            aliases.append((label + '.input_asarray_reshape', label + '.input', 'same_float64_data'))

        def packed(label):
            for name, width in (('qpos', nq), ('qvel', nv)):
                shape = (b, width)
                part = label + '.' + name
                split(part + '.triple_word_admission', shape)
                add(part + '.high.f32', shape, 'float32', 'original_astype_copy')
                add(part + '.high.f64', shape, 'float64', 'original_astype_copy')
                add(part + '.low.remainder', shape, 'float64', 'original_subtract')
                add(part + '.low.f32', shape, 'float32', 'original_astype_copy')
                add(part + '.tail.first_remainder', shape, 'float64', 'original_subtract')
                add(part + '.tail.low.f64', shape, 'float64', 'original_astype_copy')
                add(part + '.tail.second_remainder', shape, 'float64', 'original_subtract')
                add(part + '.tail.f32', shape, 'float32', 'original_astype_copy')
            add(label + '.planes_concatenate', (b, 2 * nq + 2 * nv), 'float32', 'original_concatenate')

        def norm(label, dtype):
            aliases.append((label + '.conjugate', label + '.input', 'same_real_data'))
            add(label + '.squared', (b, 4), dtype, 'original_real_multiply')
            add(label + '.reduce', (b,), dtype, 'original_add_reduce_axis1')
            add(label + '.sqrt', (b,), dtype, 'original_sqrt')
            add(label + '.finite', (b,), 'bool', 'original_isfinite')
            add(label + '.not_finite', (b,), 'bool', 'original_invert')
            add(label + '.not_finite_any', (), 'bool', 'original_any_result')
            add(label + '.minus_one', (b,), dtype, 'original_subtract_python_int')
            add(label + '.absolute', (b,), dtype, 'original_abs')
            add(label + '.range_mask', (b,), 'bool', 'original_compare_original_quat_tolerance')
            add(label + '.range_any', (), 'bool', 'original_any_result')
        joint_types = state._model.jnt_type
        if len(joint_types) != state._model.njnt:
            raise SourcePlanIncomplete('precision quaternion compiled joint metadata differs')
        quaternions = tuple((index for index, kind in enumerate(joint_types) if int(kind) in (int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL))))
        for phase in ('CPU_validation', 'MPS_state_restore'):
            root = phase + '.validate_residuals'
            finite(root + '.raw_words', (b, 2 * nq + 2 * nv))
            for name, width in (('qpos', nq), ('qvel', nv)):
                shape = (b, width)
                label = root + '.' + name
                for item in ('high_f64', 'low_word_f64', 'first_sum', 'tail_word_f64', 'represented'):
                    add(label + '.' + item, shape, 'float64', 'original_cast_or_add')
                finite(label + '.represented', shape)
                for item in ('represented_zero', 'high_zero', 'exact_zero'):
                    add(label + '.' + item, shape, 'bool', 'original_zero_compare_or_and')
                add(label + '.masked_high_upper', (math.prod(shape),), 'float32', 'original_boolean_subscript', '0 <= K <= source_elements')
                add(label + '.copysign_upper', (math.prod(shape),), 'float32', 'original_copysign_python_zero', '0 <= K <= source_elements')
                add(label + '.projection_f32', shape, 'float32', 'original_astype_copy')
                add(label + '.projection_equal', shape, 'bool', 'original_array_equal_elementwise')
                add(label + '.projection_all', (), 'bool', 'original_all_result')
                aliases.append((label + '.uint32_views', label + '.projection_f32_and_high', 'same_itemsize_view_no_data_copy'))
            packed(root + '.pack_residuals')
            add(root + '.canonical_words_equal', (b, 2 * nq + 2 * nv), 'bool', 'original_array_equal_elementwise')
            add(root + '.canonical_words_all', (), 'bool', 'original_all_result')
            aliases.append((root + '.raw_copy_charge', phase + '.precision_words.validation_copy', 'already_charged_in_simple_family'))
            for joint in quaternions:
                norm(phase + '.projected_quat.' + str(joint), 'float32')
                norm(phase + '.represented_quat.' + str(joint), 'float64')
            for name in ('status', 'warning_number', 'warning_lastinfo', 'row_reset_epoch'):
                shape = source['device.' + name][1]
                for side in ('lower', 'upper'):
                    add(phase + '.' + name + '.' + side, shape, 'bool', 'original_range_compare')
                    add(phase + '.' + name + '.' + side + '_any', (), 'bool', 'original_any_result')
            add(phase + '.time.negative', source['device.time'][1], 'bool', 'original_time_less_zero')
            add(phase + '.time.negative_any', (), 'bool', 'original_any_result')
        flag_shape = source['snapshot.energy_computed'][1]
        for name in ('not_zero', 'not_one', 'and'):
            add('energy_flags.' + name, flag_shape, 'bool', 'original_flags_predicate')
        add('energy_flags.any', (), 'bool', 'original_any_result')
        add('energy_flags.computed_without_energy_any', (), 'bool', 'original_any_result')
        status_shape = source['snapshot.sensor_plugin_status'][1]
        for side in ('lower', 'upper'):
            add('diagnostic_status.' + side, status_shape, 'bool', 'original_range_compare')
            add('diagnostic_status.' + side + '_any', (), 'bool', 'original_any_result')
        for name, width in (('qpos', nq), ('qvel', nv)):
            add('CPU_reconcile.' + name + '.changed', (b, width), 'bool', 'original_Torch_int32_view_ne', domain='CPU_Torch')
            add('CPU_reconcile.' + name + '.row_any', (b,), 'bool', 'original_Torch_any_dim1', domain='CPU_Torch')
            add('CPU_reconcile.' + name + '.where_scalar', (), 'float32', 'original_Torch_scalar_tensor', domain='CPU_Torch')
            add('CPU_reconcile.' + name + '.where_result', (b, 2 * width), 'float32', 'original_Torch_where_result', domain='CPU_Torch')
        return dict(source_complete=False, explicit_validation_data_upper_rows=tuple(rows), source_data_aliases=tuple(aliases), typed_family_total_allocation_upper_bytes=sum((row[3] for row in rows)), quaternion_joint_source_indices=quaternions, masked_cardinality='Pinned bool-subscript output owns K elements with same source dtype; source upper K<=N, no integer-coordinate tensor or changed source mask.', NumPy_forward_readset_required=True, CPU_and_NumPy_iterator_wrapper_scalar_cache_error_lifetime_complete=False, remaining=('NpyIter/ufunc transfer/scalar and wrapper/helper/finfo cache metadata', 'CPU Torch iterator/reduction/copy/fill helpers and complete error ownership', 'independent lifecycle program/attribute/container schema and checked error atomicity', 'complete MPS backend/address/current-stale-new/export/pending/error/queue join'), complete_HOST_bound=False, whole_entry_eligible=False)
