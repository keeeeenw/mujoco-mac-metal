"""Source-derived constructor terms; private, incomplete and unactivated.

This compiles existing source counters from the actual compiled model and
originally selected work policy. It never selects numerical work, creates a
Tensor, or treats a capacity envelope as an allocation/operation peak.
The result is a component of the semantic factory, not an OperationPlan.
"""
from dataclasses import dataclass
import numbers
from mujoco_metal.capacity import cp4_writer_trace_suffix_words
_ORIGINAL013_STATE_RESTORE_SOURCE_SITES = (('restore.state.as_tensor.source_1308_27', 'as_tensor', ('_precision', 'words'), 'float32', 'both', ()), ('restore.state.as_tensor.source_1310_19', 'as_tensor', ('_qpos',), 'float32', 'both', ()), ('restore.state.as_tensor.source_1310_96', 'as_tensor', ('_qvel',), 'float32', 'both', ()), ('restore.state.as_tensor.source_1310_173', 'as_tensor', ('_qacc',), 'float32', 'both', ()), ('restore.state.as_tensor.source_1310_250', 'as_tensor', ('_time',), 'float32', 'both', ()), ('restore.state.as_tensor.source_1310_327', 'as_tensor', ('_status',), 'int32', 'both', ()), ('restore.state.as_tensor.source_1310_439', 'as_tensor', ('_warning_number',), 'int32', 'both', ()), ('restore.state.as_tensor.source_1310_534', 'as_tensor', ('_warning_lastinfo',), 'int32', 'both', ()), ('restore.state.as_tensor.source_1314_36', 'as_tensor', ('_row_reset_epoch',), 'int32', 'full', ()), ('restore.state.as_tensor.source_1316_34', 'as_tensor', ('_eq_active',), 'int32', 'full', (('_eq_active',),)), ('restore.state.as_tensor.source_1318_29', 'as_tensor', ('_mpos',), 'float32', 'full', (('_mpos',),)), ('restore.state.as_tensor.source_1319_30', 'as_tensor', ('_mquat',), 'float32', 'full', (('_mpos',),)), ('restore.state.as_tensor.source_1321_28', 'as_tensor', ('_act',), 'float32', 'full', (('_act',),)), ('restore.state.as_tensor.source_1323_20', 'as_tensor', ('@selection',), 'int64', 'selected', ()), ('restore.state.selected.source_1324_43', 'selected', ('_precision', 'words'), 'float32', 'selected', ()), ('restore.state.selected.source_1325_32', 'selected', ('_qpos',), 'float32', 'selected', ()), ('restore.state.selected.source_1326_32', 'selected', ('_qvel',), 'float32', 'selected', ()), ('restore.state.selected.source_1327_32', 'selected', ('_qacc',), 'float32', 'selected', ()), ('restore.state.selected.source_1328_32', 'selected', ('_time',), 'float32', 'selected', ()), ('restore.state.selected.source_1329_34', 'selected', ('_status',), 'int32', 'selected', ()), ('restore.state.selected.source_1330_42', 'selected', ('_warning_number',), 'int32', 'selected', ()), ('restore.state.selected.source_1331_44', 'selected', ('_warning_lastinfo',), 'int32', 'selected', ()), ('restore.state.as_tensor.source_1332_43', 'as_tensor', ('_row_reset_epoch',), 'int32', 'selected', ()), ('restore.state.selected.source_1332_43', 'selected', ('_row_reset_epoch',), 'int32', 'selected', ()), ('restore.state.as_tensor.source_1334_41', 'as_tensor', ('_eq_active',), 'int32', 'selected', (('_eq_active',),)), ('restore.state.selected.source_1334_41', 'selected', ('_eq_active',), 'int32', 'selected', (('_eq_active',),)), ('restore.state.as_tensor.source_1336_36', 'as_tensor', ('_mpos',), 'float32', 'selected', (('_mpos',),)), ('restore.state.selected.source_1336_36', 'selected', ('_mpos',), 'float32', 'selected', (('_mpos',),)), ('restore.state.as_tensor.source_1337_37', 'as_tensor', ('_mquat',), 'float32', 'selected', (('_mpos',),)), ('restore.state.selected.source_1337_37', 'selected', ('_mquat',), 'float32', 'selected', (('_mpos',),)), ('restore.state.as_tensor.source_1339_35', 'as_tensor', ('_act',), 'float32', 'selected', (('_act',),)), ('restore.state.selected.source_1339_35', 'selected', ('_act',), 'float32', 'selected', (('_act',),)))
_ORIGINAL013_RESTORE_PROGRAM_SITES = (((), 'simulation', 'MetalSimulation', False), (('limits',), 'capacity', 'CapacityLimits', True), (('profile',), 'stepping', 'SteppingProfile', False), (('profile', 'execution_plan'), 'stepping', 'ExecutionPlan', False), (('_state',), 'device_state', 'DeviceState', False), (('_state', '_model'), 'model', 'ModelDescriptor', False), (('_state', 'profile'), 'stepping', 'SteppingProfile', False), (('_state', 'profile', 'execution_plan'), 'stepping', 'ExecutionPlan', False), (('_state', '_precision'), 'retained_state', 'RetainedState', False), (('_forward_stages',), 'forward_stages', 'ForwardStageCoordinator', False), (('_smooth',), 'smooth_metal', 'MetalSmoothDynamics', False), (('_smooth', 'model'), 'model', 'ModelDescriptor', False), (('_smooth', '_fk'), 'metal_kinematics', 'MetalKinematics', False), (('_smooth', '_fk', 'model'), 'model', 'ModelDescriptor', False), (('_smooth', '_source_rigid'), 'source_rigid', 'SourceRigidDynamics', False), (('_smooth', '_source_rigid', 'model'), 'model', 'ModelDescriptor', False), (('_passive',), 'passive', 'MetalPassiveForces', False), (('_passive', '_meta'), 'passive', 'PassiveForceModel', False), (('_passive', '_descriptor'), 'model', 'ModelDescriptor', False), (('_passive', '_fk'), 'metal_kinematics', 'MetalKinematics', False), (('_passive', '_fk', 'model'), 'model', 'ModelDescriptor', False), (('_solver',), 'smooth_solve', 'MetalDenseSolve', False), (('_integrator',), 'integration', 'MetalEulerIntegration', False), (('_integrator', 'model'), 'model', 'ModelDescriptor', False), (('_history_program',), 'history', 'DeviceHistory', False), (('_islands',), 'islands', 'IslandManager', False), (('_islands', 'partition'), 'islands', 'IslandPartition', False), (('_coupled_constraints',), 'coupled_constraints', 'MetalCoupledConstraints', False), (('_coupled_constraints', 'limits'), 'capacity', 'CapacityLimits', False), (('_coupled_constraints', 'descriptor'), 'coupled_constraints', 'CoupledConstraintDescriptor', False), (('_coupled_constraints', 'descriptor', 'solver_settings'), 'coupled_constraints', 'CoupledSolverSettings', False), (('_coupled_constraints', 'solver_settings'), 'coupled_constraints', 'CoupledSolverSettings', False), (('_coupled_constraints', '_jacobian_layout'), 'constraint_jacobian', 'PackedJacobianLayout', False), (('_coupled_constraints', '_pair_compaction'), 'row_compaction', 'CompactionWorkspace', False), (('_coupled_constraints', '_pair_compaction', 'output'), 'row_compaction', 'CompactionMap', False), (('_coupled_constraints', '_slot_compaction'), 'row_compaction', 'CompactionWorkspace', False), (('_coupled_constraints', '_slot_compaction', 'output'), 'row_compaction', 'CompactionMap', False), (('_coupled_constraints', '_empty_slot_map'), 'row_compaction', 'CompactionMap', False), (('_coupled_constraints', '_active_contact_link_workspace'), 'active_contact_links', 'ActiveContactLinkWorkspace', False), (('_active_contact_link_workspace',), 'active_contact_links', 'ActiveContactLinkWorkspace', False), (('_forward_stages', '_record'), 'forward_stages', 'ForwardStageRecord', True), (('_forward_stages', '_record', 'stage'), 'forward_stages', 'ForwardStage', True), (('_bundled_plugin_model',), 'bundled_plugins', 'BundledPluginModel', True))
_ORIGINAL013_RESTORE_PROGRAM_FIELDS = (('active_contact_links', 'ActiveContactLinkWorkspace', ('_world_mask', 'batch', 'capacity', 'contact_dims', 'device', 'dims', 'equality_active0', 'equality_active_default', 'equality_activity_ids', 'equality_trees', 'links', 'ncontacts', 'neq', 'nequality_links', 'npairs', 'overflow', 'pair_contact_offset', 'pair_trees')), ('capacity', 'CapacityLimits', ('gmres_krylov_dimension', 'gmres_max_iterations', 'max_batch', 'max_nv', 'max_pairs', 'max_rows', 'max_slots', 'memory_budget_bytes')), ('constraint_jacobian', 'PackedJacobianLayout', ('columns_offset', 'mode', 'nnz', 'nr', 'nv', 'paired', 'rowptr_offset', 'stride_words', 'values_offset')), ('coupled_constraints', 'CoupledConstraintDescriptor', ('body_invweight0', 'body_invweight0_low', 'body_jntadr', 'body_jntnum', 'body_parentid', 'condim', 'cone_type', 'contact_condim', 'contact_condim_packed', 'contact_friction', 'contact_solreffriction', 'dense_path', 'disableflags', 'dof_frictionloss', 'dof_invweight0', 'dof_invweight0_low', 'dof_sol_params', 'eq_active0', 'eq_data', 'eq_obj', 'eq_objtype', 'eq_row_ids', 'eq_rowadr', 'eq_rownum', 'eq_sol_params', 'eq_type', 'flex_contact_base', 'flex_contact_descriptor', 'friction', 'gap', 'geom1', 'geom2', 'geom_bodyid', 'geom_rbound', 'geom_size', 'geom_type', 'impratio', 'iterations', 'jacobian_kind', 'jacobian_pattern', 'joint_dofadr', 'joint_limited', 'joint_margin', 'joint_qposadr', 'joint_range', 'joint_sol_params', 'joint_type', 'line_search_iterations', 'line_search_tolerance', 'margin', 'mean_inertia', 'mesh_hull', 'mesh_hull_info', 'n_eq_rows', 'n_flex_contact_rows', 'nbody', 'nc', 'ncontacts_max', 'neq', 'ngeom', 'njnt', 'noslip_iterations', 'noslip_tolerance', 'npairs', 'nq', 'nr', 'nr_joint', 'nsite', 'ntendon', 'nv', 'pair_const_lo', 'pair_const_tail', 'pair_contact_offset', 'pair_margin_source_words', 'pair_max_contacts', 'qpos0', 'radius1', 'radius2', 'refsafe', 'solimp', 'solref', 'solreffriction', 'solver_settings', 'solver_type', 'ten_base', 'ten_friction_rows', 'ten_frictionloss', 'ten_invweight0', 'ten_length0', 'ten_length_map', 'ten_limit_rows', 'ten_limited', 'ten_margin', 'ten_moment_map', 'ten_range', 'ten_solimp_fri', 'ten_solimp_lim', 'ten_solref_fri', 'ten_solref_lim', 'timestep', 'tolerance')), ('coupled_constraints', 'CoupledSolverSettings', ('adaptive_max_iterations', 'effective_iterations', 'effective_tolerance', 'max_refinement_sweeps', 'metric', 'requested_iterations', 'requested_tolerance')), ('coupled_constraints', 'MetalCoupledConstraints', ('_ActiveContactLinkWorkspace', '_CompactionWorkspace', '_active_contact_link_workspace', '_aref_low_debug_offset', '_assembly_generation', '_base_debug_stride', '_block_workspace_offset', '_broadphase_kernel', '_broadphase_lib', '_candidate_generation_epoch', '_candidate_generation_token', '_capture_position_context_kernel', '_clear_contact_pair_counts', '_common_ccd_hfield_mesh_kernel', '_common_ccd_hfield_mesh_requested', '_common_ccd_layout', '_common_ccd_mesh_hull', '_common_ccd_mesh_hull_info', '_common_ccd_requested', '_common_ccd_rigid_kernel', '_common_ccd_rigid_requested', '_component_mass_storage', '_component_operator_armature_offset', '_component_operator_layout_device', '_component_operator_layout_offset', '_component_operator_layout_words', '_component_operator_ncomponent', '_component_operator_nnz', '_constants', '_contact_capsule_box_producer', '_contact_generic_producer', '_contact_jacobian_low_kernel', '_contact_kernel', '_contact_mesh_sdf_producer', '_contact_plane_convex_producer', '_contact_sdf_descent_prepare', '_contact_sdf_finalize_producer', '_contact_sdf_line_search', '_contact_sdf_phase_reset', '_contact_sdf_publish_contact', '_contact_sdf_publish_normal', '_contact_sdf_seed_init', '_cwt_armed', '_cwt_binding', '_cwt_instance_index', '_debug_prefix', '_debug_stride', '_device', '_empty_compaction_map', '_empty_eq_active', '_empty_slot_map', '_eq_active_default', '_equality_jacobian_offset', '_equality_kernel', '_equality_library', '_equality_tree_links', '_final_refresh_trace_armed', '_final_refresh_trace_binding', '_final_refresh_trace_extended', '_final_refresh_trace_generation', '_final_refresh_trace_route', '_flex_contact_current', '_flex_contact_link_capacity', '_flex_contact_link_offset', '_has_analytic_sdf_pairs', '_has_capsule_box_pairs', '_has_generic_contact_pairs', '_has_mesh_sdf_pairs', '_has_plane_convex_pairs', '_has_sdf_contact_pairs', '_has_source_analytic_pairs', '_has_source_plane_sphere_pairs', '_high_low_workspace_length', '_high_low_workspace_offset', '_iteration_trace_enabled', '_jacobian_layout', '_jacobian_pattern', '_last_coupled', '_library', '_line_search_iterations', '_mask_failed_candidate_worlds_kernel', '_mass_residual_offset', '_merge_flex_narrowphase_status_kernel', '_merge_sdf_narrowphase_status_kernel', '_mjmodel_ref', '_pack_component_mass_rhs', '_pair_compaction', '_pair_contact_jclear_dims', '_pair_contact_status_dims', '_pair_contact_world_mask', '_pair_tree_ids', '_position_context_epoch', '_position_context_eq_jdot_inputs_valid', '_position_context_valid', '_position_current_eq_jdot_inputs_valid', '_position_current_valid', '_position_refresh_copy_dims', '_primal_detail_components', '_primal_detail_iteration', '_primal_detail_trace_enabled', '_primal_scratch_floats', '_primal_workspace_offset', '_qacc_warmstart_offset', '_refresh_aref_low_kernel', '_refresh_equality_jdot_kernel', '_refresh_position_reference_kernel', '_regularizer_low_debug_offset', '_row_velocity_scales_cpu', '_row_velocity_scales_low_cpu', '_sdf_max_iterations', '_sdf_resource_owner', '_sdf_seed_count', '_sdf_seed_tile', '_sdf_stage_dims', '_slot_compaction', '_solve_block_kernel', '_solve_kernel', '_solver_dimension_header', '_solver_island_awake_offset', '_solver_island_core_scratch', '_solver_island_dof_tree', '_solver_island_nbody', '_solver_island_ntree', '_solver_island_row_metadata', '_tendon_kernel', '_torch', '_velocity_words_provider', '_workspace', '_world_mask_offset', '_z_workspace_offset', 'batch_size', 'descriptor', 'limits', 'solver_settings')), ('device_state', 'DeviceState', ('_act', '_add_scaled_float_rows_shader', '_clear_int_rows_shader', '_clear_rows_dims', '_clear_rows_shader', '_copy_int_rows_shader', '_copy_masked_packed_rows_shader', '_copy_packed_dims', '_copy_strided_float_rows_shader', '_device', '_eq_active', '_eq_active0', '_generation', '_history', '_history0', '_invalidate_bool_rows_shader', '_model', '_model_fingerprint', '_mpos', '_mpos0', '_mquat', '_mquat0', '_na', '_neq', '_nhistory', '_nmocap', '_npluginstate', '_nuserdata', '_on_environment_copy', '_on_eq_active_change', '_on_masked_reset', '_on_mocap_change', '_on_reset', '_on_restore', '_on_snapshot', '_on_validate_restore', '_plugin_state', '_plugin_state0', '_precision', '_precision_default', '_profile_fingerprint', '_qacc', '_qacc_warmstart', '_qpos', '_qvel', '_reset_defaults', '_reset_dims', '_reset_dummy_float', '_reset_dummy_int', '_reset_mask_i32', '_reset_shader', '_row_operation_mask_i32', '_row_reset_epoch', '_status', '_strided_copy_dims', '_time', '_torch', '_update_float_rows_shader', '_update_rows_dims', '_userdata', '_userdata0', '_warning_lastinfo', '_warning_number', '_warning_rows_dims', '_warning_rows_shader', 'batch_size', 'profile')), ('forward_stages', 'ForwardStage', ('__objclass__', '_name_', '_sort_order_', '_value_')), ('forward_stages', 'ForwardStageCoordinator', ('_epoch', '_next_token', '_owner', '_record')), ('forward_stages', 'ForwardStageRecord', ('epoch', 'generation', 'input_tensors', 'input_versions', 'mocap_pos', 'mocap_quat', 'owner', 'qpos', 'row_epochs', 'row_valid', 'stage', 'state_bindings', 'token', 'values')), ('history', 'DeviceHistory', ('_dims', '_kinds', '_library', '_meta', '_parameters', '_torch', 'batch_size', 'device', 'entries', 'nhistory', 'nsensordata', 'nu', 'reset_template', 'sensor_enabled')), ('integration', 'MetalEulerIntegration', ('_body_jntadr', '_body_jntnum', '_candidate_qpos', '_candidate_qvel', '_candidate_time', '_candidate_words', '_device', '_dims', '_dt', '_dummy_int', '_empty_input', '_joint_dofadr', '_joint_qposadr', '_joint_type', '_kernel', '_library', '_output_qpos', '_output_qvel', '_output_status', '_output_time', '_output_words', '_precision_width', '_sleep_filter', '_torch', '_velocity_modes', '_zero_acc_low', '_zero_override_words', '_zero_words', 'batch_size', 'dt', 'model', 'nbody', 'njnt', 'nq', 'nv')), ('islands', 'IslandManager', ('_stationary_steps', 'batch_size', 'device', 'island_disabled', 'model', 'partition', 'sleep_delay_steps', 'sleep_enabled', 'sleep_tolerance', 'tree_asleep')), ('islands', 'IslandPartition', ('body_tree', 'dof_tree', 'ntree', 'tree_bodies', 'tree_dof_length', 'tree_dofs', 'tree_sleep_policy')), ('metal_kinematics', 'MetalKinematics', ('_arrays', '_device', '_kernel', '_library', '_position_words_provider', '_prepare_rows_kernel', '_static_offsets', '_torch', '_workspace', 'model')), ('model', 'ModelDescriptor', ('actuator_armature', 'actuator_damping', 'actuator_dampingpoly', 'actuator_gear', 'actuator_trnid', 'actuator_trntype', 'body_dofadr', 'body_dofnum', 'body_inertia', 'body_ipos', 'body_iquat', 'body_jntadr', 'body_jntnum', 'body_mass', 'body_mocapid', 'body_parentid', 'body_pos', 'body_quat', 'body_rootid', 'body_sameframe', 'body_subtreemass', 'body_treeid', 'disableflags', 'dof_M0', 'dof_armature', 'dof_bodyid', 'dof_damping', 'dof_jntid', 'dof_parentid', 'dof_simplenum', 'geom_bodyid', 'geom_pos', 'geom_quat', 'geom_sameframe', 'geom_size', 'geom_type', 'gravity', 'jnt_axis', 'jnt_bodyid', 'jnt_dofadr', 'jnt_pos', 'jnt_qposadr', 'jnt_type', 'mass_colind', 'mass_rowadr', 'mass_rownnz', 'nbody', 'ngeom', 'njnt', 'nmass_nnz', 'nmocap', 'nq', 'nsite', 'ntendon', 'ntendon_jnnz', 'nu', 'nv', 'qpos0', 'simple_mass_signature', 'site_bodyid', 'site_pos', 'site_quat', 'site_sameframe', 'tendon_armature', 'tendon_j_colind', 'tendon_j_rowadr', 'tendon_j_rownnz', 'tendon_treeid', 'tendon_treenum')), ('passive', 'MetalPassiveForces', ('_body_gravcomp', '_body_jntadr', '_body_jntnum', '_body_mass', '_body_parentid', '_dadr', '_damp', '_damping_derivative', '_descriptor', '_device', '_dims', '_dims_base', '_dpoly', '_dummy', '_dummy_int', '_fk', '_force', '_gravcomp_dims', '_gravcomp_output', '_gravcomp_zero_wrench', '_gravity', '_jnt_actgravcomp', '_jnt_bodyid', '_kernel', '_lib', '_meta', '_projection_accumulate', '_projection_clear', '_projection_dims', '_projection_dims_base', '_projection_kernel', '_qadr', '_ref', '_sleep_filter', '_spoly', '_stiff', '_torch', '_type', '_wrench', 'batch_size', 'model')), ('passive', 'PassiveForceModel', ('_num_poly', 'body_gravcomp', 'body_mass', 'dadr', 'damperpoly', 'damping', 'disableflags', 'gravity', 'jnt_actgravcomp', 'jnt_type', 'model', 'nbody', 'njnt', 'nq', 'nv', 'qadr', 'springpoly', 'springref', 'stiffness')), ('retained_state', 'RetainedState', ('_dummy', '_kernel', '_library', '_qpos', '_qvel', '_torch', 'batch', 'dims', 'nq', 'nv', 'qpos_shadow', 'qvel_shadow', 'words')), ('row_compaction', 'CompactionMap', ('active_count', 'logical_to_packed', 'overflow', 'packed_to_logical')), ('row_compaction', 'CompactionWorkspace', ('batch', 'block_offset', 'block_sum', 'capacity', 'device', 'dims', 'local_prefix', 'logical_count', 'output')), ('simulation', 'MetalSimulation', ('_accepted_step', '_act_dot', '_act_vel', '_active_contact_link_workspace', '_actuator_plugins', '_actuator_user_plugins', '_actuator_velocity_derivative', '_actuators', '_applied_force', '_assembled_system_valid', '_body_wrench', '_bundled_plugin_model', '_cable', '_cached_act_force', '_cached_qfrc_act', '_check_qacc_low', '_combined_status', '_component_damping_deriv', '_component_mass_enabled', '_component_solution_low_vector', '_component_solution_vector', '_component_solve_rhs', '_component_solver', '_component_tendon_J', '_component_world_status', '_constraint_impedance', '_contact', '_contact_override_binding', '_control', '_coupled_constraints', '_coupled_solve_dispatches', '_damped_qvel', '_damping', '_damping_tangent', '_delay', '_effective_gmres_dimension', '_effective_gmres_iterations', '_effective_implicit', '_effective_mass', '_energy', '_energy_body_mass', '_energy_computed', '_energy_gravity', '_energy_manual', '_energy_qpos_spring', '_energy_stage', '_euler_damping_dofs', '_euler_solver', '_exact_impedance_dense_solver', '_exact_impedance_status', '_flex', '_flex_implicit', '_fluid', '_force_plugins', '_forward_position_buffers', '_forward_position_epoch', '_forward_stage_actuator_force', '_forward_stage_actuator_qvel', '_forward_stage_passive_force', '_forward_stage_raw_sensor_rollback', '_forward_stage_zero_constraint', '_forward_stages', '_geometry_distance_query', '_has_acc_sensors', '_has_contact_sensors', '_has_geomdist_sensors', '_has_ray_sensors', '_has_touch_grid_sensors', '_has_user_plugin_sensors', '_history_program', '_implicit', '_implicit_damping', '_implicitfast', '_integration_qacc_low', '_integrator', '_islands', '_joint_constraints', '_last_actuation_kin', '_last_coupled', '_last_coupled_generation', '_last_coupled_qacc_version', '_last_native_actuator_outputs', '_last_recovery_qacc_low', '_last_sensor_qacc', '_last_sensor_qacc_generation', '_last_sensor_qacc_low', '_last_sensor_qacc_version', '_legacy_actuator_plugins', '_legacy_canonical_rows', '_legacy_constraint_rhs', '_legacy_row_count', '_midpoint', '_mjmodel', '_motor', '_native_actuator_force', '_native_actuator_plugins', '_native_actuator_qfrc', '_native_plugins', '_next_act', '_next_qacc', '_next_qpos', '_next_qvel', '_next_status', '_next_time', '_original013_ownership', '_passive', '_position_queries', '_raw_sensor_program', '_raw_sensordata', '_ray_flex', '_ray_primitives', '_ray_queries', '_ray_skin', '_rhs', '_rhs_low', '_rk4', '_sen_act_force', '_sen_jnt_map', '_sen_pair_live', '_sen_qfrc_act', '_sen_slot_pair', '_sen_ten_map', '_sensor_plugin_status', '_sensor_sleep_policy', '_sensordata', '_sensors', '_sleep_dof_treeid', '_sleep_fk_previous', '_sleep_fk_refresh', '_sleep_forward_lists', '_sleep_qvel', '_sleep_reset_body_pos', '_sleep_reset_body_pos_low', '_sleep_reset_body_pos_tail', '_sleep_reset_body_quat', '_sleep_reset_body_quat_low', '_sleep_reset_body_quat_tail', '_sleep_schedule', '_sleep_zero', '_smooth', '_solver', '_solver_fwdinv', '_sparse_flex_implicit', '_spatial_cache_key', '_spatial_kin', '_spatial_queries', '_spatial_tendons', '_state', '_step1_record', '_success', '_tendon_damping', '_tendons', '_touch_grid', '_transmissions', '_twosum_float', '_twosum_float_count', '_twosum_mask', '_twosum_mask_rows', '_velocity_derivative_values', 'batch_size', 'limits', 'profile')), ('smooth_metal', 'MetalSmoothDynamics', ('_arrays', '_bias_column_offsets', '_bias_deriv_kernel', '_bias_derivative_layout', '_bias_edge_count', '_bias_edge_rows', '_bias_edge_slots', '_bias_empty_index', '_bias_kernel', '_bias_library', '_component_dof_ids', '_component_dof_offsets', '_component_dofnum', '_component_mass_offsets', '_dof_component', '_dof_local_index', '_dof_treeid', '_dof_treeid_device', '_effective_tendon_armature', '_effective_tendon_armature_device', '_fk', '_has_tendon_armature', '_kernel', '_library', '_mass_colind_device', '_mass_rowadr_device', '_mass_rownnz_device', '_mass_storage', '_pose_finite_kernel', '_pose_finite_residual_kernel', '_position_buffers', '_position_capture', '_position_context_epoch', '_position_shapes', '_position_views', '_simple_mass_kernel', '_source_rigid', '_tendon_armature_kernel', '_tendon_j_colind_device', '_tendon_j_rowadr_device', '_tendon_j_rownnz_device', '_tendon_treeid_device', '_tendon_treenum_device', '_torch', '_tree_dofadr', '_tree_dofnum', '_tree_layout_device', '_tree_layout_device_size', '_tree_mass_nnz', '_tree_mass_offsets', '_velocity_words_provider', '_workspace', 'model', 'ncomponent', 'ntree')), ('smooth_solve', 'MetalDenseSolve', ('_all_world_mask', '_awake_dims', '_awake_flags', '_awake_kernel', '_awake_work', '_device', '_dims', '_empty_input', '_empty_int', '_factor', '_kernel', '_library', '_pair_dims', '_pair_kernel', '_pair_work', '_solution', '_solution_low', '_status', '_torch', '_zero_pair_low', 'batch_size', 'nrhs', 'nv')), ('source_rigid', 'SourceRigidDynamics', ('constants', 'device', 'dims', 'library', 'meta', 'model', 'position_packet', 'torch', 'velocity_packet')), ('stepping', 'ExecutionPlan', ('buffer_audit', 'on_demand_queries', 'profile_name', 'stages', 'timestep')), ('stepping', 'SteppingProfile', ('descriptor_fingerprint', 'execution_plan', 'implicit_euler_damping', 'irrelevant', 'joint_types', 'model_fingerprint', 'name', 'nq', 'nv', 'passive_damping_enabled', 'rejected', 'supported', 'timestep')), ('bundled_plugins', 'BundledPluginModel', ('instances', 'body_plugin', 'geom_plugin', 'sensor_plugin', 'actuator_plugin', 'instance_kind', 'plugin_attributes', 'plugin_attributes_low', 'plugin_attributes_tail', 'geom_plugin_instance', 'geom_sdf_aabb', 'sdf_geom_id', 'sdf_geom_instance', 'sdf_geom_attributes', 'sdf_geom_attributes_low', 'sdf_geom_attributes_tail', 'sdf_geom_aabb')))
_ORIGINAL013_RESTORE_PROGRAM_ALIASES = ((('_state', 'profile'), ('profile',)), (('_state', 'profile', 'execution_plan'), ('profile', 'execution_plan')), (('_smooth', 'model'), ('_smooth', '_fk', 'model')), (('_smooth', '_source_rigid', 'model'), ('_smooth', 'model')), (('_coupled_constraints', 'solver_settings'), ('_coupled_constraints', 'descriptor', 'solver_settings')), (('_active_contact_link_workspace',), ('_coupled_constraints', '_active_contact_link_workspace')), (('_forward_stages', '_owner'), ()), (('_forward_stages', '_record', 'owner'), ()))
_ORIGINAL013_RESTORE_VALUE_DICTIONARIES = (('coupled_constraints', 'MetalCoupledConstraints', ('_constants',), ('body_dims', 'body_dofadr', 'body_dofnum', 'body_invweight0', 'body_jntadr', 'body_jntnum', 'body_parentid', 'body_rootid', 'body_weldid', 'c_dims', 'contact_condim', 'contact_friction', 'contact_solreffriction', 'dof_bodyid', 'dof_frictionloss', 'dof_invweight0', 'dof_jntid', 'dof_parentid', 'dof_sol_params', 'eq_data', 'eq_obj', 'eq_objtype', 'eq_rowadr', 'eq_rownum', 'eq_sol_params', 'eq_type', 'geom_bodyid', 'geom_rbound', 'geom_size', 'geom_size_source', 'geom_type', 'jnt_dofadr', 'jnt_type', 'joint_dofadr', 'joint_limit_params', 'joint_limited', 'joint_qposadr', 'joint_sol_params', 'mesh_hull', 'mesh_hull_info', 'pair_condim', 'pair_const_lo', 'pair_contact_offset', 'pair_contact_offsets_dims', 'pair_friction', 'pair_geoms', 'pair_margin_gap', 'pair_margin_source', 'pair_solimp', 'pair_solref', 'pair_solreffriction', 'qpos0', 'row_velocity_scale_low', 'row_velocity_scales', 'site_bodyid', 'solver_dims', 'solver_params', 'ten_frictionloss', 'ten_invweight0', 'ten_length0', 'ten_length_map', 'ten_limited', 'ten_margin', 'ten_moment_map', 'ten_range', 'ten_solimp_fri', 'ten_solimp_lim', 'ten_solref_fri', 'ten_solref_lim')), ('coupled_constraints', 'MetalCoupledConstraints', ('_workspace',), ('active_tree_link_overflow', 'active_tree_links', 'component_mass_rhs', 'component_mass_rhs_low', 'component_smooth_acceleration_pair', 'contact_frame', 'contact_jacobian', 'contact_pair_count', 'contact_pair_records', 'contact_pair_scratch', 'contact_row_data', 'contact_sdf_seed_ctrl', 'contact_sdf_seed_records', 'contact_sdf_seed_state', 'contact_sdf_seed_valid', 'contact_velocity_words', 'equality_motion', 'equality_pose_com', 'force_outputs', 'out_acc', 'out_contact_force', 'out_diagnostics', 'out_force', 'out_joint_force', 'out_status', 'pair_maps', 'pair_mask', 'position_assembly_context', 'position_cache_J', 'position_cache_aref_low', 'position_cache_body_pos', 'position_cache_body_quat', 'position_cache_cdof', 'position_cache_cdof_dot', 'position_cache_contact_data', 'position_cache_contact_frame', 'position_cache_contact_jacobian', 'position_cache_contact_precision', 'position_cache_cvel', 'position_cache_eq_active', 'position_cache_impedance', 'position_cache_pair_count', 'position_cache_pair_overflow', 'position_cache_pair_packed', 'position_cache_pair_reverse', 'position_cache_qvel', 'position_cache_root_com', 'position_cache_rows', 'position_cache_site_pos', 'position_cache_site_quat', 'position_cache_slot_count', 'position_cache_slot_overflow', 'position_cache_slot_packed', 'position_cache_slot_reverse', 'position_context', 'position_context_zero', 'position_current_aref_low', 'position_current_body_pos', 'position_current_body_quat', 'position_current_cdof', 'position_current_cdof_dot', 'position_current_cvel', 'position_current_eq_active', 'position_current_qvel', 'position_current_root_com', 'position_current_site_pos', 'position_current_site_quat', 'position_extra_aref', 'position_qvel', 'position_refresh_extra_aref', 'position_refresh_old_extra_aref', 'position_surface_velocity', 'slot_maps', 'workspace_J', 'workspace_debug')), ('device_state', 'DeviceState', ('_reset_defaults',), ('eq0', 'history0', 'mpos0', 'mquat0', 'plugin0', 'qpos0', 'userdata0')), ('metal_kinematics', 'MetalKinematics', ('_arrays',), ('static_float', 'static_int')), ('metal_kinematics', 'MetalKinematics', ('_static_offsets',), ('body_ipos_pair', 'body_iquat_pair', 'body_parentid', 'body_pos_pair', 'body_quat_pair', 'body_sameframe', 'geom_bodyid', 'geom_pos_pair', 'geom_quat_pair', 'geom_sameframe', 'jnt_axis_pair', 'jnt_bodyid', 'jnt_pos_pair', 'jnt_qposadr', 'jnt_type', 'qpos0_pair', 'site_bodyid', 'site_pos_pair', 'site_quat_pair', 'site_sameframe')), ('metal_kinematics', 'MetalKinematics', ('_workspace',), ('batch_size', 'outputs')), ('simulation', 'MetalSimulation', ('_accepted_step',), ('acceleration', 'accepted_mask', 'generation', 'input_generation', 'input_time', 'status', 'system')), ('simulation', 'MetalSimulation', ('_actuators', '_last_user_callback_outputs'), ()), ('simulation', 'MetalSimulation', ('_forward_position_buffers', 'actuators'), ('length', 'moment')), ('simulation', 'MetalSimulation', ('_forward_position_buffers', 'spatial_tendons'), ('jacobian', 'length')), ('simulation', 'MetalSimulation', ('_forward_position_buffers',), ('actuators', 'fixed_tendon_length', 'spatial_tendons')), ('simulation', 'MetalSimulation', ('_last_native_actuator_outputs',), ()), ('smooth_metal', 'MetalSmoothDynamics', ('_position_buffers',), ()), ('smooth_metal', 'MetalSmoothDynamics', ('_position_views',), ()), ('smooth_metal', 'MetalSmoothDynamics', ('_workspace', 'all_awake_lists'), ('body_count', 'body_ids', 'body_mask', 'counts', 'dof_count', 'dof_ids', 'list_dims', 'parent_count', 'parent_ids', 'tree_awake')), ('smooth_metal', 'MetalSmoothDynamics', ('_workspace',), ('all_awake_lists', 'all_tree_awake', 'batch_size', 'bias', 'bias_derivative_dims_dense', 'bias_derivative_dims_sparse', 'bias_derivative_scratch', 'bias_dims', 'bias_low', 'bias_velocity_words', 'body_force', 'body_force_low', 'cacc', 'cacc_low', 'cdof', 'cdof_dot', 'cdof_dot_low', 'crb', 'cvel', 'cvel_low', 'disableflags', 'energy_velocity_dims', 'local_inertia', 'mass', 'mass_armature', 'mass_blocks', 'mass_dims', 'mass_layout_dims', 'mass_low', 'mass_matvec_dims', 'mass_sparse_product', 'mass_storage', 'mass_zero_blocks', 'pose_finite_dims', 'pose_status', 'qvel', 'root_com', 'tendon_armature_dims')))
_ORIGINAL013_RESTORE_VALUE_SEQUENCES = (('coupled_constraints', 'MetalCoupledConstraints', ('_sdf_resource_owner',), (('tuple', 5),)), ('passive', 'MetalPassiveForces', ('_dims_base',), (('list', 7),)), ('passive', 'MetalPassiveForces', ('_projection_dims_base',), (('list', 4),)), ('simulation', 'MetalSimulation', ('_contact_override_binding',), (('tuple', 5),)), ('simulation', 'MetalSimulation', ('_spatial_cache_key',), (('tuple', 3),)))
_ORIGINAL013_RESTORE_CURRENT_KEY_UPPER = ('qacc', 'qacc_low', 'qfrc_constraint', 'status', 'solver_diagnostics', 'solver_history', 'dof_island', 'row_island', 'midpoint_blocked_body', 'midpoint_blocked_tree', 'W', 'W_regularized', 'R', 'ar', 'ar_low', 'rhs', 'lambda', 'lo', 'hi', 'J', 'contact_friction', 'contact_condim', 'contact_mask', 'contact_distance', 'contact_velocity', 'contact_reference', 'contact_impedance', 'contact_normal', 'contact_tangent1', 'contact_tangent2', 'contact_position', 'contact_force', 'contact_force_rows', 'contact_solver_rows', 'contact_wrench', 'contact_jacobian', 'mass_matrix', 'mass_matrix_low', 'joint_force')
_ORIGINAL013_RESTORE_ACCEPTED_KEY_UPPER = ('system', 'generation', 'input_generation', 'input_time', 'status', 'acceleration', 'accepted_mask')
_ORIGINAL013_PROFILE_METADATA_IR = (('supported', ('rigid hinge, slide, free, and ball joints', 'semi-implicit Euler integration', 'gravity compensation and MuJoCo disable flags', 'passive joint springs, damping, gravcomp, and body wrenches', 'coupled constraint solve for contacts (plane, sphere, capsule, box, cylinder, ellipsoid, convex mesh, heightfield, SDF), joint limits, dry friction, and joint/connect/weld equalities')), ('irrelevant', ('concat', (('seq', (('const', 'visual, rendering, naming, keyframe, and user-data metadata'),)),))), ('rejected', ('concat', (('if', ('symbol', 'bundled_plugins_present'), ('concat', (('seq', (('const', 'bundled plugin classes outside native PID/touch_grid/cable and analytic SDF support'),)),)), ('concat', (('seq', (('const', 'MuJoCo plugins'),)),))), ('seq', (('const', 'host Python actuator numerical callbacks (device USER defaults and registered native extensions are admitted)'),)), ('seq', (('const', 'SDF geoms with third-party plugin classes, heightfield-heightfield pairs, non-convex or oversize mesh/heightfield assets, and SDF models with sdf_initpoints above the per-pair budget (supported: plugin-free SDF, the five pinned bundled analytic SDF classes, mesh-SDF, and SDF-SDF within node/initpoint caps)'),)), ('if', ('ne', ('symbol', 'profile'), ('const', 'integrated_scalable_v1')), ('concat', (('seq', (('const', 'sleep mode'),)),)), ('concat', ())), ('seq', (('const', 'non-Euler integrators'),)), ('seq', (('const', 'global callbacks'),))))), ('stages', ('concat', (('concat', (('seq', (('record', (('name', ('const', 'smooth_dynamics')), ('subsystem', ('const', 'smooth')), ('enabled', ('const', True)), ('dependencies', ('concat', ())), ('inputs', ('concat', (('seq', (('const', 'qpos'),)), ('seq', (('const', 'qvel'),))))), ('outputs', ('concat', (('seq', (('const', 'poses'),)), ('seq', (('const', 'mass_matrix'),)), ('seq', (('const', 'qfrc_bias'),))))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'scratch per step: poses, mass_matrix (batch, nv, nv), qfrc_bias (batch, nv)'),)),))))),)), ('seq', (('record', (('name', ('const', 'passive_forces')), ('subsystem', ('const', 'passive')), ('enabled', ('symbol', 'passive_enabled')), ('dependencies', ('concat', (('seq', (('const', 'smooth_dynamics'),)),))), ('inputs', ('concat', (('seq', (('const', 'qpos'),)), ('seq', (('const', 'qvel'),)), ('seq', (('const', 'poses'),)), ('seq', (('const', 'xfrc_applied'),))))), ('outputs', ('concat', (('seq', (('const', 'qfrc_passive'),)), ('seq', (('const', 'damping_tangent'),))))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'scratch per step: qfrc_passive (batch, nv), damping_tangent (batch, nv)'),)),))))),)), ('seq', (('record', (('name', ('const', 'fluid_forces')), ('subsystem', ('const', 'fluid')), ('enabled', ('symbol', 'fluid_enabled')), ('dependencies', ('concat', (('seq', (('const', 'smooth_dynamics'),)),))), ('inputs', ('concat', (('seq', (('const', 'poses'),)), ('seq', (('const', 'qvel'),))))), ('outputs', ('concat', (('seq', (('const', 'qfrc_fluid'),)),))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'scratch per step: qfrc_fluid (batch, nv)'),)),))))),)), ('seq', (('record', (('name', ('const', 'fixed_tendons')), ('subsystem', ('const', 'tendons')), ('enabled', ('symbol', 'tendons_enabled')), ('dependencies', ('concat', (('seq', (('const', 'smooth_dynamics'),)),))), ('inputs', ('concat', (('seq', (('const', 'qpos'),)), ('seq', (('const', 'qvel'),))))), ('outputs', ('concat', (('seq', (('const', 'qfrc_tendon'),)), ('seq', (('const', 'tendon_damping'),)), ('seq', (('const', 'tendon_armature'),))))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'constant: _ancestor_mask; scratch per step: qfrc_tendon, tendon_damping, tendon_armature'),)),))))),)), ('seq', (('record', (('name', ('const', 'actuation')), ('subsystem', ('const', 'transmissions')), ('enabled', ('symbol', 'actuation_enabled')), ('dependencies', ('concat', (('seq', (('const', 'smooth_dynamics'),)),))), ('inputs', ('concat', (('seq', (('const', 'ctrl'),)), ('seq', (('const', 'qpos'),)), ('seq', (('const', 'qvel'),))))), ('outputs', ('concat', (('seq', (('const', 'qfrc_actuator'),)),))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'scratch per step: qfrc_actuator (batch, nv)'),)),))))),)), ('seq', (('record', (('name', ('const', 'smooth_assembly')), ('subsystem', ('const', 'smooth')), ('enabled', ('const', True)), ('dependencies', ('concat', (('concat', (('seq', (('const', 'smooth_dynamics'),)),)), ('if', ('and', (('symbol', 'passive_enabled'),)), ('seq', (('const', 'passive_forces'),)), ('seq', ())), ('if', ('and', (('symbol', 'fluid_enabled'),)), ('seq', (('const', 'fluid_forces'),)), ('seq', ())), ('if', ('and', (('symbol', 'tendons_enabled'),)), ('seq', (('const', 'fixed_tendons'),)), ('seq', ())), ('if', ('and', (('symbol', 'actuation_enabled'),)), ('seq', (('const', 'actuation'),)), ('seq', ()))))), ('inputs', ('concat', (('concat', (('seq', (('const', 'qfrc_bias'),)), ('seq', (('const', 'qfrc_applied'),)), ('seq', (('const', 'mass_matrix'),)))), ('if', ('and', (('symbol', 'passive_enabled'),)), ('seq', (('const', 'qfrc_passive'),)), ('seq', ())), ('if', ('and', (('symbol', 'fluid_enabled'),)), ('seq', (('const', 'qfrc_fluid'),)), ('seq', ())), ('if', ('and', (('symbol', 'tendons_enabled'),)), ('concat', (('seq', (('const', 'qfrc_tendon'),)), ('seq', (('const', 'tendon_armature'),)))), ('seq', ())), ('if', ('and', (('symbol', 'actuation_enabled'),)), ('seq', (('const', 'qfrc_actuator'),)), ('seq', ()))))), ('outputs', ('concat', (('seq', (('const', 'qfrc_smooth'),)), ('seq', (('const', 'effective_mass'),))))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'scratch per step: qfrc_smooth (batch, nv), effective_mass (batch, nv, nv)'),)),))))),)), ('seq', (('record', (('name', ('const', 'unconstrained_solve')), ('subsystem', ('const', 'dense_solve')), ('enabled', ('const', True)), ('dependencies', ('concat', (('seq', (('const', 'smooth_assembly'),)),))), ('inputs', ('concat', (('seq', (('const', 'effective_mass'),)), ('seq', (('const', 'qfrc_smooth'),))))), ('outputs', ('concat', (('seq', (('const', 'qacc_unconstrained'),)), ('seq', (('const', 'unconstrained_status'),))))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'scratch per step: qacc_unconstrained (batch, nv)'),)),))))),)), ('seq', (('record', (('name', ('const', 'coupled_constraints')), ('subsystem', ('const', 'coupled_constraints')), ('enabled', ('symbol', 'coupled_constraints_enabled')), ('dependencies', ('concat', (('seq', (('const', 'smooth_dynamics'),)), ('seq', (('const', 'smooth_assembly'),)), ('seq', (('const', 'unconstrained_solve'),))))), ('inputs', ('concat', (('seq', (('const', 'poses'),)), ('seq', (('const', 'effective_mass'),)), ('seq', (('const', 'qfrc_smooth'),)), ('seq', (('const', 'qpos'),)), ('seq', (('const', 'qvel'),)), ('seq', (('const', 'eq_active'),))))), ('outputs', ('concat', (('seq', (('const', 'qacc'),)), ('seq', (('const', 'qfrc_constraint'),)), ('seq', (('const', 'coupled_status'),)), ('seq', (('const', 'solver_diagnostics'),)), ('seq', (('const', 'contact_force'),)), ('seq', (('const', 'joint_force'),))))), ('buffer_lifetimes', ('concat', (('seq', (('text', (('const', 'persistent MPS: _eq_active_default; preallocated MPS workspace: workspace_J (batch, '), ('decimal', ('symbol', 'nr')), ('const', ', '), ('decimal', ('symbol', 'nv')), ('const', '), contact_row_data, contact_jacobian, out_force, out_acc'))),)),))))),)), ('seq', (('record', (('name', ('const', 'euler_damping')), ('subsystem', ('const', 'dense_solve')), ('enabled', ('symbol', 'euler_damping_enabled')), ('dependencies', ('if', ('symbol', 'coupled_constraints_enabled'), ('concat', (('seq', (('const', 'coupled_constraints'),)),)), ('concat', (('seq', (('const', 'unconstrained_solve'),)),)))), ('inputs', ('concat', (('seq', (('const', 'effective_mass'),)), ('seq', (('const', 'qfrc_smooth'),)), ('seq', (('if', ('symbol', 'passive_enabled'), ('const', 'damping_tangent'), ('const', 'implicit_damping')),))))), ('outputs', ('concat', (('seq', (('const', 'integration_acceleration'),)), ('seq', (('const', 'euler_status'),))))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'scratch per step: effective_mass (batch, nv, nv), qrhs (batch, nv)'),)),))))),)), ('seq', (('record', (('name', ('const', 'euler_integration')), ('subsystem', ('const', 'integration')), ('enabled', ('const', True)), ('dependencies', ('if', ('symbol', 'euler_damping_enabled'), ('concat', (('seq', (('const', 'euler_damping'),)),)), ('if', ('symbol', 'coupled_constraints_enabled'), ('concat', (('seq', (('const', 'coupled_constraints'),)),)), ('concat', (('seq', (('const', 'unconstrained_solve'),)),))))), ('inputs', ('concat', (('seq', (('const', 'qpos'),)), ('seq', (('const', 'qvel'),)), ('seq', (('if', ('symbol', 'euler_damping_enabled'), ('const', 'integration_acceleration'), ('if', ('symbol', 'coupled_constraints_enabled'), ('const', 'qacc'), ('const', 'qacc_unconstrained'))),)), ('seq', (('const', 'time'),)), ('seq', (('const', 'status'),))))), ('outputs', ('concat', (('seq', (('const', 'qpos_next'),)), ('seq', (('const', 'qvel_next'),)), ('seq', (('const', 'time_next'),)), ('seq', (('const', 'status_next'),))))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'persistent MPS: state.qpos, state.qvel, state.time, state.status'),)),))))),)))),))), ('on_demand_queries', ('concat', (('concat', (('seq', (('record', (('name', ('const', 'sensor_query')), ('subsystem', ('const', 'sensors')), ('enabled', ('bool', ('gt', ('symbol', 'nsensor'), ('const', 0)))), ('dependencies', ('concat', ())), ('inputs', ('concat', (('seq', (('const', 'qpos'),)), ('seq', (('const', 'qvel'),)), ('seq', (('const', 'poses'),))))), ('outputs', ('concat', (('seq', (('const', 'sensordata'),)),))), ('buffer_lifetimes', ('concat', (('seq', (('const', 'persistent MPS: sensordata (batch, nsensordata)'),)),))))),)),)),))), ('buffer_audit', ('concat', (('concat', (('seq', (('mapping', (('name', ('const', 'state.qpos')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'persistent')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nq')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'state.qvel')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'persistent')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nv')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'state.status')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'persistent')), ('shape', ('const', '(batch,)')), ('dtype', ('const', 'int32')))),)), ('seq', (('mapping', (('name', ('const', 'state.time')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'persistent')), ('shape', ('const', '(batch,)')), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'mass_matrix')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'scratch/step')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nv')), ('const', ', '), ('decimal', ('symbol', 'nv')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'qfrc_bias')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'scratch/step')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nv')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'qfrc_smooth')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'scratch/step')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nv')), ('const', ')')))), ('dtype', ('const', 'float32')))),)))), ('if', ('and', (('symbol', 'euler_damping_enabled'),)), ('seq', (('mapping', (('name', ('const', 'effective_mass')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'scratch/step')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nv')), ('const', ', '), ('decimal', ('symbol', 'nv')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', ())), ('if', ('and', (('symbol', 'coupled_constraints_enabled'),)), ('concat', (('seq', (('mapping', (('name', ('const', '_eq_active_default')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'persistent preallocated')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('max', (('symbol', 'neq'), ('const', 1)))), ('const', ')')))), ('dtype', ('const', 'int32')))),)), ('seq', (('mapping', (('name', ('const', 'workspace_J')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nr')), ('const', ', '), ('decimal', ('symbol', 'nv')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'workspace_debug')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'coupled_debug_stride')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'out_force')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nv')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'out_acc')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nv')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'out_status')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('const', '(batch,)')), ('dtype', ('const', 'int32')))),)), ('seq', (('mapping', (('name', ('const', 'out_diagnostics')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('const', '(batch, 10)')), ('dtype', ('const', 'float32')))),)))), ('seq', ())), ('if', ('and', (('symbol', 'coupled_constraints_enabled'), ('gt', ('symbol', 'npairs'), ('const', 0)))), ('concat', (('seq', (('mapping', (('name', ('const', 'contact_row_data')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'ncontacts_max')), ('const', ', 5, 6)')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'contact_jacobian')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'ncontacts_max')), ('const', ', 5, '), ('decimal', ('symbol', 'nv')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', (('mapping', (('name', ('const', 'out_contact_force')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('mul', ('symbol', 'ncontacts_max'), ('const', 5))), ('const', ')')))), ('dtype', ('const', 'float32')))),)))), ('seq', ())), ('if', ('and', (('symbol', 'coupled_constraints_enabled'), ('gt', ('symbol', 'nr_joint'), ('const', 0)))), ('seq', (('mapping', (('name', ('const', 'out_joint_force')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'preallocated workspace')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('max', (('symbol', 'nr_joint'), ('const', 1)))), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', ())), ('if', ('and', (('gt', ('symbol', 'nsensor'), ('const', 0)),)), ('seq', (('mapping', (('name', ('const', 'sensordata')), ('residency', ('const', 'MPS device-resident')), ('lifetime', ('const', 'persistent')), ('shape', ('text', (('const', '(batch, '), ('decimal', ('symbol', 'nsensordata')), ('const', ')')))), ('dtype', ('const', 'float32')))),)), ('seq', ()))))))
_ORIGINAL013_PROFILE_METADATA_FIELDS = (('SteppingProfile', ('name', 'timestep', 'model_fingerprint', 'descriptor_fingerprint', 'nq', 'nv', 'joint_types', 'supported', 'irrelevant', 'rejected', 'passive_damping_enabled', 'implicit_euler_damping', 'execution_plan')), ('ExecutionPlan', ('profile_name', 'timestep', 'stages', 'on_demand_queries', 'buffer_audit')), ('PipelineStageSpec', ('name', 'subsystem', 'enabled', 'dependencies', 'inputs', 'outputs', 'buffer_lifetimes')))
_ORIGINAL013_PROFILE_METADATA_UPPER = (('irrelevant', 1), ('rejected', 6), ('stages', 10), ('on_demand_queries', 1), ('buffer_audit', 20), ('supported', 7))
_ORIGINAL013_FORWARD_RECORD_FIELDS = ('owner', 'generation', 'epoch', 'token', 'qpos', 'mocap_pos', 'mocap_quat', 'input_tensors', 'input_versions', 'state_bindings', 'row_epochs', 'row_valid', 'stage', 'values')
_ORIGINAL013_FORWARD_RECORD_INPUT_NAMES = ('qpos', 'qvel', 'mocap_pos', 'mocap_quat')
_ORIGINAL013_FORWARD_RECORD_BINDINGS = (('qpos', '_qpos'), ('qvel', '_qvel'), ('mocap_pos', '_mpos'), ('mocap_quat', '_mquat'))
_ORIGINAL013_FORWARD_RECORD_STAGES = (('NONE', 0), ('POS', 1), ('VEL', 2), ('ACT', 3), ('ACC', 4), ('CONSTRAINT', 5))
_ORIGINAL013_FORWARD_RECORD_PAYLOAD_FAMILIES = (('POS', 'public_prepare', ('awake_lists', 'context', 'dynamics', 'energy_pos', 'exact_impedance_status', 'poses'), 'exact'), ('VEL', 'public_prepare', ('dynamics', 'energy_vel', 'passive_damping', 'position_context', 'qfrc_bias', 'qfrc_passive', 'qvel', 'spatial_damping', 'status', 'tendon_damping'), 'exact'), ('ACT', 'public_prepare', ('act_dot', 'actuator_result', 'control', 'native_actuator_output', 'qfrc_actuator', 'status', 'time'), 'exact'), ('ACC', 'public_prepare', ('qacc_low', 'qacc_smooth', 'qfrc_smooth', 'status'), 'exact'), ('CONSTRAINT', 'public_prepare', ('J', 'J_packed', 'R', 'W', 'W_regularized', 'ar', 'ar_low', 'canonical_descriptor', 'canonical_rows', 'contact_condim', 'contact_distance', 'contact_force', 'contact_force_rows', 'contact_friction', 'contact_impedance', 'contact_jacobian', 'contact_mask', 'contact_normal', 'contact_position', 'contact_reference', 'contact_solver_rows', 'contact_tangent1', 'contact_tangent2', 'contact_velocity', 'contact_wrench', 'dof_island', 'exact_impedance', 'hi', 'jacobian_layout', 'joint_force', 'lambda', 'lo', 'midpoint_blocked_body', 'midpoint_blocked_tree', 'position_context', 'qacc', 'qacc_low', 'qfrc_constraint', 'rhs', 'row_island', 'solver_diagnostics', 'solver_history', 'status'), 'source_upper_coupled_public'), ('POS', 'automatic_fwdinv', ('awake_lists', 'context', 'dynamics', 'poses'), 'exact'), ('VEL', 'automatic_fwdinv', ('dynamics', 'position_context', 'qfrc_bias', 'qfrc_passive', 'qvel', 'status'), 'exact'), ('ACT', 'automatic_fwdinv', ('qfrc_actuator',), 'exact'), ('ACC', 'automatic_fwdinv', ('qacc_smooth', 'qfrc_smooth', 'status'), 'exact'), ('CONSTRAINT', 'automatic_fwdinv', ('canonical_rows', 'qacc', 'qfrc_constraint', 'status'), 'exact'))
_ORIGINAL013_RESTORE_WRITE_REBOUND_FIELDS = ('_qpos', '_qvel', '_qacc', '_time', '_status', '_warning_number', '_warning_lastinfo', '_row_reset_epoch')
_ORIGINAL013_RESTORE_WRITE_HELD_PAIRS = (('control', '_control'), ('wrench', '_body_wrench'), ('force', '_applied_force'))
_ORIGINAL013_RESTORE_WRITE_NATIVE_PAIRS = (('history', '_history'), ('qacc_warmstart', '_qacc_warmstart'), ('userdata', '_userdata'), ('plugin_state', '_plugin_state'))
_ORIGINAL013_RESTORE_WRITE_SHADOW_FIELDS = ('qpos_shadow', 'qvel_shadow')
_ORIGINAL013_RESTORE_WRITE_DIMS_INDEX = 3
_ORIGINAL013_RESTORE_WRITE_DIMS_ARITY = 4
_ORIGINAL013_BINDING_WITNESS_ROLES = ('restore.retained.words', 'restore.retained.qpos_shadow', 'restore.retained.qvel_shadow', 'restore.retained.dims_replacement', 'restore.native.history', 'restore.native.qacc_warmstart', 'restore.native.userdata', 'restore.native.plugin_state', 'restore.held.control', 'restore.held.wrench', 'restore.held.force', 'restore.callback.FK_cache_valid', 'restore.warm_HIGH')
_ORIGINAL013_BINDING_WITNESS_DECLARATION_KEYS = ('role', 'source_group', 'source_owner_path', 'source_constructor_role', 'source_owner_shape', 'source_owner_dtype', 'source_owner_logical_bytes', 'source_view_path', 'expected_write_shape', 'expected_write_strides', 'expected_write_storage_offset', 'expected_write_logical_bytes', 'source_origin', 'actual_producer_binding_verified', 'actual_view_alias_verified', 'mutation_authority_issued')
_ORIGINAL013_QUERY_SELECTOR_CALLBACK_SCHEMA = (('_on_snapshot', '_handle_state_snapshot', ('self',), 0, ()), ('_on_validate_restore', '_handle_state_validate_restore', ('self',), 1, ()), ('_on_restore', '_handle_state_restore', ('self',), 1, ('_r013',)), ('_on_reset', '_handle_state_reset', ('self',), 1, ()), ('_on_masked_reset', '_handle_state_masked_reset', ('self',), 0, ()), ('_on_eq_active_change', '_handle_eq_active_change', ('self',), 1, ()), ('_on_environment_copy', '_handle_environment_copy', ('self',), 0, ()), ('_on_mocap_change', '_handle_mocap_change', ('self',), 1, ()))

@dataclass(frozen=True)
class Original013SourceBindingWitness:
    source_seal: str
    producing_operation_ref: object
    producing_serial: int
    origin_provider_ref: object
    origin_simulation_ref: object
    origin_model_fingerprint: str
    origin_profile_fingerprint: str
    declaration: tuple
    published_owner_ref: object
    published_view_ref: object
    backing_token: object
    full_backing_bytes: int
    device: str

@dataclass(frozen=True)
class Original013SourceBindingBundle:
    source_seal: str
    transition_kind: str
    provider_ref: object
    simulation_ref: object
    state_ref: object
    producing_operation_ref: object
    producing_serial: int
    binding_model_fingerprint: str
    binding_profile_fingerprint: str
    witnesses: tuple
_ORIGINAL013_BINDING_ADOPTION_KEEP_ROOTS = ('_act_dot', '_act_vel', '_applied_force', '_body_wrench', '_combined_status', '_control', '_damping_tangent', '_forward_stages', '_last_coupled', '_last_coupled_generation', '_next_act', '_next_qacc', '_next_qpos', '_next_qvel', '_next_status', '_next_time', '_original013_ownership', '_spatial_cache_key', '_spatial_kin', '_state', '_success', '_tendon_damping', 'batch_size')
_ORIGINAL013_ADOPTION_FIELD_SOURCE_MANIFEST = (('inplace_updated_old_state_paths', (('_precision_default',), ('_history',), ('_reset_defaults', 'qpos0'), ('_reset_defaults', 'eq0'), ('_reset_defaults', 'mpos0'), ('_reset_defaults', 'mquat0'), ('_reset_defaults', 'history0'), ('_reset_defaults', 'userdata0'), ('_reset_defaults', 'plugin0'))), ('original_state_HOST_assignment_sequence', (('adopt_descriptor', '_model', 'other._model'), ('adopt_descriptor', 'profile', 'other.profile'), ('adopt_descriptor', '_history0', 'other._history0.copy()'), ('adopt_descriptor', '_userdata0', 'other._userdata0.copy()'), ('adopt_descriptor', '_plugin_state0', 'other._plugin_state0.copy()'), ('adopt_descriptor', '_model_fingerprint', 'other._model_fingerprint'), ('adopt_descriptor', '_profile_fingerprint', 'other._profile_fingerprint'), ('adopt_descriptor', '_eq_active0', 'other._eq_active0'), ('adopt_descriptor', '_mpos0', 'other._mpos0'), ('adopt_descriptor', '_mquat0', 'other._mquat0'), ('reset_model_history', '_history0', 'fresh_state._history0.copy()'))), ('simulation_keep_roots', ('_act_dot', '_act_vel', '_applied_force', '_body_wrench', '_combined_status', '_control', '_damping_tangent', '_forward_stages', '_last_coupled', '_last_coupled_generation', '_next_act', '_next_qacc', '_next_qpos', '_next_qvel', '_next_status', '_next_time', '_original013_ownership', '_spatial_cache_key', '_spatial_kin', '_state', '_success', '_tendon_damping', 'batch_size')), ('retained_namespace_schemas', (('device_state', 'DeviceState', ('_act', '_add_scaled_float_rows_shader', '_clear_int_rows_shader', '_clear_rows_dims', '_clear_rows_shader', '_copy_int_rows_shader', '_copy_masked_packed_rows_shader', '_copy_packed_dims', '_copy_strided_float_rows_shader', '_device', '_eq_active', '_eq_active0', '_generation', '_history', '_history0', '_invalidate_bool_rows_shader', '_model', '_model_fingerprint', '_mpos', '_mpos0', '_mquat', '_mquat0', '_na', '_neq', '_nhistory', '_nmocap', '_npluginstate', '_nuserdata', '_on_environment_copy', '_on_eq_active_change', '_on_masked_reset', '_on_mocap_change', '_on_reset', '_on_restore', '_on_snapshot', '_on_validate_restore', '_plugin_state', '_plugin_state0', '_precision', '_precision_default', '_profile_fingerprint', '_qacc', '_qacc_warmstart', '_qpos', '_qvel', '_reset_defaults', '_reset_dims', '_reset_dummy_float', '_reset_dummy_int', '_reset_mask_i32', '_reset_shader', '_row_operation_mask_i32', '_row_reset_epoch', '_status', '_strided_copy_dims', '_time', '_torch', '_update_float_rows_shader', '_update_rows_dims', '_userdata', '_userdata0', '_warning_lastinfo', '_warning_number', '_warning_rows_dims', '_warning_rows_shader', 'batch_size', 'profile')), ('forward_stages', 'ForwardStageCoordinator', ('_epoch', '_next_token', '_owner', '_record')), ('simulation', 'MetalSimulation', ('_accepted_step', '_act_dot', '_act_vel', '_active_contact_link_workspace', '_actuator_plugins', '_actuator_user_plugins', '_actuator_velocity_derivative', '_actuators', '_applied_force', '_assembled_system_valid', '_body_wrench', '_bundled_plugin_model', '_cable', '_cached_act_force', '_cached_qfrc_act', '_check_qacc_low', '_combined_status', '_component_damping_deriv', '_component_mass_enabled', '_component_solution_low_vector', '_component_solution_vector', '_component_solve_rhs', '_component_solver', '_component_tendon_J', '_component_world_status', '_constraint_impedance', '_contact', '_contact_override_binding', '_control', '_coupled_constraints', '_coupled_solve_dispatches', '_damped_qvel', '_damping', '_damping_tangent', '_delay', '_effective_gmres_dimension', '_effective_gmres_iterations', '_effective_implicit', '_effective_mass', '_energy', '_energy_body_mass', '_energy_computed', '_energy_gravity', '_energy_manual', '_energy_qpos_spring', '_energy_stage', '_euler_damping_dofs', '_euler_solver', '_exact_impedance_dense_solver', '_exact_impedance_status', '_flex', '_flex_implicit', '_fluid', '_force_plugins', '_forward_position_buffers', '_forward_position_epoch', '_forward_stage_actuator_force', '_forward_stage_actuator_qvel', '_forward_stage_passive_force', '_forward_stage_raw_sensor_rollback', '_forward_stage_zero_constraint', '_forward_stages', '_geometry_distance_query', '_has_acc_sensors', '_has_contact_sensors', '_has_geomdist_sensors', '_has_ray_sensors', '_has_touch_grid_sensors', '_has_user_plugin_sensors', '_history_program', '_implicit', '_implicit_damping', '_implicitfast', '_integration_qacc_low', '_integrator', '_islands', '_joint_constraints', '_last_actuation_kin', '_last_coupled', '_last_coupled_generation', '_last_coupled_qacc_version', '_last_native_actuator_outputs', '_last_recovery_qacc_low', '_last_sensor_qacc', '_last_sensor_qacc_generation', '_last_sensor_qacc_low', '_last_sensor_qacc_version', '_legacy_actuator_plugins', '_legacy_canonical_rows', '_legacy_constraint_rhs', '_legacy_row_count', '_midpoint', '_mjmodel', '_motor', '_native_actuator_force', '_native_actuator_plugins', '_native_actuator_qfrc', '_native_plugins', '_next_act', '_next_qacc', '_next_qpos', '_next_qvel', '_next_status', '_next_time', '_original013_ownership', '_passive', '_position_queries', '_raw_sensor_program', '_raw_sensordata', '_ray_flex', '_ray_primitives', '_ray_queries', '_ray_skin', '_rhs', '_rhs_low', '_rk4', '_sen_act_force', '_sen_jnt_map', '_sen_pair_live', '_sen_qfrc_act', '_sen_slot_pair', '_sen_ten_map', '_sensor_plugin_status', '_sensor_sleep_policy', '_sensordata', '_sensors', '_sleep_dof_treeid', '_sleep_fk_previous', '_sleep_fk_refresh', '_sleep_forward_lists', '_sleep_qvel', '_sleep_reset_body_pos', '_sleep_reset_body_pos_low', '_sleep_reset_body_pos_tail', '_sleep_reset_body_quat', '_sleep_reset_body_quat_low', '_sleep_reset_body_quat_tail', '_sleep_schedule', '_sleep_zero', '_smooth', '_solver', '_solver_fwdinv', '_sparse_flex_implicit', '_spatial_cache_key', '_spatial_kin', '_spatial_queries', '_spatial_tendons', '_state', '_step1_record', '_success', '_tendon_damping', '_tendons', '_touch_grid', '_transmissions', '_twosum_float', '_twosum_float_count', '_twosum_mask', '_twosum_mask_rows', '_velocity_derivative_values', 'batch_size', 'limits', 'profile')))), ('original_simulation_assignment_sites', (('self._assembled_system_valid', 'False', 'Assign'), ('self._accepted_step', 'None', 'Assign'), ('self._last_coupled', 'None', 'Assign'), ('self._last_coupled_generation', 'None', 'Assign'), ('self._spatial_cache_key', 'None', 'Assign'), ('self._spatial_kin', 'None', 'Assign'), ('self._state._generation', '1', 'AugAssign'), ('fresh._energy_manual', "getattr(self, '_energy_manual', False)", 'Assign'))), ('original_invalidation_assignment_sites', (('self._step1_record', 'None', 'Assign'),)), ('original_coordinator_assignment_sites', (('self._epoch', '1', 'AugAssign'), ('self._record', 'None', 'Assign'))), ('provider_journal_roots', (('Operation', '_prepared_adoption'), ('Operation', '_adoption_old_provider'), ('OwnershipLedger', '_plan_source'))))
_ORIGINAL013_ADOPTION_MUTABLE_RECEIVER_PATHS = (('_smooth', '_fk'), ('_passive', '_fk'), ('_coupled_constraints',), ('_smooth',))
_ORIGINAL013_ADOPTION_STATE_CALLBACKS = (('_on_snapshot', '_handle_state_snapshot', ('self',)), ('_on_validate_restore', '_handle_state_validate_restore', ('self',)), ('_on_restore', '_handle_state_restore', ('self',)), ('_on_reset', '_handle_state_reset', ('self',)), ('_on_masked_reset', '_handle_state_masked_reset', ('self',)), ('_on_eq_active_change', '_handle_eq_active_change', ('self',)), ('_on_environment_copy', '_handle_environment_copy', ('self',)), ('_on_mocap_change', '_handle_mocap_change', ('self',)))
_ORIGINAL013_ADOPTION_LIMIT_SCALARS = (('max_nv', False), ('max_pairs', False), ('max_slots', False), ('max_rows', False), ('max_batch', False), ('memory_budget_bytes', False), ('gmres_krylov_dimension', True), ('gmres_max_iterations', True))
_ORIGINAL013_CONSTRUCTOR_CATALOG_GROUP_SCHEMA = (('state', 'StateConstructorTerms', 'pending_uploads', None, None), ('direct', 'ConstructorDirectTerms', None, None, None), ('core', 'ConstructorCoreProgramTerms', 'pending_temporaries', 'aliases', None), ('nested', 'ConstructorSmoothPassiveTerms', 'pending_temporaries', 'exact_aliases', 'contiguous_backing_view'), ('coupled', 'ConstructorCoupledTerms', 'pending_temporaries', 'exact_aliases', 'contiguous_backing_view'), ('energy', 'ConstructorEnergyTerms', 'pending_temporaries', None, None), ('component', 'ConstructorComponentTerms', 'pending_temporaries', None, 'contiguous_backing_view'), ('implicit', 'ConstructorImplicitTerms', 'pending_temporaries', 'exact_aliases', None), ('secondary', 'ConstructorSecondaryTerms', 'pending_temporaries', 'exact_aliases', None), ('sensors', 'ConstructorSensorTerms', 'pending_temporaries', 'exact_aliases', 'contiguous_backing_view'), ('flex', 'ConstructorFlexTerms', 'pending_temporaries', 'exact_aliases', 'strided_tuple6'))
_ORIGINAL013_CONSTRUCTOR_CATALOG_ROW_SCHEMA = (('birth', ('source_group', 'role', 'shape', 'dtype', 'device', 'full_backing_bytes', 'source_kind')), ('resident', ('source_group', 'path', 'role', 'shape', 'dtype', 'offset', 'full_backing_bytes', 'stride_policy', 'strides')), ('view', ('source_group', 'path', 'owner_path', 'shape', 'dtype', 'offset', 'full_backing_bytes', 'stride_policy', 'strides')), ('exact_alias', ('source_group', 'path', 'owner_path')))

@dataclass(frozen=True)
class Original013ConstructorBirthRecord:
    slot: int
    source_row: tuple
    backing_token: object
    backing_bytes: int
    device: str
    tensor_ref: object
    ledger_local_novel: bool

@dataclass(frozen=True)
class Original013ConstructorBindingRecord:
    kind: str
    declaration: tuple
    value_ref: object
    owner_ref: object
    value_type: object
    backing_token: object
    backing_bytes: object
    device: object
    shape: object
    strides: object
    storage_offset: object

@dataclass(frozen=True)
class Original013ConstructorBirthCatalog:
    source_seal: str
    provider_ref: object
    simulation_ref: object
    state_ref: object
    operation_ref: object
    operation_serial: int
    model_fingerprint: str
    profile_fingerprint: str
    descriptor_fingerprint: str
    source_rows: tuple
    births: tuple
    bindings: tuple

@dataclass(frozen=True)
class Original013RestoreBirthRecord:
    path: tuple
    constructor_role: str
    restore_role: str
    slot: int
    value_ref: object
    backing_token: object
    backing_bytes: int
    device: str

@dataclass(frozen=True)
class Original013RestorePublication:
    source_seal: str
    operation_ref: object
    operation_serial: int
    model_fingerprint: str
    profile_fingerprint: str
    births: tuple
    bindings: tuple

@dataclass(frozen=True)
class Original013StepExchangePublication:
    source_seal: str
    producing_operation_ref: object
    producing_serial: int
    producing_generation: int
    origin_model_fingerprint: str
    origin_profile_fingerprint: str
    binding_model_fingerprint: str
    binding_profile_fingerprint: str
    bindings: tuple
    origins: tuple

class SourcePlanIncomplete(RuntimeError):
    pass

def _original013_binding_owner_strides_match(value, row):
    """Exact original contiguous/native or empty HOST-default storage forms.

    Empty original numpy broadcasts copied to Tensor storage preserve all-zero
    strides; native zeros/empty factories use canonical strides. Both are zero
    owner and write payloads. No element/address/data/representation changes.
    Callers separately require exact object, dtype, shape, offset, full storage,
    device and non-lazy source identity; nonempty strides stay exact.
    """
    stride=[];running=1
    for dim in reversed(row['source_owner_shape']):
        stride.append(running);running*=max(dim,1)
    actual=tuple(value.stride())
    if actual==tuple(reversed(stride)):
        return True
    return (row['source_owner_logical_bytes']==0 and row['expected_write_logical_bytes']==0 and
            any(dim==0 for dim in row['source_owner_shape']) and
            actual==(0,)*len(row['source_owner_shape']))

def _original013_query_field_schema(b, nv, nr, nc, bodies, trees, joint_rows, cone_type=0):
    """Pure original ordered field declarations from independent source scalars.

    No current object graph, Tensor/Storage metadata, physics or source bound
    provenance is read or inferred. This is not whole query/HOST admission.
    """
    if any((type(value) is not int or value < 0 for value in (b, nv, nr, nc, bodies, trees, joint_rows))):
        raise SourcePlanIncomplete('query schema requires exact nonnegative source dimensions')
    if type(cone_type) is not int or cone_type not in (0, 1):
        raise SourcePlanIncomplete('source cone schema unsupported')
    schema = []

    def fields(names, shape, dtype='float32', role='world', gather=0):
        for name in names.split():
            schema.append((name, shape, dtype, role, gather))
    fields('qacc qacc_low qfrc_constraint', (b, nv))
    fields('status', (b,), 'int32')
    fields('solver_diagnostics', (b, 2), gather=20 if b > 1 else 0)
    fields('solver_history', (b, 8), gather=20 if b > 1 else 0)
    fields('dof_island', (b, nv), 'int32', gather=20 if b > 1 else 0)
    fields('row_island', (b, nr), 'int32', gather=20 if b > 1 else 0)
    fields('midpoint_blocked_body', (b, bodies), 'int32', gather=20 if b > 1 else 0)
    fields('midpoint_blocked_tree', (b, trees), 'int32', gather=20 if b > 1 else 0)
    fields('W', (b, nr, nr), gather=28 if b > 1 else 0)
    fields('W_regularized', (b, nr, nr))
    fields('R ar ar_low rhs lambda lo hi', (b, nr), gather=20 if b > 1 else 0)
    fields('J', (b, nr, nv))
    fields('contact_friction', (nc, 5), role='shared')
    fields('contact_condim', (3 * nc,), 'int32', 'shared')
    if nc > 0:
        fields('contact_mask contact_distance contact_velocity contact_reference contact_impedance', (b, nc), gather=20)
        fields('contact_normal contact_tangent1 contact_tangent2 contact_position', (b, nc, 3), gather=28)
        fields('contact_force', (b, nc), gather=20)
        fields('contact_force_rows', (b, nc, 5), gather=28)
        fields('contact_solver_rows', (b, nc, 11))
        fields('contact_wrench', (b, nc, 6), gather=28 if cone_type == 1 else 0)
        fields('contact_jacobian', (b, nc, 6, nv))
    if joint_rows > 0:
        fields('joint_force', (b, joint_rows))
    fields('mass_matrix mass_matrix_low', (b, nv, nv))
    return schema

@dataclass(frozen=True)
class ConstructorCapacityFacts:
    profile: str
    model_counts: tuple
    lowering_counts: tuple
    selected_work: tuple
    named_envelope_bytes: tuple
    constant_allocations: tuple
    auxiliary_allocations: tuple
    unresolved: tuple

    @property
    def envelope_bytes(self):
        return sum((size for _, size in self.named_envelope_bytes))

    def require_complete_operation(self):
        raise SourcePlanIncomplete('constructor source closure missing: ' + '; '.join(self.unresolved))

def _count(name, value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(name + ' must be an integer')
    value = int(value)
    if value < minimum:
        raise ValueError(name + ' is below its source minimum')
    return value

def compile_constructor_capacity_facts(model, *, profile_name, batch_size, mass_storage, limits, plugin_registrations, bundled_plugin_model, velocity_derivative_layout, effective_gmres_dimension, effective_gmres_iterations, lowered_descriptor=None):
    """Bind real model/lowering/plugin counts to existing source envelopes.

    Inputs come from the constructor's already validated HOST prefix. GMRES
    values are the original selection, never recomputed from a new envelope.
    Compiled octree arrays are read by the ordinary lowering; none are supplied
    to a native physical computation by this metadata compiler.
    """
    import mujoco
    from mujoco_metal.capacity import estimate_capacity
    from mujoco_metal.coupled_constraints import lower_coupled_constraints, _with_collision_allocation
    from mujoco_metal.coupled_constant_layout import coupled_constant_charge_plan
    from mujoco_metal.coupled_auxiliary_layout import coupled_auxiliary_charge_plan
    from mujoco_metal.extensions import default_registry
    if not isinstance(model, mujoco.MjModel):
        raise TypeError('model must be a compiled mujoco.MjModel')
    integrated = ('integrated_euler_v1', 'integrated_scalable_v1', 'integrated_rk4_v1', 'integrated_implicit_v1', 'integrated_implicitfast_v1')
    if profile_name not in integrated:
        raise SourcePlanIncomplete('legacy profile source factory remains OPEN: ' + str(profile_name))
    expected_storage = 'dense' if profile_name == 'integrated_euler_v1' else 'block_sparse'
    if mass_storage != expected_storage:
        raise ValueError('mass storage differs from original constructor branch')
    batch = _count('batch_size', batch_size, 1)
    if not isinstance(plugin_registrations, tuple):
        raise TypeError('plugin registrations must be the frozen constructor tuple')
    spatial = default_registry.spatial_force_workspace_counts(plugin_registrations)
    actuator_bytes = sum((_count('device_workspace_bytes', r.device_workspace_bytes) for r in plugin_registrations if r.actuator_user_bindings))
    if bool(model.nplugin) != (bundled_plugin_model is not None):
        raise ValueError('compiled bundled-plugin branch is missing or extraneous')
    cable_segments = None
    touch_grid = ()
    if bundled_plugin_model is not None:
        from mujoco_metal.bundled_touch_grid import lower_touch_grid_sensors
        touch_grid = lower_touch_grid_sensors(model, bundled_plugin_model)
        if any((i.name == 'mujoco.elasticity.cable' for i in bundled_plugin_model.instances)):
            from mujoco_metal.bundled_cable import lower_cable
            cable_segments = int(lower_cable(model, bundled_plugin_model)['body_ids'].size)
    implicit = profile_name in ('integrated_implicit_v1', 'integrated_implicitfast_v1')
    if implicit:
        if velocity_derivative_layout is None:
            raise ValueError('original implicit velocity layout is required')
        edge_count = _count('edge_count', velocity_derivative_layout.edge_count)
        dimension = _count('effective_gmres_dimension', effective_gmres_dimension, 1)
        iterations = _count('effective_gmres_iterations', effective_gmres_iterations, 1)
    else:
        if velocity_derivative_layout is not None or effective_gmres_dimension is not None:
            raise ValueError('unexpected implicit work in original nonimplicit branch')
        if effective_gmres_iterations is not None:
            _count('effective_gmres_iterations', effective_gmres_iterations, 1)
        edge_count = dimension = iterations = None
    if lowered_descriptor is None:
        d = lower_coupled_constraints(model, limits=limits, mass_storage=mass_storage)
    else:
        from mujoco_metal.coupled_constraints import CoupledConstraintDescriptor
        if not isinstance(lowered_descriptor, CoupledConstraintDescriptor):
            raise TypeError('actual original coupled descriptor required')
        d = lowered_descriptor
        for name in ('nq', 'nv', 'njnt', 'neq', 'nbody', 'ngeom', 'nsite', 'ntendon'):
            if int(getattr(d, name)) != int(getattr(model, name)):
                raise ValueError('original preflight descriptor/model dimensions differ')
    diag_rows = diag_cones = None
    if int(model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT) and int(model.nv) > 0 and (int(d.nr) > 0):
        from mujoco_metal.constraint_impedance import compile_contact_cone_groups
        groups, _ = compile_contact_cone_groups(d)
        diag_rows, diag_cones = (int(d.nr), int(groups.shape[0]))
    pattern = getattr(d, 'jacobian_pattern', None)
    base = estimate_capacity(model, batch, d.npairs, d.ncontacts_max, d.nr, neq=d.neq, nr_joint=d.nr_joint, mass_storage=mass_storage, jacobian_kind=d.jacobian_kind, jacobian_nnz=None if pattern is None else int(pattern.nnz), effective_edge_count=edge_count, effective_gmres_dimension=dimension, effective_gmres_iterations=iterations, diag_exact_rows=diag_rows, diag_exact_cones=diag_cones, touch_grid_contact_capacity=int(d.ncontacts_max) if touch_grid else None, touch_grid_pair_capacity=int(d.npairs) if touch_grid else None, bundled_cable_segments=cable_segments, magnetic_force_plugins=spatial['magnetic'], site_feedback_plugins=spatial['site_feedback'], native_actuator_user_workspace_bytes=actuator_bytes)
    joined = _with_collision_allocation(base, model, d)
    constants = coupled_constant_charge_plan(model, d, batch)
    auxiliary = coupled_auxiliary_charge_plan(model, d, batch)
    named = tuple(((name, _count(name, value)) for name, value in joined.memory_breakdown))
    if len(dict(named)) != len(named) or sum((v for _, v in named)) != joined.memory_bytes:
        raise ValueError('source envelope contains duplicate or inconsistent charges')
    crows = tuple(((r['field'], r['dtype'], int(r['elements']), int(r['bytes'])) for r in constants['allocations']))
    arows = tuple(((r['name'], r['dtype'], int(r['elements']), int(r['bytes'])) for r in auxiliary['allocations']))
    return ConstructorCapacityFacts(profile=profile_name, model_counts=tuple(((n, int(getattr(model, n))) for n in ('nq', 'nv', 'nbody', 'ngeom', 'nsite', 'njnt', 'neq', 'ntendon', 'nplugin'))), lowering_counts=tuple(((n, int(getattr(d, n))) for n in ('npairs', 'ncontacts_max', 'nr', 'nr_joint', 'neq'))), selected_work=(('edge_count', edge_count), ('gmres_dimension', dimension), ('gmres_iterations', iterations), ('original_retained_iterations', effective_gmres_iterations)), named_envelope_bytes=named, constant_allocations=crows, auxiliary_allocations=arows, unresolved=('constructor transient copies, scalar and encoded-argument terms', 'source-selected publication backing/alias roots and pending completion/error custody', 'profile body/shared caller operation, snapshot/history/output composition', 'old/new model adoption and checked lifecycle publication selectors', 'remaining individual source-address/backend predicate composition'))

@dataclass(frozen=True)
class ConstructorOwners:
    tensors: tuple
    root_membership: tuple
    unresolved_python_owners: tuple
    opaque_external_objects: tuple

def select_constructor_owners(sim):
    """Select actual constructor resident objects, without copying values.

    This is the existing native_api package-root traversal bound to Tensor
    objects rather than pointer summaries. Explicit registered NativePlugin
    instances are also traversed even when their class lives outside this
    package. Unknown Python owners are reported, not silently treated as zero.
    SDK objects without Python fields remain separately opaque UNKNOWN.
    Root membership is not a source volume, completion or ownership proof.
    """
    import types
    import weakref
    import enum
    import numpy as np
    import mujoco
    import torch
    from mujoco_metal.extensions import NativePlugin
    if not type(sim).__module__.startswith('mujoco_metal.'):
        raise TypeError('constructor publication requires a package simulation')
    sensor_python_owners = _original013_sensor_constructor_python_owners(sim)
    query_event = None
    if vars(sim).get('_geometry_distance_query') is not None:
        from .query_cache_sources import validate_geometry_distance_cache, check_geometry_distance_publication
        query_terms = validate_geometry_distance_cache(sim)
        check_geometry_distance_publication(sim, query_terms)
        query_event = query_terms['cache_reference'][1].program._completion
    roots = tuple(object.__getattribute__(sim, '__dict__').items())
    plugins = dict(roots).get('_native_plugins', ())
    if type(plugins) is not tuple or any((not isinstance(p, NativePlugin) for p in plugins)):
        raise TypeError('constructor NativePlugin owners are not the instantiated tuple')
    plugin_ids = {id(p) for p in plugins}
    tensors, indices, memberships, unresolved, opaque = ([], {}, [], [], [])
    for root_name, root in roots:
        if not isinstance(root_name, str):
            raise TypeError('constructor root names must be strings')
        if root_name == '_original013_ownership':
            continue
        pending, seen, selected = ([(root_name, root)], set(), set())
        while pending:
            path, value = pending.pop()
            if value is sim or id(value) in seen:
                continue
            seen.add(id(value))
            if isinstance(value, torch.Tensor):
                key = id(value)
                if key not in indices:
                    indices[key] = len(tensors)
                    tensors.append(value)
                selected.add(indices[key])
            elif type(value) in (dict, types.MappingProxyType):
                for i, (key, item) in enumerate(value.items()):
                    pending.extend(((path + f'.key[{i}]', key), (path + f'.value[{i}]', item)))
            elif type(value) in (tuple, list, frozenset):
                pending.extend(((path + f'[{i}]', v) for i, v in enumerate(value)))
            elif isinstance(value, types.MethodType):
                pending.append((path + '.__self__', value.__self__))
            elif isinstance(value, types.FunctionType):
                for i, cell in enumerate(value.__closure__ or ()):
                    try:
                        item = cell.cell_contents
                    except ValueError:
                        continue
                    pending.append((path + f'.cell[{i}]', item))
                pending.extend(((path + '.defaults', value.__defaults__), (path + '.kwdefaults', value.__kwdefaults__)))
            elif value is query_event or any(value is owner for owner in sensor_python_owners):
                pass
            elif type(value) is object:
                pass
            elif isinstance(value, (type(None), str, bytes, bool, int, float, complex, np.ndarray, np.generic, np.dtype, mujoco.MjModel, enum.Enum, weakref.ReferenceType, torch.device, torch.dtype, type, types.ModuleType)):
                pass
            elif type(value) is type(sim):
                unresolved.append((path, 'foreign simulation owner'))
            else:
                module = type(value).__module__
                try:
                    fields = object.__getattribute__(value, '__dict__')
                except AttributeError:
                    fields = None
                if (module.startswith('mujoco_metal.') or id(value) in plugin_ids) and fields is not None:
                    pending.extend(((path + '.' + name, item) for name, item in fields.items()))
                elif fields is not None:
                    unresolved.append((path, module + '.' + type(value).__qualname__))
                elif module.startswith(('torch.', 'mujoco.', 'numpy.')):
                    opaque.append((path, module + '.' + type(value).__qualname__))
                else:
                    unresolved.append((path, module + '.' + type(value).__qualname__))
        memberships.append((root_name, tuple(sorted(selected))))
    return ConstructorOwners(tuple(tensors), tuple(memberships), tuple(unresolved), tuple(opaque))

def publish_constructor_owners(scope, sim):
    """Concrete constructor transfer site for the eventual sealed provider.

    This neither configures a provider nor creates an eligible plan. Before
    using it, the full plan must already reserve every allocation, transient,
    queue/error term and individual source address; publication cannot replace
    that preflight. No Python return is treated as queue completion.
    """
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (dict(scope._plan.transfers).get('constructor_resident') != 'resident'):
        raise SourcePlanIncomplete('constructor source transfer owner/site is not reserved')
    selected = select_constructor_owners(sim)
    if selected.unresolved_python_owners:
        raise SourcePlanIncomplete('unresolved constructor Python owners: ' + repr(selected.unresolved_python_owners))
    scope.transfer('constructor_resident', selected.tensors)
    return selected

@dataclass(frozen=True)
class StateConstructorTerm:
    role: str
    path: tuple
    shape: tuple
    dtype: str
    elements: int
    payload_bytes: int
    lifetime: str
    source_expression: str

@dataclass(frozen=True)
class StateConstructorTerms:
    device: str
    residents: tuple
    pending_uploads: tuple
    checked_host_staging_bytes: tuple
    unresolved: tuple

def compile_constructor_state_terms(model, batch_size, *, device, checked_staging):
    """Original DeviceState + RetainedState initial allocation source phase.

    Describes source-visible payload extents, not opaque allocator rounding or
    a complete constructor peak. Pending uploads are NOT additional resident
    copies. All source temporaries must survive asynchronous/error prefixes in
    the eventual complete plan; Python expression/frame death is not release.
    """
    import math
    import mujoco
    if not isinstance(model, mujoco.MjModel):
        raise TypeError('state constructor terms require original compiled model')
    if device not in ('cpu', 'mps'):
        raise ValueError('state constructor accounting device must be cpu or mps')
    b = _count('batch_size', batch_size, 1)
    counts = {n: _count(n, getattr(model, n)) for n in ('nq', 'nv', 'neq', 'nmocap', 'na', 'nhistory', 'nuserdata', 'npluginstate')}
    nq, nv, ne, nm, na, nh, nu, npg = (counts[n] for n in counts)
    host = []
    for name, width in (('qpos', nq), ('qvel', nv)):
        expected = ((b, width), 'float64', 8 * b * width)
        if checked_staging.get(name) != expected:
            raise ValueError('state source checked staging mismatch: ' + name)
        host.append((name, expected[2]))
    resident, uploads = ([], [])

    def add(path, shape, dtype='float32', *, upload=False, expression=''):
        n = math.prod(shape)
        if any((type(x) is not int or x < 0 for x in shape)) or n > (1 << 31) - 1:
            raise ValueError('state source allocation exceeds int32 elements: ' + repr(path))
        role = 'constructor.state.' + ('upload.' if upload else '') + '.'.join(path)
        term = StateConstructorTerm(role, () if upload else tuple(path), tuple(shape), dtype, n, 4 * n, 'pending_upload' if upload else 'resident', expression)
        (uploads if upload else resident).append(term)
    for field, width in (('_qpos', nq), ('_qvel', nv)):
        add((field,), (b, width), expression='DeviceState: as_tensor(initial).clone()')
        add((field,), (b, width), upload=True, expression='DeviceState: as_tensor(initial) before clone')
    add(('_precision', 'words'), (b, 2 * nq + 2 * nv), expression='RetainedState: zeros(words)')
    add(('retained_words',), (b, 2 * nq + 2 * nv), upload=True, expression='RetainedState: words.copy_(as_tensor(pack_residuals(...)))')
    for field, width in (('qpos_shadow', nq), ('qvel_shadow', nv)):
        add(('_precision', field), (b, width), expression='RetainedState: high.clone()')
    add(('_precision', '_dummy'), (1,), expression='RetainedState: zeros(1)')
    add(('_precision', 'dims'), (4,), 'int32', expression='RetainedState: tensor([nq,nv,batch,0])')
    add(('_precision_default',), (1, 2 * nq + 2 * nv), expression='DeviceState: as_tensor(default residual words)')
    for field in ('_qacc', '_qacc_warmstart'):
        add((field,), (b, nv), expression='DeviceState: zeros((batch,nv))')
    add(('_time',), (b,), expression='DeviceState: zeros(batch)')
    for field in ('_status', '_row_reset_epoch'):
        add((field,), (b,), 'int32', expression='DeviceState: zeros(batch,int32)')
    nw = int(mujoco.mjtWarning.mjNWARNING)
    for field in ('_warning_number', '_warning_lastinfo'):
        add((field,), (b, nw), 'int32', expression='DeviceState: warning zeros/zeros_like')
    optional = (('_eq_active', ne, (b, ne), 'int32'), ('_mpos', nm, (b, nm, 3), 'float32'), ('_mquat', nm, (b, nm, 4), 'float32'), ('_act', na, (b, na), 'float32'))
    for field, enabled, shape, dtype in optional:
        if enabled:
            add((field,), shape, dtype, expression='DeviceState: optional as_tensor(initial).clone()')
            add((field,), shape, dtype, upload=True, expression='DeviceState: optional upload before clone')
    for field, width in (('_history', nh), ('_userdata', nu), ('_plugin_state', npg)):
        add((field,), (b, width), expression='DeviceState: as_tensor(broadcast(default).copy())')
    if device == 'mps':
        for field, length in (('_clear_rows_dims', 3), ('_strided_copy_dims', 4), ('_copy_packed_dims', 6), ('_update_rows_dims', 4), ('_reset_dims', 10), ('_warning_rows_dims', 4), ('_reset_mask_i32', b), ('_row_operation_mask_i32', b), ('_reset_dummy_int', 1)):
            add((field,), (length,), 'int32', expression='DeviceState: MPS reset metadata factory')
        add(('_reset_dummy_float',), (1,), expression='DeviceState: MPS reset dummy zeros')
        for key, shape, dtype in (('qpos0', (nq,), 'float32'), ('eq0', (ne,), 'int32'), ('mpos0', (nm, 3), 'float32'), ('mquat0', (nm, 4), 'float32'), ('history0', (nh,), 'float32'), ('userdata0', (nu,), 'float32'), ('plugin0', (npg,), 'float32')):
            add(('_reset_defaults', key), shape, dtype, expression='DeviceState: MPS reset default as_tensor(original HOST copy)')
    roles = [t.role for t in resident + uploads]
    if len(roles) != len(set(roles)):
        raise ValueError('duplicate constructor source role')
    return StateConstructorTerms(device, tuple(resident), tuple(uploads), tuple(host), ('complete scalar/encoded-argument and HOST dtype-conversion/backend copy terms', 'source completion/error custody of anonymous uploads', 'rest of full simulation constructor, other operations and adoption source plans'))

def bind_constructor_state_creations(scope, sim, terms):
    """Bind actual source state fields to already reserved creation roles.

    No late budget decision: the complete constructor must already have
    reserved these and every other phase before the first device factory.
    Anonymous upload reservations remain pending; absence of a Python owner
    is not evidence of completed MPS copy work.
    """
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, StateConstructorTerms)):
        raise SourcePlanIncomplete('state creation mapping has no exact constructor owner')
    state = object.__getattribute__(sim, '__dict__')['_state']
    bindings = []
    for term in terms.residents:
        value = state
        for field in term.path:
            value = value[field] if type(value) is dict else object.__getattribute__(value, '__dict__')[field]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
            raise SourcePlanIncomplete('source state allocation metadata mismatch: ' + term.role)
        bindings.append((term.role, value))
    for role, tensor in bindings:
        scope.verify_created(role, tensor)

@dataclass(frozen=True)
class StateBackendSite:
    site: str
    route: str
    payload_bytes: int
    host_cast_tensor_bytes: int
    host_list_tensor_bytes: int
    extra_mps_tensor_bytes: int
    graph_scalar_bytes: int
    metal_set_bytes_payload: int
    source_blit_chunks: int
    completion_request: str

@dataclass(frozen=True)
class StateBackendTerms:
    torch_source_commit: str
    sites: tuple
    deterministic_empty_fill_selected: bool
    opaque_sdk_resources: tuple
    unresolved: tuple

def compile_constructor_state_backend_terms(terms, *, descriptor):
    """Pinned original first-state contiguous upload/clone/copy/zero routes.

    Existing payload terms already reserve their MPS outputs. These rows add
    source-visible HOST conversion/list tensors and describe backend routing;
    they must NOT add the same payloads a second time. No request to wait is
    an observed completion, and no row retires a pending/error reservation.
    Sites are an unordered binding table, not an execution log or an epoch.
    """
    import torch
    import torch.utils.deterministic
    commit = '5811a8d7da873dd699ff6687092c225caffcf1bb'
    if torch.version.git_version != commit:
        raise SourcePlanIncomplete('constructor backend producing Torch source changed')
    if not isinstance(terms, StateConstructorTerms) or terms.device != 'mps':
        raise SourcePlanIncomplete('constructor backend requires original MPS state terms')
    for t in terms.residents + terms.pending_uploads:
        if not isinstance(t, StateConstructorTerm) or t.dtype not in ('float32', 'int32') or type(t.elements) is not int or (t.elements < 0) or (t.payload_bytes != 4 * t.elements):
            raise SourcePlanIncomplete('constructor backend source dtype/extent mismatch')
    source_qpos_dtype = str(descriptor.qpos0.dtype)
    if source_qpos_dtype not in ('float32', 'float64') or not descriptor.qpos0.flags.c_contiguous:
        raise SourcePlanIncomplete('original constructor qpos0 source layout/dtype mismatch')
    deterministic = torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory
    sites = []

    def site(name, route, size, *, cast=0, host_list=0, wait=False, fill=False):
        size = _count(name + '.bytes', size)
        chunks = size + ((1 << (32 if fill else 31)) - 1) >> (32 if fill else 31)
        sites.append(StateBackendSite(name, route if size else 'empty_no_blit_or_wait', size, cast, host_list, 0, 0, 0, chunks, 'COMMIT_AND_WAIT_requested' if size and wait else 'NONE'))
    for t in terms.pending_uploads:
        suffix = t.role.removeprefix('constructor.state.upload.')
        if suffix in ('_qpos', '_qvel'):
            cast = t.payload_bytes if t.elements else 0
        elif suffix in ('retained_words', '_eq_active', '_mpos', '_mquat', '_act'):
            cast = 0
        else:
            raise SourcePlanIncomplete('unmapped constructor upload source: ' + t.role)
        site(t.role, 'contiguous_HOST_to_MPS_blit', t.payload_bytes, cast=cast, wait=True)
    clone_fields = {('_qpos',), ('_qvel',), ('_eq_active',), ('_mpos',), ('_mquat',), ('_act',), ('_precision', 'qpos_shadow'), ('_precision', 'qvel_shadow')}
    host_arrays = {('_precision_default',), ('_history',), ('_userdata',), ('_plugin_state',)}
    host_lists = {('_precision', 'dims'), ('_reset_dims',)}
    zero_fields = {('_precision', 'words'), ('_precision', '_dummy'), ('_qacc',), ('_qacc_warmstart',), ('_time',), ('_status',), ('_row_reset_epoch',), ('_warning_number',), ('_warning_lastinfo',), ('_clear_rows_dims',), ('_strided_copy_dims',), ('_copy_packed_dims',), ('_update_rows_dims',), ('_warning_rows_dims',), ('_reset_mask_i32',), ('_row_operation_mask_i32',), ('_reset_dummy_int',), ('_reset_dummy_float',)}
    reset_keys = {'qpos0', 'eq0', 'mpos0', 'mquat0', 'history0', 'userdata0', 'plugin0'}
    words = None
    for t in terms.residents:
        if t.path in clone_fields:
            site(t.role, 'same_dtype_contiguous_MPS_blit', t.payload_bytes)
        elif t.path in host_arrays:
            site(t.role, 'contiguous_HOST_to_MPS_blit', t.payload_bytes, wait=True)
        elif t.path in host_lists:
            site(t.role, 'CPU_list_tensor_then_HOST_to_MPS_blit', t.payload_bytes, host_list=t.payload_bytes, wait=True)
        elif len(t.path) == 2 and t.path[0] == '_reset_defaults' and (t.path[1] in reset_keys):
            cast = t.payload_bytes if t.path[1] == 'qpos0' and source_qpos_dtype != 'float32' and t.elements else 0
            site(t.role, 'contiguous_HOST_to_MPS_blit', t.payload_bytes, cast=cast, wait=True)
        elif t.path in zero_fields:
            if t.elements and t.path != ('_warning_lastinfo',):
                sites.append(StateBackendSite(t.role + '.deterministic_initial_fill', 'fresh_contiguous_initial_NaN_or_MAX_graph_fill', t.payload_bytes, 0, 0, 0, 4, 0, 0, 'NONE'))
            site(t.role, 'contiguous_zero_MPS_fillBuffer', t.payload_bytes, fill=True)
        else:
            raise SourcePlanIncomplete('unmapped constructor resident backend: ' + t.role)
        if t.path == ('_precision', 'words'):
            words = t
    if words is None:
        raise SourcePlanIncomplete('original retained words copy destination missing')
    site('constructor.state._precision.words.copy_', 'same_dtype_contiguous_MPS_blit', words.payload_bytes)
    return StateBackendTerms(commit, tuple(sites), bool(deterministic), ('SDK allocator/buffer/pool/process overhead UNKNOWN, separately attributed', 'HOST upload page-aligned no-copy MTLBuffer wrappers and command encoders/arguments UNKNOWN', 'source byte/range controls do not establish SDK command-memory byte size'), ('actual source completion/error custody; COMMIT_AND_WAIT request is not an observed successful wait', 'whole simulation constructor and full operation/adoption source factory composition'))

@dataclass(frozen=True)
class ConstructorProgramRecipe:
    profile: str
    programs: tuple
    aliases: tuple
    helpers: tuple
    native_registrations: tuple
    selection_metadata: tuple
    unresolved: tuple

def compile_constructor_program_recipe(model, profile, *, batch_size, coupled_row_count, plugin_registrations, bundled_plugin_model, device='mps'):
    """Real original integrated constructor program selection, not a bound.

    No Metal program/DeviceState or registry factory is instantiated. Selected
    program/helper rows are explicit remaining allocation/owner obligations;
    absence of an implemented family bound never means zero source cost.
    Legacy/shared caller factories stay OPEN and cannot use this component as
    their admission. Program rows describe ownership sites, not execution order.
    """
    import mujoco
    import numpy as np
    from mujoco_metal.stepping import SteppingProfile
    if not isinstance(model, mujoco.MjModel) or not isinstance(profile, SteppingProfile):
        raise TypeError('program recipe requires compiled model and validated profile')
    profiles = ('integrated_euler_v1', 'integrated_scalable_v1', 'integrated_rk4_v1', 'integrated_implicit_v1', 'integrated_implicitfast_v1')
    if profile.name not in profiles:
        raise SourcePlanIncomplete('legacy/shared constructor source factory remains OPEN')
    b = _count('batch_size', batch_size, 1)
    nr = _count('coupled_row_count', coupled_row_count)
    if type(plugin_registrations) is not tuple or device not in ('cpu', 'mps'):
        raise TypeError('original frozen registrations/accounting device required')
    if bool(model.nplugin) != (bundled_plugin_model is not None):
        raise SourcePlanIncomplete('bundled-plugin constructor source selection missing')
    programs, aliases, helpers = ([], [], [])

    def add(root, unit, cls):
        programs.append((root, unit, cls))
    for root, unit, cls in (('_state', 'device_state.py', 'DeviceState'), ('_forward_stages', 'forward_stages.py', 'ForwardStageCoordinator'), ('_smooth', 'smooth_metal.py', 'MetalSmoothDynamics'), ('_integrator', 'integration.py', 'MetalEulerIntegration'), ('_history_program', 'history.py', 'DeviceHistory'), ('_islands', 'islands.py', 'IslandManager')):
        add(root, unit, cls)
    component = profile.name != 'integrated_euler_v1'
    sparse_implicit = profile.name in ('integrated_implicit_v1', 'integrated_implicitfast_v1')
    plan = profile.execution_plan
    stages = {n: bool(plan.is_stage_enabled(n)) for n in ('actuation', 'fixed_tendons', 'passive_forces', 'fluid_forces', 'coupled_constraints', 'sensor_query', 'euler_damping')}
    bindings = tuple(((r.name, r.actuator_user_bindings) for r in plugin_registrations if r.actuator_user_bindings))
    act_disabled = bool(int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_ACTUATION))
    general_actuation = transmissions = False
    if stages['actuation'] or (act_disabled and int(model.na) > 0):
        from mujoco_metal.stateful_actuation import ActuatorModel
        meta = ActuatorModel(model, allow_inherited=True, bundled_plugins=bundled_plugin_model, actuator_user_bindings=bindings)
        bundled_pid = bool(np.any(meta.plugin_actuator_mask))
        general_actuation = bool(meta.needs_general_path or bundled_pid or bindings or ('implicit' in profile.name and int(model.nu) > 0))
        if general_actuation:
            add('_actuators', 'stateful_actuation.py', 'MetalActuators')
        elif stages['actuation']:
            transmissions = True
            add('_transmissions', 'transmissions.py', 'MetalTransmissions')
    spatial_tendons = False
    if stages['fixed_tendons']:
        add('_tendons', 'tendons.py', 'MetalFixedTendonDynamics')
        from mujoco_metal.spatial_tendons import SpatialTendonModel
        spatial_tendons = bool(SpatialTendonModel(model).has_spatial)
        if spatial_tendons:
            add('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics')
    if stages['passive_forces']:
        add('_passive', 'passive.py', 'MetalPassiveForces')
    if stages['fluid_forces']:
        add('_fluid', 'fluid.py', 'MetalInertiaBoxFluid')
    if stages['coupled_constraints']:
        add('_coupled_constraints', 'coupled_constraints.py', 'MetalCoupledConstraints')
    if stages['sensor_query']:
        add('_sensors', 'sensors.py', 'SensorProgram')
    flex = bool(int(model.nflex) > 0)
    if flex:
        add('_flex', 'flex.py', 'MetalFlex')
    if component:
        add('_component_solver', 'component_solve.py', 'MetalComponentMassSolver')
        if sparse_implicit:
            add('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve')
            add('_velocity_derivative_values', 'velocity_derivative.py', 'MetalVelocityDerivativeValues')
    else:
        add('_solver', 'smooth_solve.py', 'MetalDenseSolve')
    exact = bool(int(model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT))
    if exact and stages['coupled_constraints'] and (nr > 0) and (int(model.nv) > 0):
        add('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance')
        if not component:
            add('_exact_impedance_dense_solver', 'smooth_solve.py', 'MetalFactorizedSolve')
        helpers.append(('contact_cone_groups', 'constraint_impedance.py', 'compile_contact_cone_groups'))
    if profile.name == 'integrated_implicitfast_v1':
        from mujoco_metal.implicit_midpoint import lower_free_body_midpoints
        if lower_free_body_midpoints(model).nfree:
            add('_midpoint', 'implicit_midpoint.py', 'FreeBodyMidpointProgram')
    if flex and component and sparse_implicit:
        from mujoco_metal.flex_implicit import requires_flex_implicit_correction
        if requires_flex_implicit_correction(model):
            add('_sparse_flex_implicit', 'sparse_flex_implicit.py', 'SparseFlexImplicitCorrection')
    if not component and stages['euler_damping']:
        add('_euler_solver', 'smooth_solve.py', 'MetalSymmetricLDLSolve')
    has_energy_sensors = bool(np.any(np.isin(np.asarray(model.sensor_type), [int(mujoco.mjtSensor.mjSENS_E_POTENTIAL), int(mujoco.mjtSensor.mjSENS_E_KINETIC)])))
    if bool(int(model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_ENERGY)) or has_energy_sensors:
        helpers.append(('energy_storage', 'energy.py', 'build_energy_storage'))
    cable = False
    touch_grid = False
    if bundled_plugin_model is not None:
        cable = any((i.name == 'mujoco.elasticity.cable' for i in bundled_plugin_model.instances))
        if cable:
            add('_cable', 'bundled_cable.py', 'MetalBundledCable')
        if stages['sensor_query']:
            from mujoco_metal.bundled_touch_grid import lower_touch_grid_sensors
            touch_grid = bool(lower_touch_grid_sensors(model, bundled_plugin_model))
            if touch_grid:
                add('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid')
    sensor_enabled = not bool(int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_SENSOR))
    raw_sensor_replacement = bool(stages['sensor_query'] and (not sensor_enabled) and np.any(np.asarray(model.sensor_delay) > 0))
    if raw_sensor_replacement:
        add('_raw_sensor_program', 'sensors.py', 'SensorProgram')
        helpers.append(('raw_sensor_model_copy_SENSOR_cleared', 'simulation.py', '__init__'))
    elif stages['sensor_query']:
        aliases.append(('_raw_sensor_program', '_sensors'))
    if stages['coupled_constraints']:
        aliases.append(('_active_contact_link_workspace', '_coupled_constraints._active_contact_link_workspace'))
    sleep = bool(int(model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_SLEEP) and device == 'mps')
    if sleep:
        add('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler')
        if stages['sensor_query']:
            add('_sensor_sleep_policy', 'sensor_sleep.py', 'SensorSleepPolicy')
        helpers.append(('sleep_initial_reference', 'simulation.py', '_seed_sleep_fk_reference'))
    helpers.append(('final_retained_binding', 'simulation.py', '_bind_position_words'))
    registrations = tuple(((r.name, r.plugin_type.name, int(r.device_workspace_bytes), tuple(r.actuator_user_bindings)) for r in plugin_registrations))
    helpers.append(('_native_plugins', 'extensions.py', 'ExtensionRegistry.instantiate'))
    helpers.append(('native_plugin_rollback_validation', 'simulation.py', '_check_plugin_device_rollback'))
    helpers.append(('native_plugin_role_partition', 'simulation.py', '_partition_force_plugins'))
    roots = [r for r, u, c in programs]
    if len(roots) != len(set(roots)):
        raise SourcePlanIncomplete('duplicate original constructor program owner site')
    selection = tuple(stages.items()) + (('batch', b), ('coupled_rows', nr), ('component_mass', component), ('sparse_implicit', sparse_implicit), ('general_actuation', general_actuation), ('transmissions', transmissions), ('spatial_tendons', spatial_tendons), ('flex', flex), ('diag_exact', exact), ('energy_sensors', has_energy_sensors), ('cable', cable), ('touch_grid', touch_grid), ('raw_sensor_replacement', raw_sensor_replacement), ('sleep', sleep))
    return ConstructorProgramRecipe(profile.name, tuple(programs), tuple(aliases), tuple(helpers), registrations, selection, ('every selected program/helper needs its source allocation, argument, owner and partial-error composition', 'direct simulation Tensor factories and native plugin subtype/output storage source terms', 'actual ordered completion/error custody and full source provider configuration', 'legacy/shared constructor source plans remain OPEN; no resource or functional route waived'))

@dataclass(frozen=True)
class ConstructorDirectTerm:
    role: str
    path: tuple
    shape: tuple
    dtype: str
    elements: int
    element_size: int
    payload_bytes: int

@dataclass(frozen=True)
class ConstructorDirectTerms:
    profile: str
    device: str
    residents: tuple
    unresolved: tuple
    host_payloads: tuple = ()

def compile_constructor_direct_terms(model, descriptor, *, recipe, implicit_euler_damping, passive_damping_enabled, coupled_counts, device='mps'):
    """Original integrated constructor's directly owned Tensor factory group.

    `implicit_euler_damping` is the original validated profile property, not
    a permission/coverage flag. Child programs and energy helper allocations
    retain separate source obligations. These bytes already have counterparts
    in the conservative envelope and must not be added a second time.
    """
    import math
    import numpy as np
    import mujoco
    if not isinstance(recipe, ConstructorProgramRecipe) or type(implicit_euler_damping) is not bool or type(passive_damping_enabled) is not bool:
        raise TypeError('original constructor recipe/profile metadata required')
    if device not in ('cpu', 'mps'):
        raise ValueError('original direct constructor device required')
    flags = dict(recipe.selection_metadata)
    if type(coupled_counts) is not tuple:
        raise TypeError('original immutable coupled lowering counts required')
    counts = dict(coupled_counts)
    if _count('coupled_rows', counts['nr']) != flags['coupled_rows']:
        raise SourcePlanIncomplete('constructor recipe/lowering row metadata differ')
    b = _count('batch', flags['batch'], 1)
    nq, nv, nb, nu, na, nt = (int(getattr(model, n)) for n in ('nq', 'nv', 'nbody', 'nu', 'na', 'ntendon'))
    if int(descriptor.nq) != nq or int(descriptor.nv) != nv or int(descriptor.nbody) != nb:
        raise SourcePlanIncomplete('constructor direct descriptor/model dimensions differ')
    component = flags['component_mass']
    program_roots = {r for r, u, c in recipe.programs}
    terms = []
    host_payloads = []
    if passive_damping_enabled:
        damping_operand = np.asarray(descriptor.dof_damping)
        host_payloads.append(('direct._damping.descriptor_operand', int(damping_operand.nbytes), 'HOST_numpy_logical_alias_unresolved'))
    else:
        host_payloads.append(('direct._damping.disabled_zeros_operand', 8 * nv, 'HOST_numpy_source_temporary'))
    disabled = int(model.opt.disableflags)
    if disabled & (int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP) | int(mujoco.mjtDisableBit.mjDSBL_DAMPER)):
        host_payloads.append(('direct.euler_eligibility.disabled_zeros', nv, 'HOST_numpy_source_temporary'))
    else:
        host_payloads.extend((('direct.euler_eligibility.damping_positive', nv, 'HOST_numpy_source_temporary'), ('direct.euler_eligibility.poly_nonzero', int(np.asarray(model.dof_dampingpoly).size), 'HOST_numpy_source_temporary'), ('direct.euler_eligibility.poly_any', nv, 'HOST_numpy_source_temporary'), ('direct.euler_eligibility.first_or', nv, 'HOST_numpy_source_temporary'), ('direct.euler_eligibility.actuator_index', nv * int(np.asarray(model.jnt_actuatorid).dtype.itemsize), 'HOST_numpy_source_temporary'), ('direct.euler_eligibility.actuator_present', nv, 'HOST_numpy_source_temporary'), ('direct.euler_eligibility.final_or', nv, 'HOST_numpy_source_temporary')))
    host_payloads.append(('direct.euler_eligibility.original_copy', nv, 'HOST_numpy_source_temporary'))

    def add(path, shape, dtype='float32'):
        if any((type(v) is not int or v < 0 for v in shape)):
            raise SourcePlanIncomplete('invalid direct constructor source shape')
        elements = math.prod(shape)
        if elements > (1 << 31) - 1:
            raise SourcePlanIncomplete('direct constructor allocation exceeds int32 elements: ' + repr(path))
        width = {'float32': 4, 'int32': 4, 'bool': 1}[dtype]
        terms.append(ConstructorDirectTerm('constructor.direct.' + '.'.join(path), tuple(path), tuple(shape), dtype, elements, width, width * elements))
    if component:
        for field in ('_component_solution_vector', '_component_solution_low_vector'):
            add((field,), (b, nv))
        nr = flags['coupled_rows'] if flags['coupled_constraints'] else 0
        add(('_component_solve_rhs',), (b, max(nr + 1, 1), nv))
        add(('_component_world_status',), (b,), 'int32')
        if nt:
            from mujoco_metal.model import actuator_tendon_inheritance
            tendon_inheritance = actuator_tendon_inheritance(descriptor)
            inherited = tendon_inheritance[0]
            host_payloads.extend((('direct.tendon_inheritance.' + str(index), int(value.nbytes), 'HOST_numpy_logical_alias_unresolved') for index, value in enumerate(tendon_inheritance) if isinstance(value, np.ndarray)))
            effective = np.asarray(descriptor.tendon_armature, dtype=np.float64) + inherited
            host_payloads.append(('direct.effective_tendon_armature', int(effective.nbytes), 'HOST_numpy_source_temporary'))
            operand = np.asarray(descriptor.tendon_armature)
            if operand.dtype != np.dtype('float64'):
                host_payloads.append(('direct.pending.tendon_armature_float64_cast', 8 * int(operand.size), 'HOST_numpy_source_temporary'))
            host_payloads.extend((('direct.pending.effective_tendon_float32_cast', 4 * int(effective.size), 'HOST_numpy_source_temporary'), ('direct.pending.effective_tendon_nonzero', int(effective.size), 'HOST_numpy_source_temporary'), ('direct.pending.effective_tendon_any', 1, 'HOST_numpy_source_temporary')))
            if np.any(np.asarray(effective, dtype=np.float32) != 0):
                add(('_component_tendon_J',), (b, max(nt, 1), max(nv, 1)))
        add(('_component_damping_deriv',), (b, nv))
    if '_constraint_impedance' in program_roots:
        add(('_exact_impedance_status',), (b,), 'int32')
    add(('_euler_damping_dofs',), (nv,), 'bool')
    for field in ('_rhs', '_rhs_low', '_damped_qvel', '_forward_stage_zero_constraint', '_forward_stage_passive_force', '_forward_stage_actuator_force', '_applied_force', '_next_qvel', '_next_qacc', '_check_qacc_low', '_integration_qacc_low'):
        add((field,), (b, nv))
    add(('_twosum_float',), (8, max(b * nv, 1)))
    add(('_twosum_mask',), (max(b, 1), 1), 'bool')
    add(('_solver_fwdinv',), (b, 2))
    add(('_body_wrench',), (b, nb, 6))
    add(('_control',), (b, nu))
    add(('_damping',), (nv,))
    if implicit_euler_damping:
        if not component:
            add(('_effective_mass',), (b, nv, nv))
        add(('_implicit_damping',), (nv,))
    add(('_success',), (b,), 'bool')
    for field in ('_sensor_plugin_status', '_combined_status', '_next_status'):
        add((field,), (b,), 'int32')
    add(('_next_qpos',), (b, nq))
    add(('_next_time',), (b,))
    add(('_act_dot',), (b, max(na, 1)))
    add(('_act_vel',), (b, max(nu, 1)))
    if na:
        add(('_next_act',), (b, na))
    if flags['fixed_tendons']:
        add(('_forward_position_buffers', 'fixed_tendon_length'), (b, max(nt, 1)))
    if flags['spatial_tendons']:
        add(('_forward_position_buffers', 'spatial_tendons', 'length'), (b, max(nt, 1)))
        add(('_forward_position_buffers', 'spatial_tendons', 'jacobian'), (b, max(nt, 1), max(nv, 1)))
    if flags['general_actuation']:
        add(('_forward_position_buffers', 'actuators', 'length'), (b, nu))
        add(('_forward_position_buffers', 'actuators', 'moment'), (b, nu, max(nv, 1)))
        if not nv:
            add(('_forward_stage_actuator_qvel',), (b, 1))
    if flags['sensor_query']:
        add(('_forward_stage_raw_sensor_rollback',), (b, int(model.nsensordata)))
        if flags['coupled_constraints']:
            pair_count = counts['npairs']
            slot_count = counts['ncontacts_max']
            add(('_sen_pair_live',), (max(_count('pair_count', pair_count), 1),), 'int32')
            add(('_sen_slot_pair',), (_count('slot_count', slot_count),), 'int32')
    if flags['sleep']:
        for kind, width in (('pos', 3), ('quat', 4)):
            for suffix in ('', '_low', '_tail'):
                add(('_sleep_reset_body_' + kind + suffix,), (nb, width))
        add(('_sleep_dof_treeid',), (nv,), 'int32')
        add(('_sleep_qvel',), (b, nv))
        add(('_sleep_zero',), ())
        for field in ('_sleep_fk_previous', '_sleep_fk_refresh'):
            add((field,), (b, max(int(model.ntree), 1)), 'int32')
    roles = [t.role for t in terms]
    if len(set(roles)) != len(roles):
        raise SourcePlanIncomplete('duplicate direct constructor role')
    unresolved = ['child program/helper source allocation/argument/owner composition', 'direct upload/arithmetic backend scalar/argument/temporary and pending/error composition', 'full constructor provider/creation slots and source completion custody']
    if recipe.native_registrations:
        unresolved.append('actual native plugin subtype/output owners, including _native_actuator_force and _native_actuator_qfrc')
    return ConstructorDirectTerms(recipe.profile, device, tuple(terms), tuple(unresolved), host_payloads=tuple(host_payloads))

def bind_constructor_direct_creations(scope, sim, terms):
    """Bind source direct owners only after complete original preflight."""
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorDirectTerms)):
        raise SourcePlanIncomplete('direct creation mapping has no original constructor owner')
    bindings = []
    for term in terms.residents:
        value = sim
        for key in term.path:
            value = value[key] if type(value) is dict else object.__getattribute__(value, '__dict__')[key]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
            raise SourcePlanIncomplete('source direct constructor metadata mismatch: ' + term.role)
        bindings.append((term.role, value))
    for role, tensor in bindings:
        scope.verify_created(role, tensor)

@dataclass(frozen=True)
class ConstructorCoreProgramTerms:
    profile: str
    device: str
    residents: tuple
    pending_temporaries: tuple
    aliases: tuple
    no_initial_mps_tensor_roots: tuple
    host_payloads: tuple
    unresolved: tuple

def compile_constructor_core_program_terms(model, descriptor, *, recipe, timestep, device='mps'):
    """Original core program constructor allocation group, metadata only.

    Uses original source guards/helpers. Explicit workspace payloads are not
    a new aggregate int32 array or a whole physical peak; existing envelope
    charges must be reconciled, not duplicated. Child program code is never
    initialized/executed by this compiler.
    """
    import math
    import numpy as np
    from mujoco_metal.integration import integration_workspace_sizes
    from mujoco_metal.capacity import _check_i32_elements
    from mujoco_metal.smooth_solve import factored_workspace_elements, symmetric_ldl_workspace_elements
    if not isinstance(recipe, ConstructorProgramRecipe) or device not in ('mps', 'cpu'):
        raise TypeError('original constructor recipe/device required')
    flags = dict(recipe.selection_metadata)
    b = _count('batch', flags['batch'], 1)
    nq, nv, nj, nb = (int(getattr(model, n)) for n in ('nq', 'nv', 'njnt', 'nbody'))
    if (int(descriptor.nq), int(descriptor.nv), int(descriptor.njnt), int(descriptor.nbody)) != (nq, nv, nj, nb):
        raise SourcePlanIncomplete('core constructor descriptor/model mismatch')
    selected = {root: cls for root, unit, cls in recipe.programs}
    residents = []
    pending = []
    aliases = []
    empty = []
    host = []

    def add(root, path, shape, dtype='float32', temporary=False):
        if any((type(x) is not int or x < 0 for x in shape)):
            raise SourcePlanIncomplete('invalid core source allocation shape')
        elements = math.prod(shape)
        if elements > (1 << 32) - 1:
            raise SourcePlanIncomplete('core source uint32 backing bound exceeded')
        full = (root,) + tuple(path)
        prefix = 'constructor.program.pending.' if temporary else 'constructor.program.'
        term = ConstructorDirectTerm(prefix + '.'.join(map(str, full)), () if temporary else full, tuple(shape), dtype, elements, 4, 4 * elements)
        (pending if temporary else residents).append(term)
    for root, cls in selected.items():
        if cls in ('MetalDenseSolve', 'MetalSymmetricLDLSolve'):
            factored_workspace_elements(nv, b, 1)
            if cls == 'MetalSymmetricLDLSolve':
                symmetric_ldl_workspace_elements(nv, b, 1)
            for field, shape, dtype in (('_awake_work', (max(b * nv, 1),), 'float32'), ('_awake_dims', (3,), 'int32'), ('_awake_flags', (2,), 'int32'), ('_factor', (max(b * nv * nv, 1),), 'float32'), ('_solution', (max(b * nv, 1),), 'float32'), ('_solution_low', (max(b * nv, 1),), 'float32'), ('_zero_pair_low', (max(b * nv, 1),), 'float32'), ('_pair_work', (max(b * 6 * max(nv, 1), 1),), 'float32'), ('_pair_dims', (4,), 'int32'), ('_empty_int', (1,), 'int32'), ('_status', (b,), 'int32'), ('_all_world_mask', (b,), 'int32'), ('_empty_input', (1,), 'float32'), ('_dims', (3,), 'int32')):
                add(root, (field,), shape, dtype)
            if cls == 'MetalSymmetricLDLSolve':
                add(root, ('_default_dof_ids',), (b, max(nv, 1)), 'int32')
                add(root, ('_default_counts',), (b, 3), 'int32')
                aliases.extend((((root, '_default_awake', 'dof_ids'), (root, '_default_dof_ids')), ((root, '_default_awake', 'counts'), (root, '_default_counts'))))
                if b > 1:
                    add(root, ('default_ids_arange_base',), (max(nv, 1),), 'int32', True)
                    add(root, ('default_counts_upload_base',), (3,), 'int32', True)
                host.append((root + '._default_counts_list_tensor', 12, 'HOST_tensor'))
        elif cls == 'MetalFactorizedSolve':
            nrhs = _count('exact_impedance_rhs', flags['coupled_rows'], 1)
            counts = factored_workspace_elements(nv, b, nrhs)
            for field, shape, dtype in (('_factor', (max(counts['factor'], 1),), 'float32'), ('_pivots', (max(counts['pivots'], 1),), 'int32'), ('_solution', (max(counts['solution'], 1),), 'float32'), ('_factor_status', (b,), 'int32'), ('_status', (b,), 'int32'), ('_empty_input', (1,), 'float32'), ('_dims', (4,), 'int32')):
                add(root, (field,), shape, dtype)
        elif cls == 'MetalEulerIntegration':
            import numbers, struct
            from types import SimpleNamespace
            from mujoco_metal.model import ModelDescriptor, snapshot_descriptor
            from mujoco_metal.integration import _JOINT_FREE, _JOINT_BALL, _JOINT_SLIDE, _JOINT_HINGE
            euler_source = SimpleNamespace()
            if not isinstance(descriptor, ModelDescriptor):
                raise TypeError('model must be a ModelDescriptor')
            if isinstance(b, bool) or not isinstance(b, int):
                raise TypeError('batch_size must be an integer')
            if b <= 0:
                raise ValueError('batch_size must be positive')
            if isinstance(timestep, bool) or not isinstance(timestep, numbers.Real):
                raise TypeError('timestep must be a real number')
            dt = float(timestep)
            source_dt = dt
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError('timestep must be finite and positive')
            try:
                dt = struct.unpack('f', struct.pack('f', dt))[0]
            except (OverflowError, struct.error) as error:
                raise ValueError('timestep must be representable as finite float32') from error
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError('timestep must be representable as positive finite float32')
            from mujoco_metal.model import require_triple_word_domain
            require_triple_word_domain([source_dt], what='timestep')
            euler_source.model = snapshot_descriptor(descriptor)
            if np.any(~np.isin(euler_source.model.jnt_type, (_JOINT_FREE, _JOINT_BALL, _JOINT_SLIDE, _JOINT_HINGE))):
                raise ValueError('integration supports only free, ball, slide, and hinge joints')
            euler_source.batch_size = b
            euler_source.dt = source_dt
            euler_source.nq = euler_source.model.nq
            euler_source.nv = euler_source.model.nv
            euler_source.njnt = euler_source.model.njnt
            euler_source.nbody = euler_source.model.nbody
            max_index = (1 << 32) - 1
            if any((value > (1 << 31) - 1 for value in (euler_source.nq, euler_source.nv, euler_source.njnt, euler_source.nbody, b))):
                raise ValueError("dimensions must fit the shader's signed 32-bit ABI")
            if b * max(euler_source.nq, euler_source.nv) > max_index:
                raise ValueError('state storage dimensions exceed shader indexing range')
            from mujoco_metal.capacity import _check_i32_elements
            for name, count in integration_workspace_sizes(euler_source.nq, euler_source.nv, euler_source.njnt, euler_source.nbody, b).items():
                _check_i32_elements('integration.' + name, count)
            sizes = integration_workspace_sizes(nq, nv, nj, nb, b)
            for name, count in sizes.items():
                _check_i32_elements('integration.' + name, count)
            for field, count in (('_joint_type', nj), ('_joint_qposadr', nj), ('_joint_dofadr', nj), ('_body_jntadr', nb), ('_body_jntnum', nb)):
                add(root, (field,), (max(count, 1),), 'int32')
                if count:
                    host.append((root + '.host.original_Euler.' + field + '.numpy_int32_copy', 4 * count, 'HOST_numpy_source_temporary'))
            add(root, ('_dims',), (5,), 'int32')
            add(root, ('_dt',), (3,))
            for field in ('_zero_words', '_candidate_words', '_output_words'):
                add(root, (field,), (b, 2 * nq + 2 * nv))
            add(root, ('_zero_override_words',), (b, 4 * nv))
            add(root, ('_zero_acc_low',), (b, nv))
            for mode in range(4):
                add(root, ('_velocity_modes', mode), (1,), 'int32')
            for field in ('_sleep_filter', '_dummy_int'):
                add(root, (field,), (1,), 'int32')
            add(root, ('_empty_input',), (1,))
            for field, width in (('_candidate_qpos', nq), ('_candidate_qvel', nv), ('_output_qpos', nq), ('_output_qvel', nv)):
                add(root, (field,), (max(b * width, 1),))
            for field in ('_candidate_time', '_output_time'):
                add(root, (field,), (b,))
            add(root, ('_output_status',), (b,), 'int32')
        elif cls == 'DeviceHistory':
            entries = 0
            occupied = []
            for kind, count in ((0, int(model.nu)), (1, int(model.nsensor))):
                for index in range(count):
                    values = model.actuator_history[index] if kind == 0 else model.sensor_history[index]
                    n, interp = map(int, values)
                    delay = float(model.actuator_delay[index] if kind == 0 else model.sensor_delay[index])
                    period = float(model.sensor_interval[index, 0]) if kind else 0.0
                    if n < 0 or n >= 2 ** 24 or interp not in (0, 1, 2):
                        raise ValueError('invalid history count or interpolation order')
                    if not np.isfinite(delay) or delay < 0 or (not np.isfinite(period)) or (period < 0):
                        raise ValueError('history delay and interval must be finite and nonnegative')
                    if not n:
                        if delay > 0 or period > 0:
                            raise ValueError('delay or interval requires compiled history storage')
                        continue
                    adr = int(model.actuator_historyadr[index] if kind == 0 else model.sensor_historyadr[index])
                    dim = 1 if kind == 0 else int(model.sensor_dim[index])
                    stop = adr + 2 + n * (1 + dim)
                    if adr < 0 or dim <= 0 or stop > int(model.nhistory):
                        raise ValueError('history configuration requires recompiling the model')
                    if any((adr < end and stop > start for start, end in occupied)):
                        raise ValueError('compiled history buffers overlap')
                    occupied.append((adr, stop))
                    entries += 1
            add(root, ('_meta',), (6 * entries,), 'int32')
            add(root, ('_parameters',), (6 * entries,))
            add(root, ('_dims',), (5,), 'int32')
            host.extend(((root + '.entries', 24 * entries, 'HOST_numpy'), (root + '.parameters_staging', 24 * entries, 'HOST_numpy'), (root + '.reset_template', 4 * int(model.nhistory), 'HOST_numpy')))
        elif cls == 'ForwardStageCoordinator':
            empty.append(root)
        elif cls == 'IslandManager':
            empty.append(root)
            host.extend(((root + '.tree_asleep', b * max(int(model.ntree), 1), 'HOST_numpy'), (root + '._stationary_steps', 4 * b * max(int(model.ntree), 1), 'HOST_numpy')))
            ntree = int(model.ntree)
            host.extend(((root + '.partition.body_tree', 4 * nb, 'HOST_numpy'), (root + '.partition.dof_tree', 4 * nv, 'HOST_numpy'), (root + '.partition.tree_sleep_policy', 4 * ntree, 'HOST_numpy')))
            for field in ('body_treeid', 'dof_treeid', 'tree_sleep_policy'):
                original = np.asarray(getattr(model, field))
                if original.dtype != np.dtype('int32'):
                    host.append((root + '.partition.pending_cast.' + field, 4 * original.size, 'HOST_numpy'))
            dof_length = np.asarray(model.dof_length)
            for tree in range(ntree):
                adr = int(model.tree_dofadr[tree])
                count = int(model.tree_dofnum[tree])
                span = dof_length[adr:adr + count].size
                host.append((root + '.partition.tree_dof_length.' + str(tree), 4 * span, 'HOST_numpy'))
                if dof_length.dtype != np.dtype('float32'):
                    host.append((root + '.partition.pending_cast.tree_dof_length.' + str(tree), 4 * span, 'HOST_numpy'))
    roles = [x.role for x in residents + pending]
    if len(set(roles)) != len(roles):
        raise SourcePlanIncomplete('duplicate core constructor source role')
    return ConstructorCoreProgramTerms(recipe.profile, device, tuple(residents), tuple(pending), tuple(aliases), tuple(empty), tuple(host), ('remaining selected smooth/passive/coupled/other program and helper/energy owner allocation terms', 'core HOST upload/cast/arange/contiguous/nonzero fill/inline scalar and encoded-argument backend terms', 'history full layout/reset-value validation and island partition HOST metadata source ownership', 'full constructor provider/creation and actual ordered pending/error completion custody'))

def bind_constructor_core_program_creations(scope, sim, terms):
    """Bind concrete core program fields, including tuple modes and aliases."""
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorCoreProgramTerms)):
        raise SourcePlanIncomplete('core mapping has no exact constructor source owner')

    def resolve(path):
        value = sim
        for key in path:
            value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
        return value
    bindings = []
    for t in terms.residents:
        value = resolve(t.path)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != t.shape or str(value.dtype) != 'torch.' + t.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != t.payload_bytes):
            raise SourcePlanIncomplete('core source allocation metadata mismatch: ' + t.role)
        bindings.append((t.role, value))
    for alias, owner in terms.aliases:
        if resolve(alias) is not resolve(owner):
            raise SourcePlanIncomplete('core source alias identity mismatch')
    for role, tensor in bindings:
        scope.verify_created(role, tensor)

@dataclass(frozen=True)
class ConstructorBackingView:
    path: tuple
    owner_path: tuple
    shape: tuple
    dtype: str
    storage_offset: int
    backing_bytes: int

@dataclass(frozen=True)
class ConstructorSmoothPassiveTerms:
    profile: str
    device: str
    residents: tuple
    pending_temporaries: tuple
    views: tuple
    exact_aliases: tuple
    unresolved: tuple
    host_payloads: tuple = ()

def compile_constructor_smooth_passive_terms(model, descriptor, *, recipe, mass_storage, velocity_derivative_layout=None, device='mps'):
    """Nested original smooth/passive allocation owners, not an operation plan.

    Structural/layout helpers are original HOST functions; no native class,
    Tensor factory or CPU dynamics executes. Final aliases share full backing;
    superseded first FK workspace and copy sources retain distinct pending
    creation roles. Backend/scalar/error lifetime composition is still open.
    """
    import math
    import numpy as np
    from mujoco_metal import metal_kinematics as fk
    from mujoco_metal import smooth_metal as sm
    from mujoco_metal.source_rigid import _source_constants, source_rigid_position_words
    from mujoco_metal.model import actuator_joint_inheritance, actuator_tendon_inheritance
    from mujoco_metal.mass_layout import compile_tree_mass_layout
    from mujoco_metal.passive import passive_workspace_sizes
    if not isinstance(recipe, ConstructorProgramRecipe) or device not in ('mps', 'cpu'):
        raise TypeError('original recipe/accounting device required')
    if mass_storage not in ('dense', 'block_sparse'):
        raise ValueError('original mass storage required')
    flags = dict(recipe.selection_metadata)
    b = _count('batch', flags['batch'], 1)
    nq, nv, nb, nj, ng, ns, nm = (int(getattr(model, k)) for k in ('nq', 'nv', 'nbody', 'njnt', 'ngeom', 'nsite', 'nmocap'))
    if tuple((int(getattr(descriptor, k)) for k in ('nq', 'nv', 'nbody', 'njnt', 'ngeom', 'nsite', 'nmocap'))) != (nq, nv, nb, nj, ng, ns, nm):
        raise SourcePlanIncomplete('nested constructor model/descriptor mismatch')
    nt = int(np.max(np.asarray(descriptor.body_treeid), initial=-1)) + 1
    selected = {root: cls for root, unit, cls in recipe.programs}
    residents = []
    pending = []
    views = []
    aliases = []
    host_payloads = []

    def add(path, shape, dtype='float32', temporary=False, label=None):
        shape = tuple((int(v) for v in shape))
        if any((v < 0 for v in shape)):
            raise SourcePlanIncomplete('negative nested backing')
        count = math.prod(shape)
        if count > (1 << 32) - 1:
            raise SourcePlanIncomplete('nested uint32 backing exceeded')
        role = ('constructor.nested.pending.' if temporary else 'constructor.nested.') + (label or '.'.join(map(str, path)))
        term = ConstructorDirectTerm(role, () if temporary else tuple(path), shape, dtype, count, 4, 4 * count)
        (pending if temporary else residents).append(term)
        return term

    def view(path, owner, shape, dtype, offset, owner_bytes):
        views.append(ConstructorBackingView(tuple(path), tuple(owner), tuple((int(v) for v in shape)), dtype, int(offset), int(owner_bytes)))
    counts = dict(nq=nq, nbody=nb, njnt=nj, ngeom=ng, nsite=ns, nmocap=nm, ntree=nt)
    fk_sizes = fk._kinematics_backing_word_sizes_from_counts(counts, b)
    offsets, arena = fk._fk_output_layout(descriptor, b)

    def add_fk(root, replaced_first=False):
        root = tuple(root)
        out = root + ('_workspace', 'outputs')
        for k, dt in (('static_int', 'int32'), ('static_float', 'float32')):
            static_term = add(root + ('_arrays', k), (fk_sizes[k],), dt)
            host_payloads.append(('.'.join(root) + '.host.fk.packed.' + k, static_term.payload_bytes, 'HOST_numpy_source_concatenate'))
        specs = [('pose_output', (arena,), 'float32'), ('dims', (fk_sizes['dims'],), 'int32'), ('auxiliary', (fk_sizes['auxiliary'],), 'float32'), ('position_words', (max(2 * b * nq, 1),), 'float32'), ('qpos', (max(b * nq, 1),), 'float32'), ('tree_awake', (b, max(nt, 1)), 'int32'), ('tree_awake_cast', (b, max(nt, 1)), 'int32'), ('all_world_mask', (b,), 'int32')]
        for k, shape, dt in specs:
            add(out + (k,), shape, dt)
            if replaced_first:
                add(out + (k,), shape, dt, True, label='.'.join(root) + '.first_workspace.' + k)
        for name, count_name, width in fk._FK_OUTPUTS:
            shape = (max(b * int(getattr(descriptor, count_name)) * width, 1),)
            view(out + (name,), out + ('pose_output',), shape, 'float32', offsets[name], 4 * arena)
        mocap_words = b * nm * 7 if nm else 1
        awake = mocap_words + 2 * nb
        valid = awake + b * max(nt, 1)
        mismatch = valid + b
        view(out + ('cache_valid',), out + ('auxiliary',), (b,), 'float32', valid, 4 * fk_sizes['auxiliary'])
        view(out + ('pose_mismatch',), out + ('auxiliary',), (b, max(nt, 1)), 'int32', mismatch, 4 * fk_sizes['auxiliary'])
        if nb:
            for epoch in ('first', 'final') if replaced_first else ('only',):
                for name in ('body_treeid', 'body_mocapid'):
                    aux_term = add(root + (name,), (nb,), 'float32', True, label='.'.join(root) + '.' + epoch + '_aux_upload.' + name)
                    operand = getattr(descriptor, name)
                    if not isinstance(operand, np.ndarray) or operand.shape != (nb,) or (not operand.flags.c_contiguous):
                        raise SourcePlanIncomplete('original FK auxiliary NumPy operand layout differs')
                    label = '.'.join(root) + '.host.' + epoch + '_aux_upload.' + name
                    if operand.dtype != np.dtype('float32'):
                        host_payloads.append((label + '.numpy_float32_cast', aux_term.payload_bytes, 'HOST_numpy_source_temporary'))
                    host_payloads.append((label + '.original_copy', aux_term.payload_bytes, 'HOST_numpy_source_temporary'))
    for root, cls in selected.items():
        if cls == 'MetalSmoothDynamics':
            add_fk((root, '_fk'), replaced_first=True)
            host = fk._prepare_host_arrays(descriptor)
            host_payloads.extend(((root + '.host.initial.' + name, int(value.nbytes), 'HOST_numpy_logical_alias_unresolved') for name, value in host.items() if isinstance(value, np.ndarray)))
            joint_inheritance = actuator_joint_inheritance(descriptor, tendon_ok=True)
            arm_fold = joint_inheritance[0]
            tendon_inheritance = actuator_tendon_inheritance(descriptor)
            tendon_arm = tendon_inheritance[0]
            for label, outputs in (('joint_inheritance', joint_inheritance), ('tendon_inheritance', tendon_inheritance)):
                host_payloads.extend(((root + '.host.' + label + '.' + str(index), int(value.nbytes), 'HOST_numpy_logical_alias_unresolved') for index, value in enumerate(outputs) if isinstance(value, np.ndarray)))
            effective = np.asarray(descriptor.tendon_armature, dtype=np.float64) + tendon_arm
            if np.any(~np.isfinite(effective)):
                raise ValueError('effective tendon armature must be finite')
            raw = np.asarray(descriptor.dof_M0, dtype=np.float64).reshape(-1)
            host['dof_M0_low'] = (raw - host['dof_M0'][:raw.size]).astype(np.float32) if raw.size else np.zeros(1, np.float32)
            original_armature = host['dof_armature']
            host['dof_armature'] = np.asarray(np.asarray(host['dof_armature'], dtype=np.float64) + arm_fold, dtype=np.float32)
            host_payloads.extend(((root + '.host.effective_tendon_armature', int(effective.nbytes), 'HOST_numpy_logical_alias_unresolved'), (root + '.host.dof_M0_low', int(host['dof_M0_low'].nbytes), 'HOST_numpy_logical_alias_unresolved'), (root + '.host.dof_armature', int(host['dof_armature'].nbytes), 'HOST_numpy_logical_alias_unresolved')))
            if raw.size:
                host_payloads.append((root + '.host.pending.dof_M0_subtract', 8 * int(raw.size), 'HOST_numpy_source_temporary'))
            if np.asarray(original_armature).dtype != np.dtype('float64'):
                host_payloads.append((root + '.host.pending.armature_float64_cast', 8 * int(np.asarray(original_armature).size), 'HOST_numpy_source_temporary'))
            host_payloads.append((root + '.host.pending.armature_add', 8 * int(host['dof_armature'].size), 'HOST_numpy_source_temporary'))
            layout = compile_tree_mass_layout(host['body_treeid'], host['dof_bodyid'][:nv], tendon_treeid=np.asarray(descriptor.tendon_treeid, dtype=np.int32), tendon_treenum=np.asarray(descriptor.tendon_treenum, dtype=np.int32), tendon_armature=effective, tendon_j_rowadr=np.asarray(descriptor.tendon_j_rowadr, dtype=np.int32), tendon_j_rownnz=np.asarray(descriptor.tendon_j_rownnz, dtype=np.int32), tendon_j_colind=np.asarray(descriptor.tendon_j_colind, dtype=np.int32), mass_rowadr=np.asarray(descriptor.mass_rowadr, dtype=np.int32), mass_rownnz=np.asarray(descriptor.mass_rownnz, dtype=np.int32), mass_colind=np.asarray(descriptor.mass_colind, dtype=np.int32))
            host_payloads.extend(((root + '.host.layout.' + name, int(value.nbytes), 'HOST_numpy_logical_alias_unresolved') for name, value in layout.items() if isinstance(value, np.ndarray)))
            for name in sm._DEVICE_ARRAYS:
                a = host[name]
                add((root, '_arrays', name), (int(a.size),), 'int32' if a.dtype.kind in 'iu' else 'float32')
            meta, constants = _source_constants(descriptor, np.asarray(descriptor.dof_armature, dtype=np.float64) + arm_fold)
            host_payloads.extend(((root + '.host.source_rigid.meta', int(meta.nbytes), 'HOST_numpy_logical_alias_unresolved'), (root + '.host.source_rigid.constants', int(constants.nbytes), 'HOST_numpy_logical_alias_unresolved')))
            if not int(meta.size):
                host_payloads.append((root + '.host.source_rigid.original_meta_fallback', 4, 'HOST_numpy_source_temporary'))
            add((root, '_source_rigid', 'meta'), (max(int(meta.size), 1),), 'int32')
            add((root, '_source_rigid', 'constants'), (int(constants.size),))
            pw = source_rigid_position_words(descriptor)
            vw = 3 * (18 * nb + 6 * nv)
            fk._validate_workspace_index_capacity(b, {'source_rigid.position': b * pw, 'source_rigid.velocity': b * vw}, {'nbody': nb, 'nv': nv})
            add((root, '_source_rigid', 'position_packet'), (b, pw))
            add((root, '_source_rigid', 'velocity_packet'), (b, vw))
            add((root, '_source_rigid', 'dims'), (7,), 'int32')
            if velocity_derivative_layout is None:
                add((root, '_bias_column_offsets'), (1,), 'int32')
                for name in ('_bias_empty_index', '_bias_edge_rows', '_bias_edge_slots'):
                    aliases.append(((root, name), (root, '_bias_column_offsets')))
            else:
                if int(velocity_derivative_layout.diagonal_slots.size) != nv:
                    raise ValueError('velocity derivative layout nv mismatch')
                edges = velocity_derivative_layout.column_edge_map()
                for field, a in zip(('_bias_column_offsets', '_bias_edge_rows', '_bias_edge_slots'), edges):
                    column_term = add((root, field), (int(a.size),), 'int32')
                    host_payloads.append((root + '.host.column_map.' + field + '.original_returned', column_term.payload_bytes, 'HOST_numpy_logical_alias_unresolved'))
                    host_payloads.append((root + '.host.column_map.' + field + '.original_copy', column_term.payload_bytes, 'HOST_numpy_source_temporary'))
            for field, a, guard in (('_tree_layout_device', layout['component_packed'], False), ('_dof_treeid_device', layout['dof_treeid'], True), ('_tendon_treeid_device', descriptor.tendon_treeid, False), ('_tendon_treenum_device', descriptor.tendon_treenum, False), ('_tendon_j_rowadr_device', descriptor.tendon_j_rowadr, False), ('_tendon_j_rownnz_device', descriptor.tendon_j_rownnz, False), ('_tendon_j_colind_device', descriptor.tendon_j_colind, True), ('_mass_rowadr_device', descriptor.mass_rowadr, False), ('_mass_rownnz_device', descriptor.mass_rownnz, False), ('_mass_colind_device', descriptor.mass_colind, True)):
                size = int(np.asarray(a).size)
                static_term = add((root, field), (max(size, 1) if guard else size,), 'int32')
                if field == '_tree_layout_device':
                    host_payloads.append((root + '.host.' + field + '.original_copy', 4 * size, 'HOST_numpy_source_temporary'))
                elif field != '_dof_treeid_device':
                    if np.asarray(a).dtype != np.dtype('int32'):
                        host_payloads.append((root + '.host.' + field + '.numpy_int32_cast', 4 * size, 'HOST_numpy_source_temporary'))
                    host_payloads.append((root + '.host.' + field + '.original_copy', 4 * size, 'HOST_numpy_source_temporary'))
                if guard and (not size):
                    host_payloads.append((root + '.host.' + field + '.original_empty_fallback', static_term.payload_bytes, 'HOST_numpy_source_temporary'))
            armature_term = add((root, '_effective_tendon_armature_device'), (max(int(effective.size), 1),))
            host_payloads.append((root + '.host.effective_tendon_armature_retained_float32', 4 * int(effective.size), 'HOST_numpy_source_temporary'))
            host_payloads.append((root + '.host.effective_tendon_armature_upload_float32', 4 * int(effective.size), 'HOST_numpy_source_temporary'))
            if not int(effective.size):
                host_payloads.append((root + '.host.effective_tendon_armature.original_empty_fallback', armature_term.payload_bytes, 'HOST_numpy_source_temporary'))
            nnz = int(layout['nnz'])
            block = mass_storage == 'block_sparse'
            smooth_cache_sizes = sm.position_context_workspace_sizes(descriptor, b, mass_storage=mass_storage, component_nnz=nnz)
            smooth_bias_sparse_scratch = b * nv * 6 * (3 * nb + nv) if velocity_derivative_layout is not None else 0
            fk._validate_workspace_index_capacity(b, {}, {})
            fk._validate_workspace_index_capacity(b, {'mass': b * nv * nv if mass_storage == 'dense' else 0, 'mass_blocks': b * nnz if mass_storage == 'block_sparse' else 0, 'mass_low': b * (nv * nv if mass_storage == 'dense' else nnz), 'mass_sparse_product': b * nv, 'mass_armature': b * (nv * nv if mass_storage == 'dense' else nnz), 'tree_layout': int(layout['component_packed'].size), 'dof_treeid': max(nv, 1), 'tendon_j_structure': int(descriptor.ntendon_jnnz + 3 * descriptor.ntendon), 'mass_j_structure': int(descriptor.nmass_nnz + 2 * descriptor.nv), 'root_com': b * nb * 3, 'cdof': b * nv * 6, 'crb': b * nb * 36, 'local_inertia': b * nb * 36, 'qvel': b * nv, 'bias_velocity_words': 3 * b * nv, 'bias': b * nv, 'bias_low': b * nv, 'cvel_low': b * nb * 6, 'cdof_dot_low': b * nv * 6, 'cacc_low': b * nb * 6, 'body_force_low': b * nb * 6, 'cvel': b * nb * 6, 'cdof_dot': b * nv * 6, 'cacc': b * nb * 6, 'body_force': b * nb * 6, 'awake_ids': b * (2 * max(nb, 1) + max(nv, 1)), 'awake_counts': b * 3, 'pose_status': b, 'bias_derivative_dims': 12, 'bias_sparse_scratch': smooth_bias_sparse_scratch, **smooth_cache_sizes}, {'nbody': nb, 'njnt': descriptor.njnt, 'nv': nv, 'ntree': int(layout['ntree']), 'tree_mass_nnz': nnz})
            ws = (root, '_workspace')
            sizes = {'mass_blocks' if block else 'mass': b * (nnz if block else nv * nv), 'mass_low': b * (nnz if block else nv * nv), 'mass_sparse_product': b * nv, 'mass_zero_blocks': b * nnz, 'mass_armature': b * (nnz if block else nv * nv), 'root_com': 3 * b * nb, 'cdof': 6 * b * nv, 'crb': 36 * b * nb, 'local_inertia': 36 * b * nb, 'qvel': b * nv, 'bias_velocity_words': 3 * b * nv, 'bias': b * nv, 'bias_low': b * nv, 'cvel': 6 * b * nb, 'cdof_dot': 6 * b * nv, 'cacc': 6 * b * nb, 'body_force': 6 * b * nb, 'cvel_low': 6 * b * nb, 'cdof_dot_low': 6 * b * nv, 'cacc_low': 6 * b * nb, 'body_force_low': 6 * b * nb}
            if velocity_derivative_layout is not None:
                sizes['bias_derivative_scratch'] = b * nv * 6 * (3 * nb + nv)
            for field, size in sizes.items():
                add(ws + (field,), (max(size, 1),))
            add(ws + ('pose_status',), (b,), 'int32')
            for field, size in (('mass_dims', 4), ('pose_finite_dims', 5), ('bias_derivative_dims_dense', 6), ('bias_derivative_dims_sparse', 6), ('mass_layout_dims', 5 + b), ('mass_matvec_dims', 4 + b), ('energy_velocity_dims', 3 + b), ('tendon_armature_dims', 7), ('bias_dims', 4), ('disableflags', 1)):
                add(ws + (field,), (size,), 'int32')
            awake = ws + ('all_awake_lists',)
            for field, width in (('body_ids', max(nb, 1)), ('parent_ids', max(nb, 1)), ('dof_ids', max(nv, 1)), ('body_mask', max(nb, 1))):
                add(awake + (field,), (b, width), 'int32')
            for field in ('body_count', 'parent_count', 'dof_count'):
                add(awake + (field,), (b,), 'int32')
            add(awake + ('counts',), (b, 3), 'int32')
            add(awake + ('list_dims',), (4,), 'int32')
            add(ws + ('all_tree_awake',), (b, max(int(layout['ntree']), 1)), 'int32')
            for label, words in (('all_body', nb), ('all_parent', max(nb - 1, 0)), ('all_dof', nv), ('body_ids_seed', max(nb, 1)), ('parent_ids_seed', max(nb, 1)), ('dof_ids_seed', max(nv, 1)), ('body_ids_tile', b * max(nb, 1)), ('parent_ids_tile', b * max(nb, 1)), ('dof_ids_tile', b * max(nv, 1)), ('counts_seed', 3), ('counts_tile', 3 * b)):
                host_payloads.append((root + '.host.original_awake.' + label, 4 * words, 'HOST_numpy_source_temporary'))
            shapes = sm.position_context_shapes(descriptor, b, mass_storage=mass_storage, component_nnz=nnz)
            caches = sm.position_context_workspace_sizes(descriptor, b, mass_storage=mass_storage, component_nnz=nnz)
            for name, shape in shapes.items():
                dtype = 'int32' if name == 'pose_status' else 'float32'
                count = caches['position_cache.' + name]
                add((root, '_position_buffers', name), (count,), dtype)
                view((root, '_position_views', name), (root, '_position_buffers', name), shape, dtype, 0, 4 * count)
        elif cls == 'MetalPassiveForces':
            import mujoco
            from mujoco_metal.passive import PassiveForceModel
            from mujoco_metal.model import load_model
            passive_meta = PassiveForceModel(model)
            passive_workspace_sizes(passive_meta, b)
            passive_descriptor = load_model(model)
            add_fk((root, '_fk'))
            spring_disabled = bool(passive_meta.disableflags & int(mujoco.mjtDisableBit.mjDSBL_SPRING))
            damper_disabled = bool(passive_meta.disableflags & int(mujoco.mjtDisableBit.mjDSBL_DAMPER))
            passive_dims_base = [passive_meta.nq, passive_meta.nv, passive_meta.njnt, passive_meta._num_poly, int(spring_disabled), int(damper_disabled), passive_meta.nbody]
            gravity_disabled = bool(passive_meta.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)) or (spring_disabled and damper_disabled)
            passive_projection_dims_base = [passive_meta.nbody, passive_meta.njnt, passive_meta.nv, int(gravity_disabled)]
            for passive_field, passive_value, passive_dtype in (('_qadr', passive_meta.qadr, 'int32'), ('_dadr', passive_meta.dadr, 'int32'), ('_type', passive_meta.jnt_type, 'int32'), ('_ref', passive_meta.springref, 'float32'), ('_stiff', passive_meta.stiffness, 'float32'), ('_spoly', passive_meta.springpoly.reshape(-1), 'float32'), ('_damp', passive_meta.damping, 'float32'), ('_dpoly', passive_meta.damperpoly.reshape(-1), 'float32'), ('_dims', passive_dims_base + [1] * (b or 1), 'int32'), ('_body_parentid', getattr(passive_descriptor, 'body_parentid'), 'int32'), ('_body_jntadr', getattr(passive_descriptor, 'body_jntadr'), 'int32'), ('_body_jntnum', getattr(passive_descriptor, 'body_jntnum'), 'int32'), ('_jnt_bodyid', getattr(passive_descriptor, 'jnt_bodyid'), 'int32'), ('_body_mass', passive_meta.body_mass, 'float32'), ('_body_gravcomp', passive_meta.body_gravcomp, 'float32'), ('_jnt_actgravcomp', passive_meta.jnt_actgravcomp, 'int32'), ('_gravity', passive_meta.gravity, 'float32'), ('_projection_dims', passive_projection_dims_base + [1] * (b or 1), 'int32'), ('_gravcomp_dims', [passive_meta.nbody, passive_meta.njnt, passive_meta.nv, passive_projection_dims_base[3]] + [1] * (b or 1), 'int32')):
                passive_array = np.array(passive_value, dtype=np.int32 if passive_dtype == 'int32' else np.float32, order='C', copy=True)
                if passive_array.dtype == np.float32 and (not np.all(np.isfinite(passive_array))):
                    raise ValueError('passive constants must be finite and float32-representable')
                host_payloads.append((root + '.host.original_passive.' + passive_field + '.numpy_copy', int(passive_array.nbytes), 'HOST_numpy_source_temporary'))
                if not int(passive_array.size):
                    host_payloads.append((root + '.host.original_passive.' + passive_field + '.empty_fallback', 4, 'HOST_numpy_source_temporary'))
                passive_shape = tuple((int(v) for v in passive_array.shape)) if passive_array.size else (1,)
                add((root, passive_field), passive_shape, passive_dtype)
            add((root, '_dummy'), (1,), 'float32')
            add((root, '_dummy_int'), (1,), 'int32')
            add((root, '_sleep_filter'), (1,), 'int32')
            add((root, '_projection_accumulate'), (1,), 'int32')
            add((root, '_projection_clear'), (1,), 'int32')
            add((root, '_wrench'), (b or 1, passive_meta.nbody, 6), 'float32')
            add((root, '_gravcomp_output'), (b, max(passive_meta.nv, 1)), 'float32')
            add((root, '_gravcomp_zero_wrench'), (b, passive_meta.nbody, 6), 'float32')
    roles = [t.role for t in residents + pending]
    if len(roles) != len(set(roles)):
        raise SourcePlanIncomplete('duplicate nested source creation')
    return ConstructorSmoothPassiveTerms(recipe.profile, device, tuple(residents), tuple(pending), tuple(views), tuple(aliases), ('remaining coupled/other selected program and helper/energy allocation/owner terms', 'original full constructor value/layout validation, HOST snapshots/conversions and encoded argument/scalar source terms', 'smooth sparse velocity/layout individual guards and complete original workspace address composition', 'actual creation-site hooks/provider plus ordered superseded/upload backing custody and partial-error completion', 'legacy/shared/operation/adoption source factories and all native validation remain OPEN'), host_payloads=tuple(host_payloads))

def bind_constructor_smooth_passive_creations(scope, sim, terms):
    """Metadata-only final concrete backing/view mapping, before publication."""
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorSmoothPassiveTerms)):
        raise SourcePlanIncomplete('nested mapping has no exact constructor owner')

    def resolve(path):
        value = sim
        for key in path:
            value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
        return value
    bindings = []
    for t in terms.residents:
        value = resolve(t.path)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != t.shape or str(value.dtype) != 'torch.' + t.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != t.payload_bytes):
            raise SourcePlanIncomplete('nested source backing metadata mismatch: ' + t.role)
        bindings.append((t.role, value))
    for v in terms.views:
        value, owner = (resolve(v.path), resolve(v.owner_path))
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != v.shape or str(value.dtype) != 'torch.' + v.dtype or (value.device.type != terms.device) or (value.storage_offset() != v.storage_offset) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != v.backing_bytes) or (value.untyped_storage()._cdata != owner.untyped_storage()._cdata):
            raise SourcePlanIncomplete('nested source view/backing mismatch')
    for path, owner in terms.exact_aliases:
        if resolve(path) is not resolve(owner):
            raise SourcePlanIncomplete('nested source alias mismatch')
    for role, tensor in bindings:
        scope.verify_created(role, tensor)

def _original_coupled_initial_numpy_layout(model, d, geometry, source_analytic):
    """Source shapes only; never compute or replace original upload values.

    The original lowerer owns these typed arrays. Shape guards below read
    metadata only, before device construction; no lowerer/helper is replayed.
    Conditional placeholders, concatenations and flattening mirror the
    original initial _constants dictionary, not the final packed headers.
    This is not a complete constructor HOST peak or lifetime certificate.
    """
    import numpy as np
    nq, nv, nj, ne, nr, nb, ng, ns, npair, nc, nt = (int(getattr(d, k)) for k in ('nq', 'nv', 'njnt', 'neq', 'nr', 'nbody', 'ngeom', 'nsite', 'npairs', 'ncontacts_max', 'ntendon'))

    def leaf(owner, name, shape, dtype):
        value = getattr(owner, name)
        if not isinstance(value, np.ndarray) or value.shape != tuple(shape) or str(value.dtype) != dtype:
            raise SourcePlanIncomplete('original coupled operand metadata differs: ' + name)
    for name, size, dtype in (('joint_qposadr', nj, 'int32'), ('qpos0', nq, 'float32'), ('joint_dofadr', nj, 'int32'), ('joint_type', nj, 'int32'), ('joint_limited', nj, 'uint8'), ('joint_margin', nj, 'float32'), ('dof_frictionloss', nv, 'float32'), ('dof_invweight0', nv, 'float32'), ('eq_type', ne, 'int32'), ('eq_objtype', ne, 'int32'), ('eq_rowadr', ne, 'int32'), ('eq_rownum', ne, 'int32'), ('geom_type', ng, 'int32'), ('geom_rbound', ng, 'float32'), ('geom_bodyid', ng, 'int32'), ('body_parentid', nb, 'int32'), ('body_jntadr', nb, 'int32'), ('body_jntnum', nb, 'int32'), ('geom1', npair, 'int32'), ('geom2', npair, 'int32'), ('margin', npair, 'float32'), ('gap', npair, 'float32'), ('condim', npair, 'int32'), ('contact_condim_packed', 3 * nc, 'int32'), ('pair_contact_offset', npair + 1, 'int32')):
        leaf(d, name, (size,), dtype)
    for name, shape, dtype in (('joint_range', (max(nj, 1), 2), 'float32'), ('joint_sol_params', (max(nj, 1), 7), 'float32'), ('dof_sol_params', (max(nv, 1), 7), 'float32'), ('eq_obj', (max(ne, 1), 2), 'int32'), ('eq_data', (max(ne, 1), 11), 'float32'), ('eq_sol_params', (max(ne, 1), 14), 'float32'), ('geom_size', (ng, 3), 'float32'), ('body_invweight0', (nb, 2), 'float32'), ('solref', (npair, 2), 'float32'), ('solimp', (npair, 5), 'float32'), ('friction', (npair, 5), 'float32'), ('solreffriction', (npair, 2), 'float32'), ('contact_friction', (nc, 5), 'float32'), ('contact_solreffriction', (nc, 2), 'float32'), ('pair_const_lo', (npair, 23), 'float32'), ('pair_const_tail', (npair, 23), 'float32'), ('ten_length_map', (max(nt, 1), max(nq, 1)), 'float32'), ('ten_moment_map', (max(nt, 1), max(nv, 1)), 'float32')):
        leaf(d, name, shape, dtype)
    if d.dof_invweight0_low is not None:
        leaf(d, 'dof_invweight0_low', (nv,), 'float32')
    if d.body_invweight0_low is not None:
        leaf(d, 'body_invweight0_low', (nb, 2), 'float32')
    if npair:
        leaf(d, 'pair_margin_source_words', (3 * npair,), 'float32')
    for name, width, dtype in (('ten_limited', 1, 'int32'), ('ten_range', 2, 'float32'), ('ten_margin', 1, 'float32'), ('ten_length0', 1, 'float32'), ('ten_invweight0', 1, 'float32'), ('ten_solref_lim', 2, 'float32'), ('ten_solimp_lim', 5, 'float32'), ('ten_frictionloss', 1, 'float32'), ('ten_solref_fri', 2, 'float32'), ('ten_solimp_fri', 5, 'float32')):
        leaf(d, name, (max(nt, 1), width) if width != 1 else (max(nt, 1),), dtype)
    for name, size in (('site_bodyid', ns), ('body_rootid', nb), ('body_weldid', nb), ('body_dofadr', nb), ('body_dofnum', nb), ('dof_parentid', nv), ('dof_bodyid', nv), ('dof_jntid', nv)):
        leaf(model, name, (size,), 'int32')
    leaf(model, 'geom_size', (ng, 3), 'float64')
    leaf(d, 'mesh_hull', (int(d.mesh_hull.size),), 'float32')
    leaf(d, 'mesh_hull_info', (9 * ng,), 'int32')
    flex = d.flex_contact_descriptor
    nf = 0 if flex is None else _count('original flex slot count', flex.slot_count)
    if nf:
        leaf(flex, 'friction', (nf, 5), 'float32')
        for name in ('condim', 'row_start', 'cone'):
            leaf(flex, name, (nf,), 'int32')
        if int(np.__version__.split('.')[0]) < 2:
            raise SourcePlanIncomplete('original flex offset promotion source requires NumPy2')
    rows = []

    def row(name, count, dtype='float32'):
        rows.append((name, (int(count),), dtype))
    row('joint_qposadr', max(nj, 1), 'int32')
    row('qpos0', max(nq, 1))
    row('joint_dofadr', max(nj, 1), 'int32')
    row('joint_limited', max(nj, 1), 'uint8')
    row('joint_limit_params', 3 * max(nj, 1))
    row('joint_sol_params', 7 * max(nj, 1))
    row('dof_frictionloss', max(nv, 1))
    row('dof_invweight0', 2 * max(nv, 1))
    row('dof_sol_params', 7 * max(nv, 1))
    row('eq_obj', 2 * max(ne, 1), 'int32')
    row('eq_data', 11 * max(ne, 1))
    row('eq_sol_params', 14 * max(ne, 1))
    for name in ('eq_type', 'eq_objtype', 'eq_rowadr', 'eq_rownum'):
        row(name, max(ne, 1), 'int32')
    row('row_velocity_scales', max(nr, 1))
    row('row_velocity_scale_low', max(nr, 1))
    row('geom_size', 3 * max(ng, 1))
    row('geom_size_source', 9 * ng if source_analytic else 3)
    row('pair_margin_source', 3 * max(npair, 1))
    row('geom_type', max(ng, 1), 'int32')
    row('geom_rbound', max(ng, 1))
    row('mesh_hull', geometry['hull'])
    row('mesh_hull_info', geometry['info'], 'int32')
    row('geom_bodyid', max(ng, 1), 'int32')
    for name in ('body_parentid', 'body_jntadr', 'body_jntnum'):
        row(name, nb, 'int32')
    row('jnt_type', max(nj, 1), 'int32')
    row('jnt_dofadr', max(nj, 1), 'int32')
    row('body_invweight0', 4 * nb)
    row('site_bodyid', max(ns, 1), 'int32')
    for name in ('body_rootid', 'body_weldid', 'body_dofadr', 'body_dofnum'):
        row(name, nb, 'int32')
    for name in ('dof_parentid', 'dof_bodyid', 'dof_jntid'):
        row(name, max(nv, 1), 'int32')
    row('pair_geoms', 2 * max(npair, 1), 'int32')
    row('pair_margin_gap', 2 * max(npair, 1))
    row('pair_solref', 2 * max(npair, 1))
    row('pair_solimp', 5 * max(npair, 1))
    # Explicit CWT builds reserve 32 writer-trace suffix words; default none.
    # (reconciled with the pair_const_lo creation and the shader
    # suffix base 46 * (npairs > 0 ? npairs : 1); see the
    # coupled_constraints.py CWT1 block). Numerical content unchanged.
    row('pair_const_lo', 46 * max(npair, 1) + cp4_writer_trace_suffix_words())
    row('pair_condim', max(npair, 1), 'int32')
    row('pair_friction', 5 * max(npair, 1))
    row('pair_solreffriction', 2 * max(npair, 1))
    row('contact_friction', 5 * (nc + nf) if nf else 5 * max(nc, 1))
    row('contact_solreffriction', 2 * max(nc, 1))
    row('contact_condim', 3 * (nc + nf) if nf else 3 * max(nc, 1), 'int32')
    for name, width, dtype in (('ten_limited', 1, 'int32'), ('ten_range', 2, 'float32'), ('ten_margin', 1, 'float32'), ('ten_length0', 1, 'float32'), ('ten_invweight0', 1, 'float32'), ('ten_solref_lim', 2, 'float32'), ('ten_solimp_lim', 5, 'float32'), ('ten_frictionloss', 1, 'float32'), ('ten_solref_fri', 2, 'float32'), ('ten_solimp_fri', 5, 'float32')):
        row(name, width * max(nt, 1), dtype)
    row('ten_length_map', max(nt, 1) * max(nq, 1))
    row('ten_moment_map', max(nt, 1) * max(nv, 1))
    return tuple(rows)

def _original_coupled_workspace_factory_rows(d, b, debug_stride, jacobian_layout, analytic_sdf, seed_tile, stage_state_words, record_words, scan_block_size, eq_count, eq_links, link_capacity):
    """Original cold workspace shape/factory source; no Tensor or physics values.

    Original source predicates/factory sizes are lexical translations. Shape
    metadata is checked against existing owner slots, never a new allocation.
    Alias publication and full error/queue/HOST peak remain separate proof.
    """
    import mujoco
    rows = []
    nv, nc, nr = (d.nv, d.ncontacts_max, d.nr)
    npair = d.npairs

    def row(field, shape, dtype, factory, value, operand):
        shape = tuple((_count('original workspace dimension', n) for n in shape))
        rows.append((field, shape, dtype, factory, value, operand))

    from mujoco_metal.final_refresh_trace_contract import (
        final_refresh_trace_requested as _frt_requested,
        final_refresh_trace_suffix_words as _frt_words)
    # NON-PRIMARY milestone-013 final-refresh diagnostic suffix: while armed
    # the SAME owner/birth row carries the disjoint appended tail (the real
    # backend-site reconciliation requires the compiled resident term to
    # match this declaration exactly). Default OFF keeps the original
    # (max(b*10,1)) declaration byte-identical.
    _frt_out_diagnostics_words = (_frt_words(b) if _frt_requested()
                                  else max(b * 10, 1))
    contact_force_size = b * nc * 11
    contact_force_storage = max(contact_force_size, 1)
    joint_force_size = b * max(d.nr_joint, 1)
    contact_jacobian_size = b * nc * 6 * nv if jacobian_layout.mode == 0 else 1
    row('_workspace.force_outputs', (max(contact_force_storage + joint_force_size, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.workspace_J', (b * jacobian_layout.stride_words,), 'float32', 'numpy_upload', 0, None)
    row('_workspace.position_cache_J', (b * jacobian_layout.stride_words,), 'float32', 'clone', 0, '_workspace.workspace_J')
    row('_workspace.contact_row_data', (max(b * nc * record_words, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.contact_velocity_words', (max(2 * b * nv, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.contact_frame', (max(b * nc * 12, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.contact_pair_count', (max(b * d.npairs, 1),), 'int32', 'zeros', 0, None)
    row('_workspace.contact_pair_records', (max(b * nc * 37, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.contact_pair_scratch', (max(max(b * d.npairs * 50 * 12, 1), 1),), 'float32', 'zeros', 0, None)
    row('_workspace.contact_sdf_seed_records', (max(max(b * (d.npairs if analytic_sdf else 0) * seed_tile * 37, 1), 1),), 'float32', 'zeros', 0, None)
    row('_workspace.contact_sdf_seed_valid', (max(b * (d.npairs if analytic_sdf else 0) * seed_tile, 1),), 'int32', 'zeros', 0, None)
    row('_workspace.contact_sdf_seed_state', (max(max(b * (d.npairs if analytic_sdf else 0) * seed_tile * stage_state_words, 1), 1),), 'float32', 'zeros', 0, None)
    row('_workspace.contact_sdf_seed_ctrl', (max(b * (d.npairs if analytic_sdf else 0) * seed_tile, 1),), 'int32', 'zeros', 0, None)
    row('_workspace.contact_jacobian', (max(contact_jacobian_size, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.pair_mask', (max(b * max(d.npairs, 1), 1),), 'float32', 'zeros', 0, None)
    row('_workspace.workspace_debug', (max(b * debug_stride, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_context_zero', (max(b * nr, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_context', (max(b * nr * 5, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_assembly_context', (max(b * nr * 5, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_surface_velocity', (max(b * nr, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_extra_aref', (max(b * nr, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_refresh_extra_aref', (max(b * nr, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_qvel', (max(b * nv, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_qvel', (max(b * nv, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_eq_active', (max(b * max(d.neq, 1), 1),), 'int32', 'zeros', 0, None)
    row('_workspace.position_cache_eq_active', (max(b * max(d.neq, 1), 1),), 'int32', 'zeros', 0, None)
    row('_workspace.position_cache_cvel', (max(b * d.nbody * 6, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_cdof', (max(b * nv * 6, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_cdof_dot', (max(b * nv * 6, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_cvel', (max(b * d.nbody * 6, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_cdof', (max(b * nv * 6, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_cdof_dot', (max(b * nv * 6, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_body_pos', (max(b * d.nbody * 3, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_body_quat', (max(b * d.nbody * 4, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_root_com', (max(b * d.nbody * 3, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_site_pos', (max(b * d.nsite * 3, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_site_quat', (max(b * d.nsite * 4, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.equality_pose_com', (max(2 * b * d.nbody * 3, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.equality_motion', (max(b * nv * 12, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_body_pos', (max(b * d.nbody * 3, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_body_quat', (max(b * d.nbody * 4, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_root_com', (max(b * d.nbody * 3, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_site_pos', (max(b * d.nsite * 3, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_site_quat', (max(b * d.nsite * 4, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_rows', (max(b * 7 * nr, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_current_aref_low', (max(b * nr, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_aref_low', (max(b * nr, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_contact_precision', (max(b * 6 * max(nr, 1), 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_qvel', (max(b * nv, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_refresh_old_extra_aref', (max(b * nr, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_impedance', (max(b * nr, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_contact_data', (max(b * nc * record_words, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_contact_frame', (max(b * nc * 12, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_contact_jacobian', (max(contact_jacobian_size, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.position_cache_slot_packed', (max(b * nc, 1),), 'int32', 'full', -1, None)
    row('_workspace.position_cache_slot_reverse', (max(b * nc, 1),), 'int32', 'full', -1, None)
    row('_workspace.position_cache_slot_count', (b,), 'int32', 'zeros', 0, None)
    row('_workspace.position_cache_slot_overflow', (b,), 'int32', 'zeros', 0, None)
    row('_workspace.position_cache_pair_packed', (max(b * d.npairs, 1),), 'int32', 'full', -1, None)
    row('_workspace.position_cache_pair_reverse', (max(b * d.npairs, 1),), 'int32', 'full', -1, None)
    row('_workspace.position_cache_pair_count', (b,), 'int32', 'zeros', 0, None)
    row('_workspace.position_cache_pair_overflow', (b,), 'int32', 'zeros', 0, None)
    if d.solver_type == int(mujoco.mjtSolver.mjSOL_PGS):
        row('_workspace.component_mass_rhs', (max(b * (nr + 1) * nv, 1),), 'float32', 'zeros', 0, None)
    if d.solver_type == int(mujoco.mjtSolver.mjSOL_PGS):
        row('_workspace.component_mass_rhs_low', (max(b * (nr + 1) * nv, 1),), 'float32', 'zeros', 0, None)
    if nv > 0:
        row('_workspace.component_smooth_acceleration_pair', (max(2 * b * nv, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.out_force', (max(b * nv, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.out_acc', (max(2 * b * nv, 1),), 'float32', 'zeros', 0, None)
    row('_workspace.out_status', (b,), 'int32', 'zeros', 0, None)
    row('_workspace.out_diagnostics', (_frt_out_diagnostics_words,), 'float32', 'zeros', 0, None)
    row('_empty_compaction_map', (1,), 'int32', 'full', -1, None)
    row('_empty_slot_map.packed_to_logical', (b, nc), 'int32', 'full', -1, None)
    row('_empty_slot_map.logical_to_packed', (b, nc), 'int32', 'full', -1, None)
    row('_empty_slot_map.active_count', (b,), 'int32', 'zeros', 0, None)
    row('_empty_slot_map.overflow', (b,), 'int32', 'zeros', 0, None)
    row('_empty_eq_active', (b, 0), 'int32', 'zeros', 0, None)
    row('_eq_active_default', (b, d.neq if d.neq else 1), 'int32', 'numpy_upload', 0, None)
    for prefix, logical in (('_pair_compaction.', npair), ('_slot_compaction.', nc)):
        if not logical:
            continue
        blocks = max((logical + scan_block_size - 1) // scan_block_size, 1)
        row(prefix + 'output.packed_to_logical', (b, logical), 'int32', 'full', -1, None)
        row(prefix + 'output.logical_to_packed', (b, logical), 'int32', 'full', -1, None)
        row(prefix + 'output.active_count', (b,), 'int32', 'zeros', 0, None)
        row(prefix + 'output.overflow', (b,), 'int32', 'zeros', 0, None)
        row(prefix + 'local_prefix', (b, max(logical, 1)), 'int32', 'zeros', 0, None)
        row(prefix + 'block_sum', (b, blocks), 'int32', 'zeros', 0, None)
        row(prefix + 'block_offset', (b, blocks), 'int32', 'zeros', 0, None)
        row(prefix + 'dims', (4 + b,), 'int32', 'typed_list', 0, None)
    row('_active_contact_link_workspace.pair_contact_offset', (npair + 1,), 'int32', 'numpy_upload', 0, None)
    row('_active_contact_link_workspace.pair_trees', (npair, 2), 'int32', 'numpy_upload', 0, None)
    row('_active_contact_link_workspace.equality_trees', (eq_links, 2), 'int32', 'numpy_upload', 0, None)
    row('_active_contact_link_workspace.equality_activity_ids', (eq_links,), 'int32', 'numpy_upload', 0, None)
    row('_active_contact_link_workspace.equality_active0', (eq_count,), 'int32', 'numpy_upload', 0, None)
    row('_active_contact_link_workspace.equality_active_default', (b, eq_count), 'int32', 'numpy_upload', 0, None)
    row('_active_contact_link_workspace.links', (b, link_capacity, 2), 'int32', 'full', -1, None)
    row('_active_contact_link_workspace.overflow', (b,), 'int32', 'zeros', 0, None)
    row('_active_contact_link_workspace.dims', (7 + b,), 'int32', 'typed_list', 0, None)
    row('_active_contact_link_workspace.contact_dims', (7 + b,), 'int32', 'typed_list', 0, None)
    row('_active_contact_link_workspace._world_mask', (b,), 'int32', 'ones', 1, None)
    return tuple(rows)

@dataclass(frozen=True)
class ConstructorCoupledTerms:
    profile: str
    device: str
    residents: tuple
    pending_temporaries: tuple
    views: tuple
    exact_aliases: tuple
    source_metadata: tuple
    unresolved: tuple
    host_payloads: tuple = ()
    diagnostic_contract: dict = ()

def _original_coupled_solver_header_predicates(model, d, jac, b, *, ncomponent, nnz, layout_words, mass_storage):
    """Original HOST header predicates only; header is discarded and never supplies native inputs."""
    import numpy as np
    import mujoco
    from mujoco_metal.capacity import primal_scratch_floats, solver_debug_layout
    from mujoco_metal.solver_islands import lower_solver_row_metadata, pack_solver_dimension_metadata
    ntree, nbody = (int(model.ntree), int(model.nbody))
    dof_tree = np.asarray(model.dof_treeid, dtype=np.int32)
    row_metadata = lower_solver_row_metadata(model, d)
    nv, nr, ntree = (d.nv, d.nr, ntree)
    debug_layout = solver_debug_layout(nv, nr, d.solver_type, ntree, nbody, nnz, layout_words, mass_storage)
    _source_base_debug_stride = debug_layout['base_stride']
    _source_qacc_warmstart_offset = debug_layout['qacc_warmstart_offset']
    _source_equality_jacobian_offset = debug_layout['equality_jacobian_offset']
    _source_block_workspace_offset = debug_layout['block_workspace_offset']
    _source_primal_workspace_offset = debug_layout['primal_workspace_offset']
    _source_z_workspace_offset = debug_layout['z_workspace_offset']
    _source_high_low_workspace_offset = debug_layout['high_low_workspace_offset']
    _source_high_low_workspace_length = debug_layout['high_low_workspace_length']
    _source_aref_low_debug_offset = nr * nr + 7 * nr + _source_high_low_workspace_offset + 8 * max(nv, 1) + 2 * max(nr, 1)
    _source_regularizer_low_debug_offset = _source_aref_low_debug_offset + max(nr, 1) + nv * nr
    core_scratch = primal_scratch_floats(nv, nr, d.solver_type, 0, 0, mass_storage) - 2 * max(nv, 1) - max(nr, 1) - 6 - 12 * max(nv, 1)
    _source_solver_island_core_scratch = core_scratch
    prefix = [d.nq, nv, d.njnt, d.neq, d.ncontacts_max, b, d.disableflags, 1 if d.refsafe else 0, d.iterations, nr, d.cone_type, d.nbody, d.njnt, d.nsite, d.n_eq_rows, d.ntendon, d.ten_base, d.ten_friction_rows + d.ten_limit_rows, d.noslip_iterations, d.solver_type, d.line_search_iterations, debug_layout['final_stride']]
    island_disable_bit = int(mujoco.mjtDisableBit.mjDSBL_ISLAND)
    packed = pack_solver_dimension_metadata(prefix, dof_tree, row_metadata, ntree, core_scratch, island_disable_bit, nbody=nbody)
    metadata_header = int(packed[24]) + nr * 10
    _source_solver_dimension_header = metadata_header
    _source_solver_island_awake_offset = int(packed[27])
    packed = np.concatenate((packed, np.asarray((ncomponent, nnz, debug_layout['component_armature_offset'], debug_layout['component_layout_offset'], debug_layout['base_stride'], debug_layout['qacc_warmstart_offset'], debug_layout['equality_jacobian_offset'], debug_layout['component_operator_offset'], debug_layout['block_workspace_offset'], debug_layout['primal_workspace_offset'], debug_layout['z_workspace_offset'], int(d.flex_contact_descriptor.slot_count) if d.flex_contact_descriptor is not None else 0, int(d.flex_contact_base - d.nr_joint), int(d.n_flex_contact_rows), int(d.line_search_iterations), debug_layout['high_low_workspace_offset'], debug_layout['high_low_workspace_length'], int(jac.stride_words), int(jac.mode), int(jac.nnz)), dtype=np.int32)))
    world_mask_offset = int(packed.size) + 2
    _source_world_mask_offset = world_mask_offset
    packed = np.concatenate((packed, np.asarray((world_mask_offset, debug_layout['mass_residual_offset']), dtype=np.int32)))
    packed = np.concatenate((packed, np.ones(b, dtype=np.int32)))
    packed[metadata_header + 20] = world_mask_offset
    return (int(packed.size), int(_source_solver_dimension_header), int(_source_world_mask_offset), int(_source_solver_island_awake_offset))

def _original_coupled_contact_header_predicates(d, b):
    """Bind original HOST header/address predicates; discard packed values.

    Native construction independently packs its own physical header. This
    summary is source metadata and never a numerical native input.
    """
    import numpy as np
    import mujoco
    from mujoco_metal.coupled_constraints import _pack_contact_dims_offsets
    c_dims_values = [d.nv, d.npairs, d.ncontacts_max, b, d.nbody, d.njnt, d.ngeom, d.cone_type, 1 if int(d.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD) else 0, 1 | (2 if str(getattr(d, 'jacobian_kind', 'dense')) == 'sparse' else 0)]
    packed = _pack_contact_dims_offsets(c_dims_values, d.pair_contact_offset, int(d.nr_joint) + np.asarray(d.contact_condim_packed, dtype=np.int32).reshape(-1, 3)[:, 1] if d.ncontacts_max else np.zeros(0, dtype=np.int32))
    return int(packed.size)

def compile_constructor_coupled_terms(model, descriptor, *, recipe, capacity_facts, mass_storage, component_operator=None, device='mps'):
    """Original coupled constructor backing/owner terms, metadata only.

    The caller supplies its actual original HOST descriptor/capacity facts,
    not a shape inferred from active rows. No lowerer/counter/constructor is
    rerun here. Existing constant charge rows are identity source facts and
    are reconciled, never added a second time to the original envelope.
    """
    import math
    import numpy as np
    import mujoco
    from mujoco_metal.coupled_constraints import CoupledConstraintDescriptor, _SDF_SEED_TILE, _SDF_STAGE_STATE_WORDS
    from mujoco_metal.contact_precision import RECORD_WORDS
    from mujoco_metal.capacity import solver_debug_layout
    from mujoco_metal.constraint_jacobian import PackedJacobianLayout, PACKED_J_CSR
    from mujoco_metal.common_ccd_bridge import uses_pinned_mjc_convex, production_upload_sizes
    from mujoco_metal.active_contact_links import equality_tree_links
    from mujoco_metal.row_compaction import _SCAN_BLOCK_SIZE
    if not isinstance(recipe, ConstructorProgramRecipe) or not isinstance(capacity_facts, ConstructorCapacityFacts) or (not isinstance(descriptor, CoupledConstraintDescriptor)) or (device not in ('mps', 'cpu')):
        raise TypeError('actual original recipe/descriptor/capacity facts required')
    if recipe.profile != capacity_facts.profile:
        raise SourcePlanIncomplete('coupled source profile mismatch')
    flags = dict(recipe.selection_metadata)
    b = _count('batch', flags['batch'], 1)
    d = descriptor
    if 'MetalCoupledConstraints' not in {cls for root, unit, cls in recipe.programs}:
        raise SourcePlanIncomplete('coupled source not selected')
    for name, count in capacity_facts.model_counts:
        if int(getattr(model, name)) != count:
            raise SourcePlanIncomplete('coupled model count mismatch')
    for name, count in capacity_facts.lowering_counts:
        if int(getattr(d, name)) != count:
            raise SourcePlanIncomplete('coupled lowered count mismatch')
    if flags['coupled_rows'] != int(d.nr):
        raise SourcePlanIncomplete('coupled row identity mismatch')
    if mass_storage not in ('dense', 'block_sparse'):
        raise ValueError('original mass storage required')
    if mass_storage == 'dense':
        if component_operator is not None:
            raise SourcePlanIncomplete('unexpected component layout')
        ncomponent = nnz = layout_words = 0
    else:
        if type(component_operator) is not tuple or len(component_operator) != 3:
            raise SourcePlanIncomplete('actual component count/nnz/packed layout words required')
        ncomponent, nnz, layout_words = (_count(n, v) for n, v in zip(('component_count', 'component_nnz', 'component_layout_words'), component_operator))
    root = next((root for root, unit, cls in recipe.programs if cls == 'MetalCoupledConstraints'))
    residents = []
    pending = []
    views = []
    aliases = []

    def add(path, shape, dtype='float32', temporary=False, label=None):
        shape = tuple((_count('backing dimension', v) for v in shape))
        elements = math.prod(shape)
        if elements > (1 << 31) - 1:
            raise SourcePlanIncomplete('coupled complete backing exceeds original int32 range')
        width = {'float32': 4, 'int32': 4, 'uint8': 1}[dtype]
        role = ('constructor.coupled.pending.' if temporary else 'constructor.coupled.') + (label or '.'.join(map(str, path)))
        term = ConstructorDirectTerm(role, () if temporary else tuple(path), shape, dtype, elements, width, width * elements)
        (pending if temporary else residents).append(term)
        return term

    def v(path, owner, shape, dtype, offset, backing):
        views.append(ConstructorBackingView(tuple(path), tuple(owner), tuple(shape), dtype, int(offset), int(backing)))
    constants = (root, '_constants')
    for field, dtype, count, size in capacity_facts.constant_allocations:
        term = add(constants + (field,), (count,), dtype)
        if term.payload_bytes != size:
            raise SourcePlanIncomplete('coupled constant source bytes mismatch')
    pairs = [(int(d.geom_type[int(a)]), int(d.geom_type[int(c)])) for a, c in zip(d.geom1, d.geom2)]
    analytic_sdf = any((8 in pair and min(pair) >= 2 and (7 not in pair) for pair in pairs))
    plane_convex = any((min(pair) == 0 and max(pair) in (4, 7, 8) for pair in pairs))
    hfield_mesh = any((1 in pair and (pair[1] if pair[0] == 1 else pair[0]) in (2, 3, 4, 5, 6, 7) for pair in pairs))
    common = hfield_mesh or plane_convex or any((uses_pinned_mjc_convex(*pair) for pair in pairs))
    geometry = production_upload_sizes(model, d.mesh_hull, d.mesh_hull_info, b, int(d.npairs)) if common else dict(hull=int(d.mesh_hull.size), info=int(d.mesh_hull_info.size))
    add(constants + ('mesh_hull',), (geometry['hull'],))
    add(constants + ('mesh_hull_info',), (geometry['info'],), 'int32')
    add(constants + ('sdf_resource_dims',), (2,), 'int32')
    source_analytic = any(({int(a), int(c)} in ({int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_BOX)}, {int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_BOX)}) for a, c in pairs))
    initial_numpy_uploads = _original_coupled_initial_numpy_layout(model, d, geometry, source_analytic)
    initial_by_field = {term.path[-1]: term for term in residents if term.path[:-1] == constants}
    for field, shape, dtype in initial_numpy_uploads:
        term = initial_by_field.get(field)
        width = {'float32': 4, 'int32': 4, 'uint8': 1}[dtype]
        if term is None or term.shape != shape or term.dtype != dtype or (term.elements != shape[0]) or (term.element_size != width) or (term.payload_bytes != width * shape[0]):
            raise SourcePlanIncomplete('original coupled initial operand/charge source mismatch: ' + field)
    for i, field in enumerate(('mesh_hull', 'mesh_hull_info', 'sdf_resource_dims')):
        aliases.append(((root, '_sdf_resource_owner', i), constants + (field,)))
    npair, nc, nr, nv, nb, ns, neq = (int(getattr(d, k)) for k in ('npairs', 'ncontacts_max', 'nr', 'nv', 'nbody', 'nsite', 'neq'))
    tile = _SDF_SEED_TILE if analytic_sdf else 0
    if b * npair * tile * _SDF_STAGE_STATE_WORDS > (1 << 31) - 1:
        raise SourcePlanIncomplete('original staged SDF int32 bound')
    add((root, '_sdf_stage_dims'), (5,), 'int32')
    packed_words = 10 + npair + 1 + nc + 1 + b
    contact_header_predicate_words = _original_coupled_contact_header_predicates(d, b)
    if contact_header_predicate_words != packed_words:
        raise SourcePlanIncomplete('original contact header predicates/source slot extent differ')
    packed = constants + ('pair_contact_offsets_dims',)
    v(constants + ('c_dims',), packed, (10,), 'int32', 0, 4 * packed_words)
    v(constants + ('pair_contact_offset',), packed, (npair + 1,), 'int32', 10, 4 * packed_words)
    v((root, '_pair_contact_world_mask'), packed, (b,), 'int32', packed_words - b, 4 * packed_words)
    add(constants + ('c_dims',), (10,), 'int32', True, label='initial_unpacked_c_dims')
    add(constants + ('pair_contact_offset',), (int(d.pair_contact_offset.size),), 'int32', True, label='initial_unpacked_pair_contact_offset')
    final_constants = {t.path[-1]: t for t in residents if t.path[:-1] == constants}
    if component_operator is not None:
        t = final_constants['solver_dims']
        add(constants + ('solver_dims',), t.shape, t.dtype, True, label='prepared_component_solver_dims')
    for field in ('pair_contact_offsets_dims', 'solver_dims', 'body_dims'):
        t = final_constants[field]
        add(constants + (field,), t.shape, t.dtype, True, label='initial_before_prepared_header.' + field)
    for field, size in (('_pair_contact_status_dims', 2 + b), ('_pair_contact_jclear_dims', 4 + b), ('_position_refresh_copy_dims', 6 + b)):
        add((root, field), (size,), 'int32')
        add((root, field), (size,), 'int32', True, label='initial_before_prepared_header.' + field)
    pattern = getattr(d, 'jacobian_pattern', None)
    kind = str(getattr(d, 'jacobian_kind', 'dense'))
    if kind == 'sparse' and pattern is None:
        raise SourcePlanIncomplete('actual sparse row pattern required')
    jac = PackedJacobianLayout.create(nr, nv, pattern=pattern, mode=PACKED_J_CSR if kind == 'sparse' else None, paired=True)
    debug = solver_debug_layout(nv, nr, int(d.solver_type), int(model.ntree), int(model.nbody), nnz, layout_words, mass_storage)
    solver_header_predicates = [('initial', _original_coupled_solver_header_predicates(model, d, jac, b, ncomponent=0, nnz=0, layout_words=0, mass_storage=mass_storage))]
    if component_operator is not None:
        solver_header_predicates.append(('component_final', _original_coupled_solver_header_predicates(model, d, jac, b, ncomponent=ncomponent, nnz=nnz, layout_words=layout_words, mass_storage='block_sparse')))
    if any((summary[0] != final_constants['solver_dims'].elements for _, summary in solver_header_predicates)):
        raise SourcePlanIncomplete('original solver header predicate/source slot extent differs')
    ws = (root, '_workspace')
    cj = b * nc * 6 * nv if jac.mode == 0 else 1
    scalar_sizes = {'contact_row_data': b * nc * RECORD_WORDS, 'contact_velocity_words': 2 * b * nv, 'contact_frame': 12 * b * nc, 'contact_pair_records': 37 * b * nc, 'contact_pair_scratch': b * npair * 50 * 12, 'contact_sdf_seed_records': 37 * b * npair * tile, 'contact_sdf_seed_state': b * npair * tile * _SDF_STAGE_STATE_WORDS, 'contact_jacobian': cj, 'pair_mask': b * max(npair, 1), 'workspace_J': b * jac.stride_words, 'workspace_debug': b * debug['final_stride'], 'position_context_zero': b * nr, 'position_context': 5 * b * nr, 'position_assembly_context': 5 * b * nr, 'position_surface_velocity': b * nr, 'position_extra_aref': b * nr, 'position_refresh_extra_aref': b * nr, 'position_qvel': b * nv, 'position_current_qvel': b * nv, 'equality_pose_com': 6 * b * nb, 'equality_motion': 12 * b * nv, 'position_cache_J': b * jac.stride_words, 'position_cache_rows': 7 * b * nr, 'position_current_aref_low': b * nr, 'position_cache_aref_low': b * nr, 'position_cache_contact_precision': 6 * b * max(nr, 1), 'position_cache_qvel': b * nv, 'position_refresh_old_extra_aref': b * nr, 'position_cache_impedance': b * nr, 'position_cache_contact_data': b * nc * RECORD_WORDS, 'position_cache_contact_frame': 12 * b * nc, 'position_cache_contact_jacobian': cj, 'out_force': b * nv, 'out_acc': 2 * b * nv, 'out_diagnostics': 10 * b}
    for prefix in ('position_cache_', 'position_current_'):
        for field, count in (('cvel', 6 * nb), ('cdof', 6 * nv), ('cdof_dot', 6 * nv), ('body_pos', 3 * nb), ('body_quat', 4 * nb), ('root_com', 3 * nb), ('site_pos', 3 * ns), ('site_quat', 4 * ns)):
            scalar_sizes[prefix + field] = b * count
    if int(d.solver_type) == int(mujoco.mjtSolver.mjSOL_PGS):
        scalar_sizes.update(component_mass_rhs=b * (nr + 1) * nv, component_mass_rhs_low=b * (nr + 1) * nv)
    if nv > 0:
        scalar_sizes['component_smooth_acceleration_pair'] = 2 * b * nv
    # NON-PRIMARY milestone-013 final-refresh diagnostic contract (armed
    # env only). Explicit layout/ownership/accounting for the changed
    # producer: the SAME existing out_diagnostics owner/birth row carries
    # the disjoint diagnostic suffix; base plane, every other field size
    # and the default-OFF layout stay untouched. The contract row is
    # carried on the terms, INDEPENDENTLY re-derived and cross-checked
    # against the compiled resident term inside
    # bind_constructor_coupled_creations, and mirrored by host arming
    # through the shared final_refresh_trace_contract module.
    from mujoco_metal.final_refresh_trace_contract import (
        final_refresh_trace_requested as _frt_requested,
        final_refresh_trace_plan_contract as _frt_plan_contract)
    diagnostic_contract = {}
    if _frt_requested():
        if b != 1:
            raise SourcePlanIncomplete('final-refresh diagnostic trace is source-admitted for batch 1 only; refusing instead of guessing a layout')
        diagnostic_contract = _frt_plan_contract(b, root)
        if diagnostic_contract['role'] != ('constructor.coupled.' + '.'.join(
                (root, '_workspace', 'out_diagnostics'))):
            raise SourcePlanIncomplete('final-refresh trace contract role is not the actual compiled out_diagnostics birth role')
        if diagnostic_contract['base_plane_words'] != 10 * b or not diagnostic_contract['disjoint'] or not diagnostic_contract['int32_safe']:
            raise SourcePlanIncomplete('final-refresh trace contract disagrees with the preserved base plane')
        scalar_sizes['out_diagnostics'] = diagnostic_contract['total_words']
    for field, size in scalar_sizes.items():
        add(ws + (field,), (size if field in ('workspace_J', 'position_cache_J') else max(size, 1),))
    int_sizes = {'contact_pair_count': max(b * npair, 1), 'contact_sdf_seed_valid': max(b * npair * tile, 1), 'contact_sdf_seed_ctrl': max(b * npair * tile, 1), 'position_current_eq_active': max(b * max(neq, 1), 1), 'position_cache_eq_active': max(b * max(neq, 1), 1), 'position_cache_slot_packed': max(b * nc, 1), 'position_cache_slot_reverse': max(b * nc, 1), 'position_cache_slot_count': b, 'position_cache_slot_overflow': b, 'position_cache_pair_packed': max(b * npair, 1), 'position_cache_pair_reverse': max(b * npair, 1), 'position_cache_pair_count': b, 'position_cache_pair_overflow': b, 'out_status': b}
    for field, size in int_sizes.items():
        add(ws + (field,), (size,), 'int32')
    contact_force = max(b * nc * 11, 1)
    joint_force = b * max(int(d.nr_joint), 1)
    force_bytes = 4 * (contact_force + joint_force)
    add(ws + ('force_outputs',), (contact_force + joint_force,))
    v(ws + ('out_contact_force',), ws + ('force_outputs',), (contact_force,), 'float32', 0, force_bytes)
    v(ws + ('out_joint_force',), ws + ('force_outputs',), (joint_force,), 'float32', contact_force, force_bytes)

    def compaction(field, logical):
        if not logical:
            return
        base = (root, field)
        blocks = max((logical + _SCAN_BLOCK_SIZE - 1) // _SCAN_BLOCK_SIZE, 1)
        for leaf, shape in (('packed_to_logical', (b, logical)), ('logical_to_packed', (b, logical)), ('active_count', (b,)), ('overflow', (b,))):
            add(base + ('output', leaf), shape, 'int32')
            aliases.append((ws + ('pair_maps' if field == '_pair_compaction' else 'slot_maps', leaf), base + ('output', leaf)))
        for leaf, shape in (('local_prefix', (b, max(logical, 1))), ('block_sum', (b, blocks)), ('block_offset', (b, blocks)), ('dims', (4 + b,))):
            add(base + (leaf,), shape, 'int32')
    compaction('_pair_compaction', npair)
    compaction('_slot_compaction', nc)
    add((root, '_empty_compaction_map'), (1,), 'int32')
    for leaf, shape in (('packed_to_logical', (b, nc)), ('logical_to_packed', (b, nc)), ('active_count', (b,)), ('overflow', (b,))):
        add((root, '_empty_slot_map', leaf), shape, 'int32')
    add((root, '_empty_eq_active'), (b, 0), 'int32')
    eqtrees, eqids = equality_tree_links(model)
    eq0 = np.asarray(d.eq_active0, dtype=np.int32)
    if eq0.size == 1 and eq0[0] == 0 and (eqtrees.shape[0] == 0):
        eq0 = eq0[:0]
    E = int(eq0.size)
    L = int(eqtrees.shape[0])
    flex = getattr(d, 'flex_contact_descriptor', None)
    F = int(flex.link_capacity) if flex is not None else 0
    C = max(npair + L + F, 1)
    link = (root, '_active_contact_link_workspace')
    for field, shape in (('pair_contact_offset', (npair + 1,)), ('pair_trees', (npair, 2)), ('equality_trees', (L, 2)), ('equality_activity_ids', (L,)), ('equality_active0', (E,)), ('equality_active_default', (b, E)), ('links', (b, C, 2)), ('overflow', (b,)), ('dims', (7 + b,)), ('contact_dims', (7 + b,)), ('_world_mask', (b,))):
        add(link + (field,), shape, 'int32')
    add((root, '_eq_active_default'), (b, neq if neq else 1), 'int32')
    if component_operator is not None:
        add((root, '_component_operator_layout_device'), (layout_words,), 'int32')
    workspace_factory_rows = _original_coupled_workspace_factory_rows(d, b, debug['final_stride'], jac, analytic_sdf, tile, _SDF_STAGE_STATE_WORDS, RECORD_WORDS, _SCAN_BLOCK_SIZE, E, L, C)
    source_owner_by_path = {term.path: term for term in residents}
    for field, shape, dtype, factory, value, operand in workspace_factory_rows:
        path = (root,) + tuple(field.split('.'))
        term = source_owner_by_path.get(path)
        if term is None or term.shape != shape or term.dtype != dtype or (term.element_size != 4) or (term.elements != math.prod(shape)) or (term.payload_bytes != 4 * math.prod(shape)):
            raise SourcePlanIncomplete('original coupled workspace factory/owner differs: ' + field)
    roles = [t.role for t in residents + pending]
    if len(roles) != len(set(roles)):
        raise SourcePlanIncomplete('duplicate coupled source creation')
    # Original coupled HOST payload/lifetime rows, lifted VERBATIM from
    # the single-expression return so default-OFF accounting is unchanged.
    coupled_host_payloads = (
        tuple((('coupled.initial.' + field + '.original_numpy_copy', {'float32': 4, 'int32': 4, 'uint8': 1}[dtype] * shape[0], 'HOST_numpy_source_copy_lifetime_OPEN') for field, shape, dtype in initial_numpy_uploads)) + (tuple((('coupled.header.' + epoch + '.solver.' + kind, final_constants['solver_dims'].payload_bytes, 'HOST_original_int32_header_' + kind + '_lifetime_OPEN') for epoch in (('initial', 'component_final') if component_operator is not None else ('initial',)) for kind in ('packed_result', 'copy'))) + tuple((('coupled.header.initial.pair.' + kind, 4 * packed_words, 'HOST_original_int32_header_' + kind + '_lifetime_OPEN') for kind in ('packed_result', 'copy'))) + (('coupled.header.solver_parameter_array', 4 * 7, 'HOST_original_float32_parameter_array_lifetime_OPEN'),) + ((('coupled.header.component_layout_copy', 4 * layout_words, 'HOST_original_int32_layout_copy_lifetime_OPEN'),) if component_operator is not None else ()))
    )
    return ConstructorCoupledTerms(recipe.profile, device, tuple(residents), tuple(pending), tuple(views), tuple(aliases), (('common_geometry', common), ('analytic_sdf', analytic_sdf), ('sdf_pipeline_source', (max(0, int(model.opt.sdf_initpoints)), int(_SDF_SEED_TILE), max((int(d.mesh_hull_info[9 * int(g) + 2]) for g in np.flatnonzero(np.asarray(model.geom_type) == int(mujoco.mjtGeom.mjGEOM_SDF))), default=0), tuple(((int(model.geom_type[int(a)]), int(model.geom_type[int(c)])) for a, c in zip(d.geom1, d.geom2))))), ('jacobian_stride', jac.stride_words), ('debug_stride', debug['final_stride']), ('initial_numpy_uploads', initial_numpy_uploads), ('constructor_batch', b), ('component_header_replacement', component_operator is not None), ('workspace_factory_rows', workspace_factory_rows), ('solver_header_predicates', tuple(solver_header_predicates)), ('contact_header_predicate_words', contact_header_predicate_words)), ('complete component-layout constructor/update ordering and old/fresh source overlap', 'coupled constant HOST packing/value/address/source graph scalar/encoded argument and constructor error-prefix custody', 'all original creation-site hooks/provider and ordered pending upload/header/queue completion ownership', 'other selected program/helper/energy, legacy/shared/operation/adoption factories and all native acceptance'), host_payloads=coupled_host_payloads,
                                       diagnostic_contract=diagnostic_contract)

def bind_constructor_coupled_creations(scope, sim, terms):
    """Select actual final coupled backing/view identities without values."""
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorCoupledTerms)):
        raise SourcePlanIncomplete('coupled mapping has no exact constructor owner')

    def resolve(path):
        value = sim
        for key in path:
            value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
        return value
    bindings = []
    for t in terms.residents:
        value = resolve(t.path)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != t.shape or str(value.dtype) != 'torch.' + t.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != t.payload_bytes):
            raise SourcePlanIncomplete('coupled backing mismatch: ' + t.role)
        bindings.append((t.role, value))
    for x in terms.views:
        value, owner = (resolve(x.path), resolve(x.owner_path))
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != x.shape or str(value.dtype) != 'torch.' + x.dtype or (value.device.type != terms.device) or (value.storage_offset() != x.storage_offset) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != x.backing_bytes) or (value.untyped_storage()._cdata != owner.untyped_storage()._cdata):
            raise SourcePlanIncomplete('coupled view mismatch')
    for path, owner in terms.exact_aliases:
        if resolve(path) is not resolve(owner):
            raise SourcePlanIncomplete('coupled source alias mismatch')
    if terms.diagnostic_contract:
        # NON-PRIMARY milestone-013 diagnostic layout/ownership contract,
        # INDEPENDENTLY re-derived from the same out_diagnostics birth row's
        # now-extended resident term. It refuses (a) a compiled out_diagnostics
        # payload that disagrees with the contract's re-derived total, (b) a
        # wrong-size actual backing (the resident loop above already failed),
        # and (c) a wrong-owner suffix, since the suffix has NO separate
        # owner: the out_joint_force view and every other owner must still
        # resolve against the untouched original storages (checked above).
        from mujoco_metal.final_refresh_trace_contract import (
            final_refresh_trace_contract_issues as _frt_issues)
        _od = next((t for t in terms.residents if t.path[-2:] == ('_workspace', 'out_diagnostics')), None)
        if _od is None or _od.role != terms.diagnostic_contract.get('role'):
            raise SourcePlanIncomplete('final-refresh trace contract owner role not compiled as a resident')
        _od_value = resolve(_od.path)
        _frt_problems = _frt_issues(terms.diagnostic_contract, _od.payload_bytes)
        if _frt_problems:
            raise SourcePlanIncomplete('final-refresh trace layout/ownership contract refused: ' + '; '.join(_frt_problems))
        if not isinstance(_od_value, torch.Tensor) or _od_value.numel() != _od.payload_bytes // 4:
            raise SourcePlanIncomplete('final-refresh trace out_diagnostics actual backing differs from contract')
    for role, tensor in bindings:
        scope.verify_created(role, tensor)

def _original013_only_contact_overrides(model):
    """The original HOST-lowered contact override adds no runtime helpers.

    Other enable bits retain their own source obligations. Original option
    signatures, model/profile fingerprints and lowered counts still bind
    the actual coefficients and reject unsanctioned live option mutation.
    """
    import mujoco
    return not (int(model.opt.enableflags) & ~int(mujoco.mjtEnableBit.mjENBL_OVERRIDE))


def _original013_only_collision_disableflags(model):
    """Compose pinned CCD selection and sensor disable for empty sensor schemas."""
    import mujoco
    allowed = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    if int(model.nsensor) == 0 and int(model.nsensordata) == 0:
        allowed |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    return not (int(model.opt.disableflags) & ~allowed)

def _original013_preserved_lambda_epoch(current_generation, prepared_generation, publication_generation, has_current_system):
    """Original HOST source epochs, never Tensor contents/layout observations."""
    if type(current_generation) is not int or current_generation < 0 or type(has_current_system) is not bool:
        raise SourcePlanIncomplete('original returned-view source generation/type differs')
    if not has_current_system or publication_generation is None:
        return False
    if type(publication_generation) is not int or not 0 < publication_generation <= current_generation:
        raise SourcePlanIncomplete('original returned-view step publication epoch differs')
    if type(prepared_generation) is not int or not 0 <= prepared_generation <= current_generation:
        raise SourcePlanIncomplete('original returned-view prepared source epoch differs')
    return publication_generation == current_generation and prepared_generation == current_generation - 1

def _original013_plane_common_layout_schema(layout):
    """Original common bridge metadata dictionary, never native physics data."""
    keys = ('alignment_padding_words', 'alignment_padding_words_upper_bound', 'arena_words_per_query', 'base_info_words', 'bytes_static_model_excluded', 'bytes_total', 'bytes_total_is_upper_bound', 'bytes_total_unaligned', 'diagnostic_base', 'diagnostic_epa_counts_offset', 'diagnostic_epa_face_offset', 'diagnostic_epa_init_face_words', 'diagnostic_epa_iteration_capacity', 'diagnostic_epa_iteration_offset', 'diagnostic_epa_iteration_words', 'diagnostic_epa_support_capacity', 'diagnostic_epa_support_offset', 'diagnostic_gjk_support_offset', 'diagnostic_gjk_support_words', 'diagnostic_production_context_offset', 'diagnostic_production_context_words', 'diagnostic_support_capacity', 'diagnostic_words', 'dynamic_vertex_base', 'epa_iterations', 'face_capacity', 'geom_base', 'graph_base', 'header_base', 'horizon_capacity', 'iterations', 'output_alignment_words', 'output_base', 'output_words_per_query', 'prism_vertex_words_per_query', 'queries', 'rbound_base', 'scratch_base', 'size_base', 'source_vertex_base', 'source_vertex_count', 'stack_capacity', 'tolerance_base', 'total_words', 'vertex_capacity', 'vertex_id_base', 'vertex_id_bytes', 'vertex_id_padding_words', 'vertex_id_words', 'words_per_query')
    words = ('contact_records_and_header', 'face_map', 'faces', 'horizon', 'horizon_alignment', 'horizon_stack', 'vertices')
    if type(layout) is not dict or set(layout) != set(keys):
        raise SourcePlanIncomplete('PlaneSDF original common layout source keys differ')
    if type(layout['words_per_query']) is not dict or set(layout['words_per_query']) != set(words):
        raise SourcePlanIncomplete('PlaneSDF original common word layout source keys differ')
    for key, value in layout.items():
        if key == 'words_per_query':
            if any(type(value[name]) is not int for name in words):
                raise SourcePlanIncomplete('PlaneSDF original word layout source types differ')
        elif key in ('bytes_total_is_upper_bound', 'bytes_static_model_excluded'):
            if type(value) is not bool:
                raise SourcePlanIncomplete('PlaneSDF original common layout boolean source differs')
        elif type(value) is not int:
            raise SourcePlanIncomplete('PlaneSDF original common layout integer source differs')
    if layout['bytes_total_is_upper_bound'] is not False or layout['bytes_static_model_excluded'] is not True:
        raise SourcePlanIncomplete('PlaneSDF original final common layout source flags differ')
    return keys, words

def _original013_stateless_sdf_plugin_source(model, bundled):
    """Declare original model-time builtin SDF metadata, without callbacks.

    Table layouts come from the compiled model counts and the original
    BundledPluginModel schema. Values are immutable HOST asset metadata.
    Their digest detects a changed producer input; it never supplies native
    physics or sizes a device allocation. Stateful/body/sensor/actuator and
    arbitrary plugins retain their separate source obligations.
    """
    import hashlib
    import numpy as np
    from types import MappingProxyType
    from .bundled_plugins import (BundledPluginModel, BundledPluginInstance,
                                  _SUPPORTED_DEFAULTS, _SDF_KIND,
                                  _plugin_attr_bytes, _sdf_attribute_pair,
                                  _sdf_aabb)
    count = _count('static SDF plugin count', int(model.nplugin))
    if not count:
        if bundled is not None:
            raise SourcePlanIncomplete('empty original plugin model has nonempty metadata')
        return ()
    if (type(bundled) is not BundledPluginModel or int(model.npluginstate) != 0 or
            type(bundled.instances) is not tuple or len(bundled.instances) != count):
        raise SourcePlanIncomplete('original plugin state/descriptor source is not stateless SDF')
    for name in ('body_plugin', 'sensor_plugin', 'actuator_plugin'):
        if np.any(np.asarray(getattr(model, name)) != -1):
            raise SourcePlanIncomplete('nongeometry original plugin attachment requires composition')
    if set(vars(bundled)) != {'plugin_attributes_tail', 'plugin_attributes', 'sensor_plugin', 'geom_plugin_instance', 'sdf_geom_instance', 'sdf_geom_aabb', 'geom_sdf_aabb', 'instance_kind', 'sdf_geom_id', 'sdf_geom_attributes_low', 'instances', 'geom_plugin', 'actuator_plugin', 'sdf_geom_attributes', 'sdf_geom_attributes_tail', 'body_plugin', 'plugin_attributes_low'}:
        raise SourcePlanIncomplete('original builtin SDF model field schema differs')
    instances = []
    for index, item in enumerate(bundled.instances):
        if set(vars(item)) != {'slot', 'name', 'attribute_names', 'instance_id', 'raw_attributes', 'config'}:
            raise SourcePlanIncomplete('original builtin SDF instance field schema differs')
        if (type(item) is not BundledPluginInstance or type(item.instance_id) is not int or
                item.instance_id != index or type(item.slot) is not int or
                item.slot != int(model.plugin[index]) or type(item.name) is not str or
                item.name not in _SDF_KIND or
                type(item.attribute_names) is not tuple or
                item.attribute_names != tuple(_SUPPORTED_DEFAULTS[item.name]) or
                type(item.raw_attributes) is not tuple or
                len(item.raw_attributes) != len(item.attribute_names) or
                any(type(v) is not str for v in item.raw_attributes) or
                type(item.config) is not MappingProxyType):
            raise SourcePlanIncomplete('original builtin SDF class/attribute source differs')
        raw = b''.join(v.encode('utf-8') + b'\0' for v in item.raw_attributes)
        if raw != _plugin_attr_bytes(model, index, count):
            raise SourcePlanIncomplete('original compiled SDF attribute words changed')
        config = tuple((key, text if text else _SUPPORTED_DEFAULTS[item.name][key])
                       for key, text in zip(item.attribute_names, item.raw_attributes))
        if tuple(item.config.items()) != config:
            raise SourcePlanIncomplete('original SDF default/custom parameter source differs')
        instances.append((index, item.slot, item.name, item.attribute_names,
                          item.raw_attributes, config))
    ids = tuple(int(i) for i in np.flatnonzero(np.asarray(model.geom_plugin) >= 0))
    s = len(ids)
    schemas = (
        ('body_plugin', (int(model.nbody),), 'int32'),
        ('geom_plugin', (int(model.ngeom),), 'int32'),
        ('sensor_plugin', (int(model.nsensor),), 'int32'),
        ('actuator_plugin', (int(model.nu),), 'int32'),
        ('instance_kind', (count,), 'int32'),
        ('plugin_attributes', (count, 5), 'float32'),
        ('plugin_attributes_low', (count, 5), 'float32'),
        ('plugin_attributes_tail', (count, 5), 'float32'),
        ('geom_plugin_instance', (int(model.ngeom),), 'int32'),
        ('geom_sdf_aabb', (int(model.ngeom), 6), 'float32'),
        ('sdf_geom_id', (s,), 'int32'),
        ('sdf_geom_instance', (s,), 'int32'),
        ('sdf_geom_attributes', (s, 5), 'float32'),
        ('sdf_geom_attributes_low', (s, 5), 'float32'),
        ('sdf_geom_attributes_tail', (s, 5), 'float32'),
        ('sdf_geom_aabb', (s, 6), 'float32'))
    tables = []
    for field, shape, dtype in schemas:
        array = getattr(bundled, field)
        elements = 1
        for size in shape:
            elements *= _count('static SDF HOST table dimension', size)
        if (elements > (1 << 31) - 1 or type(array) is not np.ndarray or
                array.shape != shape or array.dtype != np.dtype(dtype) or
                not array.flags.c_contiguous or array.flags.writeable or
                array.dtype.kind == 'f' and not np.all(np.isfinite(array))):
            raise SourcePlanIncomplete('original immutable SDF HOST table differs: ' + field)
        # Four bytes per independently declared element. Digest is identity
        # metadata, not an observed-size allocation estimate.
        root = array
        while type(root.base) is np.ndarray:
            root = root.base
        if type(root.base) is not bytes or len(root.base) != 4 * elements:
            raise SourcePlanIncomplete('SDF HOST table has no original immutable byte owner: ' + field)
        tables.append((field, shape, dtype, 4 * elements,
                       hashlib.sha256(array).hexdigest()))
    if (tuple(int(v) for v in bundled.sdf_geom_id) != ids or
            any(not np.array_equal(getattr(bundled, name), getattr(model, name))
                for name in ('body_plugin', 'geom_plugin', 'sensor_plugin', 'actuator_plugin')) or
            not np.array_equal(bundled.geom_plugin_instance, model.geom_plugin) or
            tuple(int(v) for v in bundled.sdf_geom_instance) !=
            tuple(int(model.geom_plugin[i]) for i in ids) or
            any(int(model.geom_type[i]) != 8 for i in ids) or
            tuple(int(v) for v in bundled.instance_kind) !=
            tuple(_SDF_KIND[item.name] for item in bundled.instances)):
        raise SourcePlanIncomplete('original stateless SDF attachment/kind source differs')
    for index, item in enumerate(bundled.instances):
        words = _sdf_attribute_pair(item.name, item.config)
        for field, expected in zip(('plugin_attributes', 'plugin_attributes_low',
                                    'plugin_attributes_tail'), words):
            if not np.array_equal(getattr(bundled, field)[index], expected):
                raise SourcePlanIncomplete('compiled SDF attribute words differ from original HOST lowering')
    for ordinal, geom in enumerate(ids):
        index = int(model.geom_plugin[geom])
        for dst, src in (('sdf_geom_attributes', 'plugin_attributes'),
                         ('sdf_geom_attributes_low', 'plugin_attributes_low'),
                         ('sdf_geom_attributes_tail', 'plugin_attributes_tail')):
            if not np.array_equal(getattr(bundled, dst)[ordinal], getattr(bundled, src)[index]):
                raise SourcePlanIncomplete('original attached SDF parameter words differ')
        box = _sdf_aabb(bundled.instances[index].name, bundled.plugin_attributes[index])
        if (not np.array_equal(bundled.sdf_geom_aabb[ordinal], box) or
                not np.array_equal(bundled.geom_sdf_aabb[geom], box)):
            raise SourcePlanIncomplete('original SDF HOST AABB lowering differs')
    for geom in range(int(model.ngeom)):
        if int(model.geom_plugin[geom]) < 0 and np.any(bundled.geom_sdf_aabb[geom] != 0):
            raise SourcePlanIncomplete('non-SDF geometry has undeclared plugin AABB metadata')
    return (('instances', tuple(instances)), ('HOST_tables', tuple(tables)),
            ('native_runtime_plugin_state_bytes', 0),
            ('native_runtime_plugin_callbacks', 0))


def _original013_cold_constructor_extra(model, profile, recipe, pieces, backends, *, descriptor, mass_storage, velocity_derivative_layout, bundled_plugin_model):
    """Source-payload join for the existing cold dense MeshSDF Euler branch.

    This is a constructor reservation calculation, not native eligibility.
    Future operations and other source branches retain their own obligations.
    The output payloads are real existing term objects, never replacements.
    """
    import mujoco
    _original013_stateless_sdf_plugin_source(model, bundled_plugin_model)
    if recipe.profile != 'integrated_euler_v1' or profile.name != recipe.profile or mass_storage != 'dense' or (velocity_derivative_layout is not None) or bool(profile.implicit_euler_damping):
        raise SourcePlanIncomplete('cold constructor source join does not cover this original profile/layout')
    if int(model.nq) == 0 and int(model.nv) == 0 and int(model.nsensor) > 0:
        return _original013_static_geometry_sensor_constructor_extra(
            model, profile, recipe, pieces, backends, mass_storage=mass_storage,
            velocity_derivative_layout=velocity_derivative_layout,
            bundled_plugin_model=bundled_plugin_model)
    for count in ('nu', 'na', 'neq', 'nmocap', 'ntendon', 'nflex', 'nsensor', 'nhistory', 'nuserdata', 'npluginstate'):
        if int(getattr(model, count)) != 0:
            raise SourcePlanIncomplete('cold constructor source join does not cover optional original count: ' + count)
    if int(model.nq) <= 0 or int(model.nv) <= 0 or int(model.opt.solver) == int(mujoco.mjtSolver.mjSOL_PGS):
        raise SourcePlanIncomplete('cold constructor source join does not cover original empty/PGS branch')
    flags = dict(recipe.selection_metadata)
    for name in ('actuation', 'fixed_tendons', 'fluid_forces', 'sensor_query', 'euler_damping', 'component_mass', 'sparse_implicit', 'general_actuation', 'transmissions', 'spatial_tendons', 'flex', 'diag_exact', 'energy_sensors', 'cable', 'touch_grid', 'raw_sensor_replacement', 'sleep'):
        if flags.get(name) is not False:
            raise SourcePlanIncomplete('cold constructor source join does not cover original selection: ' + name)
    if flags.get('passive_forces') is not True or flags.get('coupled_constraints') is not True or recipe.native_registrations:
        raise SourcePlanIncomplete('cold constructor requires original passive/coupled and empty plugin selections')
    expected_programs = {('_state', 'device_state.py', 'DeviceState'), ('_forward_stages', 'forward_stages.py', 'ForwardStageCoordinator'), ('_smooth', 'smooth_metal.py', 'MetalSmoothDynamics'), ('_integrator', 'integration.py', 'MetalEulerIntegration'), ('_history_program', 'history.py', 'DeviceHistory'), ('_islands', 'islands.py', 'IslandManager'), ('_passive', 'passive.py', 'MetalPassiveForces'), ('_coupled_constraints', 'coupled_constraints.py', 'MetalCoupledConstraints'), ('_solver', 'smooth_solve.py', 'MetalDenseSolve')}
    if len(recipe.programs) != len(expected_programs) or set(recipe.programs) != expected_programs:
        raise SourcePlanIncomplete('cold constructor original reachable program selection differs')
    terms = dict(pieces)
    if len(terms) != len(pieces) or set(terms) != {'state', 'direct', 'core', 'nested', 'energy', 'component', 'implicit', 'secondary', 'sensors', 'flex', 'coupled'}:
        raise SourcePlanIncomplete('cold constructor original source components differ')
    for name in ('energy', 'component', 'implicit', 'secondary', 'sensors', 'flex'):
        part = terms[name]
        if part.residents or getattr(part, 'pending_temporaries', ()):
            raise SourcePlanIncomplete('cold constructor optional original payload selected: ' + name)
    coupled = terms['coupled']
    selected = dict(coupled.source_metadata)
    pair_types = tuple((int(model.geom_type[int(a)]), int(model.geom_type[int(b)])) for a,b in zip(descriptor.geom1,descriptor.geom2))
    original_analytic = any(8 in pair and min(pair)>=2 and 7 not in pair for pair in pair_types)
    original_plane_sdf = any(set(pair) == {0, 8} for pair in pair_types)
    if selected.get('common_geometry') is not original_plane_sdf or selected.get('analytic_sdf') is not original_analytic or selected.get('component_header_replacement') is not False:
        raise SourcePlanIncomplete('cold constructor coupled original source branch differs')
    if any(not ((8 in pair and min(pair)>=2 and all(kind in (2,3,4,5,6,7,8) for kind in pair)) or set(pair)=={0,2} or set(pair)=={0,8} or set(pair)=={1,8}) for pair in pair_types):
        raise SourcePlanIncomplete('cold constructor source join does not cover another original pair branch')
    # The pinned rigid HFieldSDF callback is an unsupported zero-contact stub.
    # Join only its existing zero-slot terms; never declare contact storage.
    if any(set(pair)=={1,8} and int(descriptor.pair_max_contacts[index])!=0
           for index,pair in enumerate(pair_types)):
        raise SourcePlanIncomplete('unsupported HFieldSDF constructor boundary has physical contact slots')
    if int(descriptor.cone_type) not in (int(mujoco.mjtCone.mjCONE_PYRAMIDAL),int(mujoco.mjtCone.mjCONE_ELLIPTIC)):
        raise SourcePlanIncomplete('cold constructor original cone source differs')
    if not isinstance(backends, tuple) or len(backends) != 2:
        raise SourcePlanIncomplete('cold constructor exact backend groups required')
    roles = []
    extra = 0
    sites = []
    for name, part in pieces:
        if part.device != 'mps':
            raise SourcePlanIncomplete('cold constructor source domain differs')
        pending = part.pending_uploads if name == 'state' else getattr(part, 'pending_temporaries', ())
        roles.extend((t.role for t in part.residents + pending))
    if len(roles) != len(set(roles)):
        raise SourcePlanIncomplete('cold constructor source birth roles collide')
    for backend in backends:
        if not isinstance(backend, StateBackendTerms) or backend.torch_source_commit != '5811a8d7da873dd699ff6687092c225caffcf1bb':
            raise SourcePlanIncomplete('cold constructor pinned backend source differs')
        for site in backend.sites:
            if not isinstance(site, StateBackendSite):
                raise SourcePlanIncomplete('cold constructor backend source row differs')
            sites.append(site.site)
            for field in ('extra_mps_tensor_bytes', 'graph_scalar_bytes', 'metal_set_bytes_payload'):
                extra += _count(site.site + '.' + field, getattr(site, field))
    if len(sites) != len(set(sites)):
        raise SourcePlanIncomplete('cold constructor backend site identities collide')
    if any((not any((site.startswith(role + '.') or site == role for site in sites)) for role in roles)):
        raise SourcePlanIncomplete('cold constructor source birth has no bound backend route')
    return extra

def freeze_original013_restore_checked_staging(staging):
    """Canonical immutable metadata for an already source-reserved handoff."""

    def freeze(value):
        if type(value) is dict:
            if any((type(key) is not str for key in value)):
                raise SourcePlanIncomplete('restore checked metadata keys must be source strings')
            return ('dict', tuple(((key, freeze(value[key])) for key in sorted(value))))
        if type(value) is tuple:
            return ('tuple', tuple((freeze(item) for item in value)))
        if type(value) in (str, int, bool, type(None)):
            return value
        raise SourcePlanIncomplete('restore checked handoff is not original primitive metadata')
    if type(staging) is not dict:
        raise SourcePlanIncomplete('restore checked metadata must be original source mapping')
    return ('original013-restore-checked-staging-v1', freeze(staging))
_ORIGINAL013_NATIVE_SNAPSHOT_SOURCE_GRAMMAR = (('snapshot_keys', ('batch_size', 'delay', 'device', 'energy', 'energy_computed', 'energy_manual', 'flex', 'held', 'islands', 'model_fingerprint', 'native_state', 'nbody', 'nr', 'nsensordata', 'nu', 'nv', 'plugins', 'profile_fingerprint', 'raw_sensordata', 'raw_sensordata_low', 'schema_version', 'sensor_diagnostics_version', 'sensor_plugin_status', 'sensordata', 'sensordata_low', 'sleep_schedule', 'warmstart')), ('state_record_fields', ('model_fingerprint', 'profile_fingerprint', 'timestep', 'nq', 'nv', 'batch_size', 'qpos', 'qvel', 'qacc', 'time', 'status', 'schema_version', 'neq', 'eq_active', 'nmocap', 'mpos', 'mquat', 'nact', 'act', 'warmstart_multiplier', 'warning_number', 'warning_lastinfo', 'row_reset_epoch', 'precision_words')), ('native_fields', (('history', '_history'), ('qacc_warmstart', '_qacc_warmstart'), ('userdata', '_userdata'), ('plugin_state', '_plugin_state'))), ('held_fields', (('control', '_control'), ('wrench', '_body_wrench'), ('force', '_applied_force'))), ('island_keys', ('tree_asleep', '_stationary_steps')), ('diagnostic_keys', ('sensor_diagnostics_version', 'raw_sensordata', 'sensor_plugin_status')))

class Original013ConstructorSource:
    """Actual existing provider interface; incomplete and never bootstrapped.

    This composes source compilers and actual creation-identity publication.
    It cannot return an OperationPlan while any required source term remains
    unresolved. A capacity envelope is never used as the operation peak and
    unsupported routes never fall back to zero or another geometry/profile.
    """

    def __init__(self, sim, metadata, state, staging, source_seal):
        import weakref
        if type(source_seal) is not str or len(source_seal) != 64 or any((c not in '0123456789abcdef' for c in source_seal)):
            raise SourcePlanIncomplete('actual reviewed producing-source seal required')
        self.source_seal = source_seal
        self.owner_ref = weakref.ref(sim)
        self._state_ref = weakref.ref(state)
        self._metadata = metadata
        self._staging = staging
        self._pieces = None
        self._constructor_consumed = False
        self._constructor_empty_fill_mode = None
        self._constructor_source_context = None
        self._original013_binding_witness_state = ('empty', None)
        self._original013_constructor_birth_catalog_state = ('empty', None)
        self._original013_restore_publication = None
        self._original013_step_exchange = None
        self._original013_preserved_passive_cache = None
        self._original013_finalizer_input_fault_source = None
        self._original013_forward_publication = None
        self._original013_distance_query_publication = None

    def __call__(self, operation, inputs, checked):
        sim, state = (self.owner_ref(), self._state_ref())
        if sim is None or state is None:
            raise SourcePlanIncomplete('original constructor owner expired')
        if operation != 'construct':
            return self._nonconstructor_source_plan(operation, inputs, checked, sim, state)
        if self._constructor_consumed or checked.get('phase') != 'construct_before_first_device' or checked.get('metadata') is not self._metadata or (checked.get('staging') is not self._staging) or inputs:
            raise SourcePlanIncomplete('exact original constructor phase/owner required; other operation factories remain OPEN')
        import torch
        import torch.utils.deterministic
        empty_fill_mode = (bool(torch.are_deterministic_algorithms_enabled()), bool(torch.utils.deterministic.fill_uninitialized_memory))
        meta = self._metadata
        model, profile, batch = (meta['model'], meta['profile'], meta['batch_size'])
        descriptor = state._model
        d = meta['coupled_descriptor']
        if d is None:
            raise SourcePlanIncomplete('legacy/shared original source factory remains OPEN')
        if state.batch_size != batch or state.profile is not profile:
            raise SourcePlanIncomplete('original checked state/profile owner mismatch')
        facts = compile_constructor_capacity_facts(model, profile_name=profile.name, batch_size=batch, mass_storage=meta['mass_storage'], limits=meta['limits'], plugin_registrations=meta['plugin_registrations'], bundled_plugin_model=meta['bundled_plugin_model'], velocity_derivative_layout=meta['velocity_derivative_layout'], effective_gmres_dimension=meta['effective_gmres_dimension'], effective_gmres_iterations=meta['effective_gmres_iterations'], lowered_descriptor=d)
        recipe = compile_constructor_program_recipe(model, profile, batch_size=batch, coupled_row_count=int(d.nr), plugin_registrations=meta['plugin_registrations'], bundled_plugin_model=meta['bundled_plugin_model'], device=state._device.type)
        state_terms = compile_constructor_state_terms(model, batch, device=state._device.type, checked_staging=self._staging)
        state_backend = compile_constructor_state_backend_terms(state_terms, descriptor=descriptor)
        direct = compile_constructor_direct_terms(model, descriptor, recipe=recipe, implicit_euler_damping=bool(profile.implicit_euler_damping), passive_damping_enabled=bool(profile.passive_damping_enabled), coupled_counts=facts.lowering_counts, device=state._device.type)
        core = compile_constructor_core_program_terms(model, descriptor, recipe=recipe, timestep=profile.timestep, device=state._device.type)
        nested = compile_constructor_smooth_passive_terms(model, descriptor, recipe=recipe, mass_storage=meta['mass_storage'], velocity_derivative_layout=meta['velocity_derivative_layout'], device=state._device.type)
        component = compile_constructor_component_terms(model, descriptor, recipe=recipe, device=state._device.type)
        coupled = compile_constructor_coupled_terms(model, d, recipe=recipe, capacity_facts=facts, mass_storage=meta['mass_storage'], device=state._device.type, component_operator=component.coupled_operator) if dict(recipe.selection_metadata)['coupled_constraints'] else None
        energy = compile_constructor_energy_terms(model, recipe=recipe, device=state._device.type)
        implicit = compile_constructor_implicit_terms(model, descriptor, recipe=recipe, capacity_facts=facts, velocity_derivative_layout=meta['velocity_derivative_layout'], device=state._device.type)
        secondary = compile_constructor_secondary_terms(model, recipe=recipe, velocity_derivative_layout=meta['velocity_derivative_layout'], device=state._device.type, coupled_descriptor=d, bundled_plugin_model=meta['bundled_plugin_model'], plugin_registrations=meta['plugin_registrations'])
        sensors = compile_constructor_sensor_terms(model, recipe=recipe, limits=meta['limits'], device=state._device.type)
        flex = compile_constructor_flex_terms(model, recipe=recipe, device=state._device.type)
        pieces = (('state', state_terms), ('direct', direct), ('core', core), ('nested', nested), ('energy', energy), ('component', component), ('implicit', implicit), ('secondary', secondary), ('sensors', sensors), ('flex', flex))
        if coupled is not None:
            pieces += (('coupled', coupled),)
        slots = []
        for name, terms in pieces:
            slots.extend(((t.role, t.payload_bytes) for t in terms.residents))
            pending = terms.pending_uploads if name == 'state' else getattr(terms, 'pending_temporaries', ())
            slots.extend(((t.role, t.payload_bytes) for t in pending))
        if len({r for r, n in slots}) != len(slots):
            raise SourcePlanIncomplete('constructor source role ownership collides')
        self._pieces = pieces
        supported = {'DeviceState', 'ForwardStageCoordinator', 'MetalSmoothDynamics', 'MetalEulerIntegration', 'DeviceHistory', 'IslandManager', 'MetalPassiveForces', 'MetalDenseSolve', 'MetalSymmetricLDLSolve', 'MetalFactorizedSolve', 'MetalCoupledConstraints', 'MetalComponentMassSolver', 'MetalEffectiveImplicitSolve', 'MetalVelocityDerivativeValues', 'MetalTransmissions', 'MetalFixedTendonDynamics', 'MetalInertiaBoxFluid', 'SensorSleepPolicy', 'FreeBodyMidpointProgram', 'MetalBundledCable', 'MetalBundledTouchGrid', 'MetalConstraintImpedance', 'SparseFlexImplicitCorrection', 'DeviceSleepScheduler', 'MetalActuators', 'MetalSpatialTendonDynamics', 'SensorProgram'}
        fill_backend = compile_constructor_fixed_fill_backend_terms(pieces, recipe, descriptor=descriptor, passive_damping_enabled=bool(profile.passive_damping_enabled))
        if fill_backend.deterministic_empty_fill_selected != state_backend.deterministic_empty_fill_selected or bool(state_backend.deterministic_empty_fill_selected) != all(empty_fill_mode) or empty_fill_mode != (bool(torch.are_deterministic_algorithms_enabled()), bool(torch.utils.deterministic.fill_uninitialized_memory)):
            raise SourcePlanIncomplete('constructor deterministic source selection changed during metadata composition')
        host_logical_payloads = []
        host_source_unresolved = []
        host_not_selected = []
        for name, terms in pieces:
            if name == 'state':
                for site, size in terms.checked_host_staging_bytes:
                    host_logical_payloads.append((name, site, _count(site, size), 'HOST_checked_staging_logical'))
            elif name in ('direct', 'core', 'nested', 'component', 'implicit', 'coupled'):
                for row in terms.host_payloads:
                    if type(row) is not tuple or len(row) != 3:
                        raise SourcePlanIncomplete('invalid original HOST source payload row: ' + name)
                    site, size, classification = row
                    if type(site) is not str or not site or type(classification) is not str or (not classification):
                        raise SourcePlanIncomplete('invalid original HOST source payload identity: ' + name)
                    host_logical_payloads.append((name, site, _count(site, size), classification))
            elif name == 'energy':
                source = dict(terms.source_metadata)
                if source.get('enabled') is False:
                    host_not_selected.append((name, 'original energy helper not selected'))
                elif source.get('enabled') is True:
                    for field, classification in (('host_numpy_payloads', 'HOST_numpy_logical_alias_unresolved'), ('host_list_tensor_payloads', 'HOST_list_tensor_logical')):
                        if field not in source or type(source[field]) is not tuple:
                            raise SourcePlanIncomplete('selected energy HOST source payloads missing: ' + field)
                        for site, size in source[field]:
                            if type(site) is not str or not site:
                                raise SourcePlanIncomplete('invalid energy HOST source payload identity')
                            host_logical_payloads.append((name, site, _count(site, size), classification))
                else:
                    raise SourcePlanIncomplete('original energy HOST selection missing')
            else:
                host_source_unresolved.append(name + ': original selected HOST payload/alias/header/helper-internal composition remains unimplemented')
            host_source_unresolved.extend((name + ': ' + gap for gap in terms.unresolved))
        for name, backend in (('state_backend', state_backend), ('fixed_fill_backend', fill_backend)):
            if not isinstance(backend, StateBackendTerms):
                raise SourcePlanIncomplete('original HOST backend source terms missing: ' + name)
            for site in backend.sites:
                if not isinstance(site, StateBackendSite):
                    raise SourcePlanIncomplete('original HOST backend source site missing')
                for field in ('host_cast_tensor_bytes', 'host_list_tensor_bytes'):
                    size = _count(site.site + '.' + field, getattr(site, field))
                    if size:
                        host_logical_payloads.append((name, site.site + '.' + field, size, 'HOST_backend_tensor_logical'))
            host_source_unresolved.extend((name + ': ' + gap for gap in backend.unresolved))
        host_source_unresolved.append('compiler/provider HOST Python metadata containers, source object/header and lifetime composition remain OPEN')
        source_context = (('source_seal', self.source_seal), ('profile', recipe.profile), ('device', state._device.type), ('state_model_fingerprint', state._model_fingerprint), ('state_profile_fingerprint', state._profile_fingerprint), ('descriptor_fingerprint', profile.descriptor_fingerprint), ('model_counts', facts.model_counts), ('lowering_counts', facts.lowering_counts), ('selected_work', facts.selected_work), ('programs', recipe.programs), ('aliases', recipe.aliases), ('helpers', recipe.helpers), ('native_registrations', recipe.native_registrations), ('stateless_sdf_plugin_source', _original013_stateless_sdf_plugin_source(model, meta['bundled_plugin_model'])), ('selection_metadata', recipe.selection_metadata), ('host_logical_payloads', tuple(host_logical_payloads)), ('host_not_selected', tuple(host_not_selected)), ('host_source_unresolved', tuple(host_source_unresolved)))
        pending_context = [source_context]
        while pending_context:
            value = pending_context.pop()
            if type(value) is tuple:
                pending_context.extend(value)
            elif type(value) not in (str, int, bool, type(None)):
                raise SourcePlanIncomplete('constructor source context is not immutable primitive metadata')
        unresolved = [f'original selected program source incomplete: {root}/{unit}/{kind}' for root, unit, kind in recipe.programs if kind not in supported]
        unresolved.extend(('capacity_facts: ' + g for g in facts.unresolved))
        unresolved.extend(('program_recipe: ' + g for g in recipe.unresolved))
        for name, terms in pieces:
            unresolved.extend((name + ': ' + g for g in terms.unresolved))
        unresolved.extend(('state_backend: ' + g for g in state_backend.unresolved))
        unresolved.extend(('fixed_fill_backend: ' + g for g in fill_backend.unresolved))
        unresolved.extend(('host_source: ' + gap for gap in host_source_unresolved))
        unresolved.extend(('complete constructor helper/native-plugin/energy HOST/backend/scalar/encoded-argument/address composition', 'actual source-ordered pending/header/upload/error completion custody and full global-mode revalidation before/through original factories', 'original operation/shared caller/adoption source factories'))
        extra_mps_source_payload = _original013_cold_constructor_extra(model, profile, recipe, pieces, (state_backend, fill_backend), descriptor=d, mass_storage=meta['mass_storage'], velocity_derivative_layout=meta['velocity_derivative_layout'], bundled_plugin_model=meta['bundled_plugin_model'])
        from mujoco_metal.operation_ownership import OperationPlan, TorchBackingAdapter
        creation_layouts = []
        for name, terms in pieces:
            pending = terms.pending_uploads if name == 'state' else getattr(terms, 'pending_temporaries', ())
            for term in terms.residents + pending:
                creation_layouts.append((term.shape, term.dtype, TorchBackingAdapter.canonical_device(terms.device)))
        if empty_fill_mode != (bool(torch.are_deterministic_algorithms_enabled()), bool(torch.utils.deterministic.fill_uninitialized_memory)):
            raise SourcePlanIncomplete('constructor source mode changed before plan publication')
        self._constructor_source_context = source_context
        self._constructor_empty_fill_mode = empty_fill_mode
        return OperationPlan(source_seal=self.source_seal, operation='construct', creations=tuple(slots), creation_layouts=tuple(creation_layouts), additional_bytes=sum((size for (_, size), (_, _, device) in zip(slots, creation_layouts) if device == TorchBackingAdapter.canonical_device(state._device))) + extra_mps_source_payload, reservation_device=TorchBackingAdapter.canonical_device(state._device), children=(), completion='deferred', transfers=(('constructor_resident', 'resident'),))

    def assert_operation_entry_ready(self, scope, sim):
        from mujoco_metal.operation_ownership import Operation
        current = self._original013_constructor_birth_catalog_state
        if type(scope) is not Operation or scope.parent is not None or scope._ledger._plan_source is not self or (scope._ledger._sim() is not sim) or (self.owner_ref() is not sim) or (self._state_ref() is not getattr(sim, '_state', None)) or (type(current) is not tuple) or (len(current) != 2) or (current[0] != 'published_ready') or (type(current[1]) is not Original013ConstructorBirthCatalog) or (current[1].provider_ref() is not self) or (current[1].simulation_ref() is not sim) or (current[1].state_ref() is not sim._state):
            raise SourcePlanIncomplete('operation entry has no final constructor readiness receipt')
        scope._assert_current_authority()

    def finalize_constructor_publication(self, scope, sim, *, exit_result):
        self._constructor_catalog_scope(scope, sim, exited=True)
        scope._assert_current_authority()
        current = self._original013_constructor_birth_catalog_state
        if exit_result is not False or not scope._exited_successfully or scope._unknown_prefix or scope._child_incomplete or (scope._children != scope._finished_children) or (type(current) is not tuple) or (len(current) != 2) or (current[0] != 'metadata_committed') or (type(current[1]) is not Original013ConstructorBirthCatalog) or (current[1].operation_ref() is not scope) or (current[1].operation_serial != scope._serial):
            raise SourcePlanIncomplete('constructor did not return the exact final source exit receipt')
        self._original013_constructor_birth_catalog_state = ('published_ready', current[1])

    def _nonconstructor_source_plan(self, operation, inputs, checked, sim, state):
        if self.owner_ref() is not sim or self._state_ref() is not state or getattr(sim, '_state', None) is not state or (not self._constructor_consumed) or (self._metadata is not None) or (self._staging is not None) or (self._constructor_source_context is None) or (self._original013_constructor_birth_catalog_state[0] != 'published_ready'):
            raise SourcePlanIncomplete('operation source has no fully published original constructor owner')
        context = dict(self._constructor_source_context)
        if context.get('source_seal') != self.source_seal or context.get('state_model_fingerprint') != state._model_fingerprint or context.get('state_profile_fingerprint') != state._profile_fingerprint or (context.get('descriptor_fingerprint') != state.profile.descriptor_fingerprint) or (context.get('profile') != state.profile.name) or (context.get('device') != state._device.type):
            raise SourcePlanIncomplete('operation original source identity labels changed')
        if context.get('stateless_sdf_plugin_source') != _original013_stateless_sdf_plugin_source(sim._mjmodel, sim._bundled_plugin_model):
            raise SourcePlanIncomplete('original stateless SDF plugin producer inputs changed')
        phase = checked.get('phase')
        if (not _original013_constructor_coupled_selected(context) and
                operation in ('host_checkpoint', 'reset', 'restore')):
            from .static_sensor_lifecycle_paths import checkpoint_plan, reset_plan, restore_plan
            compiler = {'host_checkpoint': checkpoint_plan, 'reset': reset_plan,
                        'restore': restore_plan}[operation]
            try:
                return compiler(self, inputs, checked, sim, state, context)
            except ValueError as error:
                if str(error) == 'snapshot model, profile, or batch size do not match':
                    raise
                raise SourcePlanIncomplete('static sensor lifecycle source: ' + str(error)) from error
        if operation in ('forward_position', 'forward_velocity', 'forward_actuation', 'forward_acceleration', 'forward_constraint'):
            return self._forward_source_plan(operation, inputs, checked, sim, state, context)
        if operation == 'step':
            return self._step_source_plan(inputs, checked, sim, state, context)
        if operation == 'borrowed_assembly':
            return self._borrowed_assembly_source_plan(inputs, checked, sim, state, context)
        if operation == 'geometry_distance_query':
            from .query_cache_sources import geometry_distance_query_plan
            return geometry_distance_query_plan(self, inputs, checked, sim, state, context)
        if operation == 'owned_query':
            return self._owned_query_source_plan(inputs, checked, sim, state, context)
        if operation == 'host_checkpoint':
            return self._host_checkpoint_source_plan(inputs, checked, sim, state, context)
        if operation == 'restore' and phase == 'restore_entry':
            return self._full_restore_storage_plan(inputs, checked, sim, state, context)
        if operation == 'reset' and phase == 'reset':
            return self._full_reset_storage_plan(inputs, checked, sim, state, context)
        if operation == 'accepted_export':
            return self._accepted_export_source_plan(inputs, checked, sim, state, context)
        if operation == 'replace_model' and phase == 'replace_model':
            return self._replacement_source_plan(inputs, checked, sim, state, context)
        if context.get('host_source_unresolved') != ():
            raise SourcePlanIncomplete('operation source HOST composition remains incomplete')
        if operation in ('reset', 'restore'):
            if phase != operation:
                raise SourcePlanIncomplete('exact original lifecycle source phase required')
            if operation == 'reset' and (set(checked) != {'phase'} or set(inputs) != {'env_ids', 'prepared'}):
                raise SourcePlanIncomplete('exact original prepared reset source metadata required')
            if operation == 'restore' and (set(checked) != {'phase', 'checked_staging'} or set(inputs) != {'snapshot', 'env_ids'}):
                raise SourcePlanIncomplete('exact original checked restore source metadata required')
            candidate = self._lifecycle_source_terms(operation, checked, sim, state, inputs=inputs)
            raise SourcePlanIncomplete('lifecycle candidate composed but original typed source binding, staged/body operations, mixed-device charging, backend/address/HOST/error/queue and shared caller composition remain OPEN')
        raise SourcePlanIncomplete('original complete operation source semantics remain OPEN: ' + str(operation) + '/' + str(phase))

    def _replacement_source_plan(self, inputs, checked, sim, state, context):
        """Reserve old+FULL_NEW at the actual first-device constructor edge.

        The fresh Plan comes from the actual original HOST preparation and
        existing source compiler. Neither a dry-run constructor nor a reduced
        Limits/work selection is used. This draft still requires grouped
        source/error/ownership review before any native eligibility.
        """
        import sys
        from .operation_ownership import OperationPlan, Operation, _Construction
        from .simulation import MetalSimulation
        from .device_state import DeviceState
        if (set(inputs) != {'new_model'} or set(checked) != {'phase', 'construction'} or
                checked['phase'] != 'replace_model' or type(sim) is not MetalSimulation or
                type(state) is not DeviceState):
            raise SourcePlanIncomplete('replacement exact original source metadata differs')
        construction = checked['construction']
        if type(construction) is not _Construction:
            raise SourcePlanIncomplete('replacement has no actual fresh constructor source')
        parent = construction.replacement_parent
        fresh, source, scope = construction.sim, construction.provider, construction.scope
        caller = sys._getframe(1)
        # Called only through the ordinary provider dispatch while the fresh
        # constructor is still the RHS of its first DeviceState assignment.
        if (type(parent) is not Operation or parent.name != 'replace_model' or
                parent.inputs is not inputs or parent._ledger._sim() is not sim or
                parent._ledger._plan_source is not self or not parent._active or
                parent._plan is not None or parent._phases != {'replace_model_host_preparation'} or
                type(fresh) is not MetalSimulation or fresh is sim or '_state' in vars(fresh) or
                type(source) is not type(self) or source.source_seal != self.source_seal or
                source.owner_ref() is not fresh or source._constructor_consumed or
                source._metadata is not construction.metadata or source._staging is None or
                type(scope) is not Operation or not scope._active or scope.name != 'construct' or
                scope._ledger._sim() is not fresh or scope._ledger._plan_source is not source or
                scope._root is not scope or scope._phases != {'construct_before_first_device'} or
                scope._used or scope._created_slots or scope._unknown_prefix or
                caller.f_code is not type(self)._nonconstructor_source_plan.__code__):
            raise SourcePlanIncomplete('replacement fresh Plan is not the untouched original first-device boundary')
        parent._assert_current_authority()
        fresh_state = source._state_ref()
        if (type(fresh_state) is not DeviceState or fresh_state is state or
                construction.metadata['limits'] is not sim.limits or fresh.limits is not sim.limits or
                construction.metadata['batch_size'] != sim.batch_size or
                construction.metadata['profile'].name != sim.profile.name):
            raise SourcePlanIncomplete('replacement original model/profile/batch/Limits inputs changed')
        if (getattr(sim, '_energy', None) is not None or
                getattr(sim, '_sleep_schedule', None) is not None):
            raise SourcePlanIncomplete('replacement selected manual energy/scheduler source requires composition')
        self._check_original013_constructor_birth_catalog(sim)
        self._check_original013_binding_witnesses(sim)
        fresh_context = dict(source._constructor_source_context)
        old_blueprint = self._constructor_publication_catalog_source_terms(context)
        blueprint = source._constructor_publication_catalog_source_terms(fresh_context)
        if (fresh_context['profile'] != context['profile'] or fresh_context['device'] != context['device'] or
                dict(fresh_context['selection_metadata'])['batch'] != sim.batch_size):
            raise SourcePlanIncomplete('replacement original source context differs')
        old_rows = {row[1]: (index, row) for index, row in enumerate(old_blueprint['planned_callback_birth_rows'])}
        fresh_rows = {row[1]: (index, row) for index, row in enumerate(blueprint['planned_callback_birth_rows'])}
        for row in blueprint['published_resident_rows']:
            if row[1][0] in _ORIGINAL013_BINDING_ADOPTION_KEEP_ROOTS:
                if old_rows.get(row[2]) != fresh_rows[row[2]]:
                    raise SourcePlanIncomplete('replacement preserved backing source declaration changed')
        for row in blueprint['published_view_rows'] + blueprint['published_exact_alias_rows']:
            keep = _ORIGINAL013_BINDING_ADOPTION_KEEP_ROOTS
            if (row[1][0] in keep) != (row[2][0] in keep):
                raise SourcePlanIncomplete('replacement cross-origin source alias remains uncomposed')
        fresh_plan = scope._plan
        if (type(fresh_plan) is not OperationPlan or fresh_plan.operation != 'construct' or
                fresh_plan.source_seal != self.source_seal or fresh_plan.reservation_device != 'mps:0' or
                fresh_plan.creations != tuple((r[1], r[5]) for r in blueprint['planned_callback_birth_rows']) or
                fresh_plan.creation_layouts != tuple((r[2], r[3], r[4]) for r in blueprint['planned_callback_birth_rows'])):
            raise SourcePlanIncomplete('replacement full new source Plan differs from its actual constructor')
        rows, layouts = [], []
        for group, terms in source._pieces:
            for term in terms.residents:
                rows.append(('replacement_fresh_resident.' + term.role, term.payload_bytes))
                layouts.append((term.shape, term.dtype, 'mps:0'))
        state_terms = dict(source._pieces)['state']
        backend = compile_constructor_state_backend_terms(state_terms, descriptor=fresh_state._model)
        extras = 0
        for term in state_terms.residents:
            if len(term.path) != 2 or term.path[0] != '_reset_defaults' or not term.elements:
                continue
            sites = [site for site in backend.sites if site.site == term.role]
            if len(sites) != 1 or sites[0].route != 'contiguous_HOST_to_MPS_blit':
                raise SourcePlanIncomplete('replacement original defaults upload backend source differs')
            rows.append(('replacement.default_upload.' + term.path[1], term.payload_bytes))
            layouts.append((term.shape, term.dtype, 'mps:0'))
            extras += term.payload_bytes + sum(getattr(sites[0], field) for field in (
                'extra_mps_tensor_bytes', 'graph_scalar_bytes', 'metal_set_bytes_payload'))
        return OperationPlan(source_seal=self.source_seal, operation='replace_model',
                             creations=tuple(rows), creation_layouts=tuple(layouts),
                             additional_bytes=fresh_plan.additional_bytes + extras,
                             reservation_device='mps:0', completion='deferred')

    def _accepted_export_source_plan(self, inputs, checked, sim, state, context):
        """Source declarations for the original two accepted-output phases.

        Extents come from the published model/lowering declarations, never
        from receiver nbytes or an observed export. History's original
        clone/where builders produce compact owned fields; the live objects
        validate those declarations and their existing custody. Each source
        occurrence is exported separately, including shared field objects.

        Visibility has exactly the original bool reduction output. Its
        original item() completes the visibility-only false-return path.
        Output reserves its complete clone data before the first clone;
        original generation item() reads precede tail clones, so output
        completion remains deferred. No synchronization or numerical work is
        added. Pinned Scalar.mm/Copy.mm and ReduceOps.mm source attribution,
        the other original record forms and whole-API review remain required
        before this draft is eligible for native execution.
        """
        import math
        import torch
        from .operation_ownership import OperationPlan, TorchBackingAdapter
        record = value = token = backing = validate = None
        try:
            phase = checked.get('phase')
            if inputs or phase not in ('accepted_visibility', 'accepted_output'):
                raise SourcePlanIncomplete('accepted export exact original phase/inputs differ')
            expected_checked = {'phase', 'record_mask_present'} if phase == 'accepted_visibility' else {'phase'}
            if set(checked) != expected_checked:
                raise SourcePlanIncomplete('accepted export source metadata fields differ')
            record = sim._accepted_step
            keys = ('system', 'generation', 'input_generation', 'input_time', 'status', 'acceleration', 'accepted_mask')
            if type(record) is not dict or tuple(record) != keys:
                raise SourcePlanIncomplete('accepted export has no canonical original history record')
            counts, lowering = dict(context['model_counts']), dict(context['lowering_counts'])
            b = _count('accepted export declared batch', dict(context['selection_metadata'])['batch'], 1)
            if state.batch_size != b or sim.batch_size != b:
                raise SourcePlanIncomplete('accepted export published batch source differs')
            nv, nr, nc = counts['nv'], lowering['nr'], lowering['ncontacts_max']
            if context['device'] != 'mps' or context['source_seal'] != self.source_seal:
                raise SourcePlanIncomplete('accepted export original device/source differs')
            ledger = sim._original013_ownership
            if ledger._sim() is not sim or ledger._plan_source is not self:
                raise SourcePlanIncomplete('accepted export source ledger/receiver differs')
            widths = {'float32': 4, 'int32': 4, 'int64': 8, 'bool': 1}

            def validate(value, shape, dtype, label):
                if (type(value) is not torch.Tensor or tuple(value.shape) != shape or
                        str(value.dtype) != 'torch.' + dtype or
                        TorchBackingAdapter.canonical_device(value.device) != 'mps:0' or
                        value.is_conj() or value.is_neg() or not value.is_contiguous()):
                    raise SourcePlanIncomplete('accepted history source field/layout differs: ' + label)
                size = math.prod(shape) * widths[dtype]
                if math.prod(shape) > TorchBackingAdapter.I32:
                    raise SourcePlanIncomplete('accepted export individual original int32 domain exceeded')
                token, full_bytes, domain = TorchBackingAdapter.observe(value, placeholder=True)
                row = ledger._backings.get(token)
                if (full_bytes != size or row is None or row['bytes'] != full_bytes or
                        row['device'] != domain or not (row['resident'] or row['created'] or
                                                       row['export'] or row['pending'] or row['borrows'])):
                    raise SourcePlanIncomplete('accepted history source has no exact compact backing custody: ' + label)
                return size

            mask = record['accepted_mask']
            if mask is not None:
                validate(mask, (b,), 'bool', 'accepted_mask')
            if phase == 'accepted_visibility':
                if type(checked['record_mask_present']) is not bool or checked['record_mask_present'] != (mask is not None):
                    raise SourcePlanIncomplete('accepted visibility presence differs from original source')
                rows = (('accepted_export_tail_tensor_result', 1),) if mask is not None else ()
                layouts = (((), 'bool', 'mps:0'),) if mask is not None else ()
                return OperationPlan(source_seal=self.source_seal, operation='accepted_export',
                                     creations=rows, creation_layouts=layouts,
                                     additional_bytes=1 if mask is not None else 0,
                                     reservation_device='mps:0', children=(), transfers=(),
                                     completion='query_final_sync' if mask is not None else 'deferred')

            for field in ('generation', 'input_generation'):
                if type(record[field]) is torch.Tensor:
                    validate(record[field], (), 'int64', field)
                elif type(record[field]) is not int:
                    raise SourcePlanIncomplete('accepted generation has no original scalar source')
            schemas = _original013_query_field_schema(b, nv, nr, nc, counts['nbody'],
                                                      int(sim._mjmodel.ntree), lowering['nr_joint'],
                                                      cone_type=int(sim._coupled_constraints.descriptor.cone_type))
            system = record['system']
            rows, layouts = [], []
            if system is not None:
                if type(system) is not dict or tuple(system) != tuple(r[0] for r in schemas):
                    raise SourcePlanIncomplete('accepted system source field set/order requires composition')
                for name, shape, dtype, world_role, gather in schemas:
                    size = validate(system[name], shape, dtype, 'system.' + name)
                    rows.append(('owned_export_tensor_result', size))
                    layouts.append((shape, dtype, 'mps:0'))
            for name, shape, dtype in (('input_time', (b,), 'float32'), ('status', (b,), 'int32'),
                                       ('acceleration', (b, nv), 'float32')):
                size = validate(record[name], shape, dtype, name)
                rows.append(('accepted_export_tail_tensor_result', size))
                layouts.append((shape, dtype, 'mps:0'))
            if mask is not None:
                rows.append(('accepted_export_tail_tensor_result', b))
                layouts.append(((b,), 'bool', 'mps:0'))
            return OperationPlan(source_seal=self.source_seal, operation='accepted_export',
                                 creations=tuple(rows), creation_layouts=tuple(layouts),
                                 additional_bytes=sum(size for role, size in rows),
                                 reservation_device='mps:0', children=(), completion='deferred', transfers=())
        finally:
            record = value = token = backing = validate = None

    @staticmethod
    def _preserved_passive_cache_declaration(b, nv):
        return (('role', 'model_adoption.preserved_unused_passive_derivative'),
                ('path', ('_damping_tangent',)), ('shape', (b, nv)),
                ('dtype', 'float32'), ('full_backing_bytes', 4*b*nv))

    def _check_original013_preserved_passive_cache(self, sim, b, nv):
        import weakref, torch
        from .operation_ownership import Operation, TorchBackingAdapter
        record=self._original013_preserved_passive_cache
        context=dict(self._constructor_source_context)
        if (type(record) is not tuple or len(record)!=3 or
                type(record[0]) is not Original013SourceBindingWitness or
                record[1:]!=(context['state_model_fingerprint'],context['state_profile_fingerprint'])):
            raise SourcePlanIncomplete('original cached passive derivative has no exact preserved adoption receipt')
        witness=record[0];value=sim._damping_tangent
        if (witness.source_seal!=self.source_seal or
                witness.declaration!=self._preserved_passive_cache_declaration(b,nv) or
                any(type(reference)is not weakref.ReferenceType for reference in
                    (witness.published_owner_ref,witness.producing_operation_ref,witness.origin_provider_ref,witness.origin_simulation_ref)) or
                type(witness.producing_serial)is not int or witness.producing_serial<=0 or
                type(witness.origin_model_fingerprint)is not str or not witness.origin_model_fingerprint or
                type(witness.origin_profile_fingerprint)is not str or not witness.origin_profile_fingerprint or
                witness.published_owner_ref() is not value or witness.published_view_ref is not None or
                type(value)is not torch.Tensor or tuple(value.shape)!=(b,nv) or value.dtype is not torch.float32 or
                tuple(value.stride())!=(nv,1) or value.storage_offset()!=0 or not value.is_contiguous() or value.is_conj() or value.is_neg()):
            raise SourcePlanIncomplete('preserved passive cache original object/source/layout differs')
        identity=TorchBackingAdapter.observe(value,placeholder=True)
        if identity!=(witness.backing_token,4*b*nv,'mps:0') or (witness.full_backing_bytes,witness.device)!=(4*b*nv,'mps:0'):
            raise SourcePlanIncomplete('preserved passive cache full backing/domain differs')
        ledger=sim._original013_ownership;row=ledger._backings.get(identity[0])
        if ledger._sim()is not sim or ledger._plan_source is not self or row is None or row['bytes']!=4*b*nv or row['device']!='mps:0' or not (row['resident'] or row['created'] or row['export'] or row['pending'] or row['borrows']):
            raise SourcePlanIncomplete('preserved passive cache left actual full owned backing union')
        producing=witness.producing_operation_ref()
        if producing is not None and (type(producing)is not Operation or producing.name!='replace_model' or producing._serial!=witness.producing_serial or producing._ledger is not ledger):
            raise SourcePlanIncomplete('preserved passive cache producing adoption identity differs')
        return witness

    def _prepare_original013_preserved_passive_cache(self, scope, sim, provider):
        import weakref
        from .operation_ownership import Operation, TorchBackingAdapter
        if (type(scope)is not Operation or scope.name!='replace_model' or not scope._active or
                scope._ledger._plan_source is not self or scope._ledger._sim()is not sim or
                provider is self or type(provider)is not type(self) or provider.owner_ref()is not sim):
            raise SourcePlanIncomplete('preserved cache has no exact original adoption source')
        scope._assert_current_authority()
        context=dict(self._constructor_source_context);new=dict(provider._constructor_source_context)
        b=dict(context['selection_metadata'])['batch'];nv=dict(context['model_counts'])['nv']
        if (b,nv)!=(dict(new['selection_metadata'])['batch'],dict(new['model_counts'])['nv']) or '_damping_tangent' not in _ORIGINAL013_BINDING_ADOPTION_KEEP_ROOTS:
            raise SourcePlanIncomplete('preserved cache source dimensions/keep boundary changed')
        value=sim._damping_tangent
        provider._original013_preserved_passive_cache=None
        if value is None:return
        self._passive_lazy_source_cold(sim,b,nv)
        if value is not sim._passive._damping_derivative:
            witness=self._check_original013_preserved_passive_cache(sim,b,nv)
        else:
            identity=TorchBackingAdapter.observe(value,placeholder=True);row=scope._ledger._backings.get(identity[0])
            if row is None or row['bytes']!=4*b*nv or row['device']!='mps:0' or not (row['resident'] or row['created'] or row['export'] or row['pending'] or row['borrows']):
                raise SourcePlanIncomplete('original warm passive output has no source-owned full backing')
            witness=Original013SourceBindingWitness(source_seal=self.source_seal,
                producing_operation_ref=weakref.ref(scope),producing_serial=scope._serial,
                origin_provider_ref=weakref.ref(self),origin_simulation_ref=weakref.ref(sim),
                origin_model_fingerprint=context['state_model_fingerprint'],origin_profile_fingerprint=context['state_profile_fingerprint'],
                declaration=self._preserved_passive_cache_declaration(b,nv),published_owner_ref=weakref.ref(value),
                published_view_ref=None,backing_token=identity[0],full_backing_bytes=identity[1],device=identity[2])
        provider._original013_preserved_passive_cache=(witness,new['state_model_fingerprint'],new['state_profile_fingerprint'])

    def _passive_lazy_source_cold(self, sim, b, nv):
        import torch
        from mujoco_metal.operation_ownership import TorchBackingAdapter
        passive = sim._passive
        if passive.batch_size != b or int(passive._meta.nv) != nv:
            raise SourcePlanIncomplete('original passive source batch/nv differs')
        force, derivative = (passive._force, passive._damping_derivative)
        cached = getattr(sim, '_damping_tangent', None)
        if force is None and derivative is None:
            if cached is not None:
                self._check_original013_preserved_passive_cache(sim, b, nv)
            return True
        for name, value in (('_force', force), ('_damping_derivative', derivative)):
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != (b, nv) or value.dtype != torch.float32 or (TorchBackingAdapter.canonical_device(value.device) != 'mps:0') or (not value.is_contiguous()) or (value.storage_offset() != 0) or (value.untyped_storage().nbytes() != 4 * b * nv) or value.is_conj() or value.is_neg():
                raise SourcePlanIncomplete('original passive source cache pair/layout differs: ' + name)
        if cached is not None and cached is not derivative:
            self._check_original013_preserved_passive_cache(sim, b, nv)
        return False

    def _original013_borrowed_system_view_sources(self, model, descriptor, b, nv, nr, nc):
        """Original returned-view ABI derived from immutable constructor terms.

        This emits metadata only. It never creates a view/Tensor, reads data,
        infers a bound from a current graph, or normalizes original storage.
        """
        from .capacity import solver_debug_layout, primal_scratch_floats
        from .contact_precision import RECORD_WORDS
        if b == 1:
            return {}
        coupled = dict(self._pieces)['coupled']
        meta = dict(coupled.source_metadata)
        if meta['component_header_replacement'] or meta['constructor_batch'] != b:
            raise SourcePlanIncomplete('batched returned views require original dense constructor source')
        nt, nb = int(model.ntree), int(model.nbody)
        debug = solver_debug_layout(nv, nr, descriptor.solver_type, nt, nb, 0, 0, 'dense')
        stride = debug['final_stride']
        if stride != meta['debug_stride']:
            raise SourcePlanIncomplete('batched debug source layout differs from original constructor')
        prefix = nr * nr + 7 * nr
        core = primal_scratch_floats(nv, nr, descriptor.solver_type, 0, 0, 'dense') - 2 * max(nv, 1) - max(nr, 1) - 6 - 12 * max(nv, 1)
        island = prefix + core
        body = island + nv + nr + 2 * max(nt, 1)
        aref_low = prefix + debug['high_low_workspace_offset'] + 8 * max(nv, 1) + 2 * max(nr, 1)
        residents = {term.path: term for term in coupled.residents}
        result = {}
        def add(name, owner, shape, dtype, offset, strides):
            path = ('_coupled_constraints', '_workspace', owner)
            term = residents.get(path)
            if term is None or term.dtype != 'float32' or term.payload_bytes != 4 * term.elements:
                raise SourcePlanIncomplete('returned view source owner absent: ' + name)
            end = offset + sum((size - 1) * step for size, step in zip(shape, strides)) if all(shape) else offset
            if offset < 0 or (all(shape) and end >= term.elements) or max(end,offset,term.elements) > (1 << 31)-1:
                raise SourcePlanIncomplete('returned view source exceeds original owner/int32 extent: ' + name)
            result[name] = (path, term.shape, term.dtype, term.payload_bytes, shape, dtype, offset, strides)
        add('solver_diagnostics','out_diagnostics',(b,2),'float32',0,(10,1))
        add('solver_history','out_diagnostics',(b,8),'float32',2,(10,1))
        add('W','workspace_debug',(b,nr,nr),'float32',0,(stride,nr,1))
        sim = self.owner_ref()
        if sim is None or self._state_ref() is not sim._state:
            raise SourcePlanIncomplete('original returned-view simulation/state source owner expired')
        publication = self._original013_step_exchange
        publication_generation = None
        if publication is not None:
            # This validates original weak allocation origins, binding/source
            # fingerprints, native exchange generation and current residents.
            # The exact physical lambda owner remains a constructor resident.
            self._check_original013_constructor_birth_catalog(sim)
            publication_generation = publication.producing_generation
        preserved_lambda = _original013_preserved_lambda_epoch(
            sim._state.generation, getattr(sim, '_last_coupled_generation', None),
            publication_generation, getattr(sim, '_last_coupled', None) is not None)
        for name,multiplier in (('R',0),('ar',1),('rhs',2),('lambda',3),('lo',4),('hi',5)):
            if name == 'lambda' and preserved_lambda:
                add(name,'position_refresh_old_extra_aref',(b,nr),'float32',0,(nr,1))
            else:
                add(name,'workspace_debug',(b,nr),'float32',nr*nr+multiplier*nr,(stride,1))
        add('ar_low','workspace_debug',(b,nr),'float32',aref_low,(stride,1))
        for name,width,offset in (('dof_island',nv,island),('row_island',nr,island+nv),('midpoint_blocked_body',nb,body),('midpoint_blocked_tree',nt,body+max(nb,1))):
            add(name,'workspace_debug',(b,width),'int32',offset,(stride,1))
        for offset,name in enumerate(('contact_mask','contact_distance','contact_velocity','contact_reference','contact_impedance')):
            add(name,'contact_row_data',(b,nc),'float32',offset,(nc*RECORD_WORDS,RECORD_WORDS))
        for offset,name in ((0,'contact_normal'),(3,'contact_tangent1'),(6,'contact_tangent2'),(9,'contact_position')):
            add(name,'contact_frame',(b,nc,3),'float32',offset,(12*nc,12,1))
        add('contact_force','force_outputs',(b,nc),'float32',0,(11*nc,11))
        add('contact_force_rows','force_outputs',(b,nc,5),'float32',0,(11*nc,11,1))
        add('contact_solver_rows','force_outputs',(b,nc,11),'float32',0,(11*nc,11,1))
        if descriptor.cone_type == 1:
            add('contact_wrench','force_outputs',(b,nc,6),'float32',0,(11*nc,11,1))
        if descriptor.nr_joint:
            add('joint_force','force_outputs',(b,descriptor.nr_joint),'float32',max(b*nc*11,1),(descriptor.nr_joint,1))
        return result

    def _declare_original013_current_source_inputs(self, sim, state, *, ledger, model, cc, counts, lowering, b, nv, nr, nc):
        """Independent source declarations reused by full operation planners.

        No clone/data factory or device work. Current selector observations
        validate these source shapes/roles and never define their own bounds.
        Whole restore remains unsupported until all remaining terms compose.
        """
        import torch
        from mujoco_metal.operation_ownership import TorchBackingAdapter
        trees, bodies = (int(cc._solver_island_ntree), int(cc._solver_island_nbody))
        if bodies != counts['nbody'] or trees != int(model.ntree):
            raise SourcePlanIncomplete('original solver island metadata differs')
        schema = _original013_query_field_schema(b, nv, nr, nc, bodies, trees, lowering['nr_joint'], cone_type=int(cc.descriptor.cone_type))
        passive_cold = self._passive_lazy_source_cold(sim, b, nv)
        known = {}
        source_views = self._original013_borrowed_system_view_sources(model, cc.descriptor, b, nv, nr, nc)

        def declare(value, shape, dtype, label, gather=0, *, contiguous=False, source_view=None):
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or str(value.dtype) != 'torch.' + dtype or (TorchBackingAdapter.canonical_device(value.device) != 'mps:0'):
                raise SourcePlanIncomplete('query input differs from independent source declaration: ' + label)
            if contiguous and (not value.is_contiguous()):
                raise SourcePlanIncomplete('query declared contiguous source layout differs: ' + label)
            if value.is_conj() or value.is_neg():
                raise SourcePlanIncomplete('query source conjugate/negative view is not the declared native layout')
            if gather == 0 and source_view is None and (not value.is_contiguous()):
                raise SourcePlanIncomplete('query source compact layout differs: ' + label)
            if gather and source_view is None:
                field = label.rsplit('.', 1)[-1]
                slot_stride = 11 if field in ('contact_force', 'contact_force_rows', 'contact_wrench') else 12 if len(shape) == 3 else 60
                expected_strides = (slot_stride, 1) if len(shape) == 3 else (slot_stride,)
                if len(shape) not in (2, 3) or any((size > 1 and stride != expected for size, stride, expected in zip(shape[1:], value.stride()[1:], expected_strides))):
                    raise SourcePlanIncomplete('query declared slot-view stride source differs: ' + label)
            token, full_bytes, domain = TorchBackingAdapter.observe(value, placeholder=True)
            if source_view is not None:
                path,owner_shape,owner_dtype,owner_bytes,expected_shape,expected_dtype,offset,strides = source_view
                owner = sim
                for key in path:
                    owner = owner[key] if type(owner) in (dict,tuple,list) else object.__getattribute__(owner,'__dict__')[key]
                declared_owner = known.get(id(owner))
                if (declared_owner is None or declared_owner[0] is not owner or declared_owner[1:3] != (owner_shape,owner_dtype) or
                        tuple(value.shape) != expected_shape or dtype != expected_dtype or
                        value.storage_offset() != offset or tuple(value.stride()) != strides or
                        (token,full_bytes,domain) != TorchBackingAdapter.observe(owner,placeholder=True) or full_bytes != owner_bytes):
                    raise SourcePlanIncomplete('original returned view owner/offset/stride source differs: ' + label)
            backing = ledger._backings.get(token)
            if backing is None or backing['bytes'] != full_bytes or backing['device'] != domain or (not (backing['resident'] or backing['created'] or backing['export'] or backing['pending'] or backing['borrows'])):
                raise SourcePlanIncomplete('query declared source has no complete backing custody: ' + label)
            row = (value, shape, dtype, label, gather)
            old = known.get(id(value))
            if old is not None and old[1:3] != row[1:3]:
                raise SourcePlanIncomplete('query source Tensor-object declarations conflict')
            if old is None:
                known[id(value)] = row
        for group, terms in self._pieces:
            for term in terms.residents:
                value = state if group == 'state' else sim
                for key in term.path:
                    value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
                declare(value, term.shape, term.dtype, term.role, contiguous=True)

        def declared_path(group, path):
            value = state if group == 'state' else sim
            for key in path:
                value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
            return value
        for group, terms in self._pieces:
            aliases = terms.aliases if group == 'core' else getattr(terms, 'exact_aliases', ())
            for path, owner_path in aliases:
                if declared_path(group, path) is not declared_path(group, owner_path):
                    raise SourcePlanIncomplete('query constructor source exact alias differs: ' + repr(path))
            for view in getattr(terms, 'views', ()):
                if not isinstance(view, ConstructorBackingView):
                    raise SourcePlanIncomplete('query constructor source view descriptor differs')
                value = declared_path(group, view.path)
                owner = declared_path(group, view.owner_path)
                expected_owner = known.get(id(owner))
                if expected_owner is None or expected_owner[0] is not owner:
                    raise SourcePlanIncomplete('query constructor view has no declared source owner: ' + repr(view.owner_path))
                token, full_bytes, domain = TorchBackingAdapter.observe(value, placeholder=True)
                owner_token, owner_bytes, owner_domain = TorchBackingAdapter.observe(owner, placeholder=True)
                if value.storage_offset() != view.storage_offset or full_bytes != view.backing_bytes or owner_bytes != view.backing_bytes or (domain != owner_domain) or (token != owner_token):
                    raise SourcePlanIncomplete('query constructor source view/backing differs: ' + repr(view.path))
                declare(value, view.shape, view.dtype, 'constructor_view.' + '.'.join((str(key) for key in view.path)), contiguous=True)
        if not passive_cold:
            declare(sim._passive._force, (b, nv), 'float32', '_passive._force', contiguous=True)
            declare(sim._passive._damping_derivative, (b, nv), 'float32', '_passive._damping_derivative', contiguous=True)
        cached=getattr(sim,'_damping_tangent',None)
        if cached is not None and cached is not sim._passive._damping_derivative:
            self._check_original013_preserved_passive_cache(sim,b,nv)
            declare(cached,(b,nv),'float32','model_adoption.preserved_unused_passive_derivative',contiguous=True)

        def declared_system(system, label, *, stored_history):
            if system is None:
                return
            if type(system) is not dict or set(system) != {name for name, _, _, _, _ in schema}:
                raise SourcePlanIncomplete('query current system source schema differs: ' + label)
            for name, shape, dtype, role, gather in schema:
                declare(system[name], shape, dtype, label + '.' + name, 0 if stored_history else gather, contiguous=stored_history, source_view=None if stored_history else source_views.get(name))
        declared_system(getattr(sim, '_last_coupled', None), '_last_coupled', stored_history=False)
        for name in ('_last_sensor_qacc', '_last_sensor_qacc_low', '_last_recovery_qacc_low'):
            value = getattr(sim, name, None)
            if value is not None:
                declare(value, (b, nv), 'float32', name, contiguous=True)
        previous = sim._accepted_step
        if previous is not None:
            meta = {'accepted_mask': ((b,), 'bool'), 'status': ((b,), 'int32'), 'acceleration': ((b, nv), 'float32'), 'input_time': ((b,), 'float32'), 'generation': ((), 'int64'), 'input_generation': ((), 'int64')}
            if type(previous) is not dict or set(previous) != {'system', *meta}:
                raise SourcePlanIncomplete('query accepted history metadata source differs')
            declared_system(previous['system'], '_accepted_step.system', stored_history=True)
            for name, (shape, dtype) in meta.items():
                declare(previous[name], shape, dtype, '_accepted_step.' + name, contiguous=True)
        record=sim._forward_stages._record
        if record is not None:
            from .forward_context_sources import validate_forward_record, ForwardRecordReceipt
            receipt=self._original013_forward_publication
            if type(receipt)is not ForwardRecordReceipt or receipt.provider()is not self or receipt.record()is not record:
                raise SourcePlanIncomplete('current lifecycle forward record lacks source publication')
            forward_rows=[]
            validate_forward_record(self,sim,record,prior=receipt,source_declarations=forward_rows)
            for value,shape,dtype,label,gather in forward_rows:
                previous=known.get(id(value))
                row=(value,shape,dtype,label,gather)
                if previous is not None:
                    if previous[0]is not value or previous[1:3]!=(shape,dtype)or previous[4]!=gather:
                        raise SourcePlanIncomplete('forward and original source declarations disagree')
                else:known[id(value)]=row
        return (known, schema)

    def _owned_query_selector_callback_source_terms(self, sim, state):
        """Check only original callback expansion edges before live selection.

        This is not a bound on other current roots, callback/helper storage,
        selector work, retained peak or a whole HOST/native admission.
        """
        import types
        from mujoco_metal.simulation import MetalSimulation
        from mujoco_metal.device_state import DeviceState
        if type(sim) is not MetalSimulation or type(state) is not DeviceState or state is not sim._state:
            raise SourcePlanIncomplete('query selector callback owner class differs')
        ctor_code = MetalSimulation.__init__.__code__
        fields = object.__getattribute__(state, '__dict__')
        if type(fields) is not dict:
            raise SourcePlanIncomplete('query selector callback field map is not an exact dictionary')
        for field, name, freevars, nargs, keywords in _ORIGINAL013_QUERY_SELECTOR_CALLBACK_SCHEMA:
            callback = fields.get(field)
            codes = tuple((code for code in ctor_code.co_consts if type(code) is types.CodeType and code.co_name == name))
            if len(codes) != 1 or type(callback) is not types.FunctionType or callback.__code__ is not codes[0] or (callback.__code__.co_freevars != freevars) or (freevars != ('self',)):
                raise SourcePlanIncomplete('query selector callback source code differs')
            closure = callback.__closure__
            if type(closure) is not tuple or len(closure) != 1 or type(closure[0]) is not types.CellType:
                raise SourcePlanIncomplete('query selector callback closure schema differs')
            try:
                owner = closure[0].cell_contents
            except ValueError as error:
                raise SourcePlanIncomplete('query selector callback self cell is empty') from error
            if owner is not sim:
                raise SourcePlanIncomplete('query selector callback self belongs to a different owner')
            defaults = callback.__defaults__
            if nargs == 0:
                if defaults is not None:
                    raise SourcePlanIncomplete('query selector callback unexpected positional defaults')
            elif type(defaults) is not tuple or len(defaults) != nargs or any((value is not None for value in defaults)):
                raise SourcePlanIncomplete('query selector callback positional defaults differ')
            kwdefaults = callback.__kwdefaults__
            if not keywords:
                if kwdefaults is not None:
                    raise SourcePlanIncomplete('query selector callback unexpected keyword defaults')
            else:
                if type(kwdefaults) is not dict or len(kwdefaults) != len(keywords):
                    raise SourcePlanIncomplete('query selector callback keyword-default header differs')
                maximum = max((len(key) for key in keywords))
                for key in kwdefaults:
                    if type(key) is not str or len(key) > maximum or key not in keywords:
                        raise SourcePlanIncomplete('query selector callback keyword name differs')
                for key in keywords:
                    if kwdefaults[key] is not None:
                        raise SourcePlanIncomplete('query selector callback keyword value differs')
        return dict(source_complete=False, original_state_callback_edges_checked=True, source_callback_schema=_ORIGINAL013_QUERY_SELECTOR_CALLBACK_SCHEMA, extra_Tensor_edges_from_checked_callback_expansion=0, other_current_selector_roots_complete=False, independent_query_multiplicity_qualified=False, callback_helper_and_retention_resource_complete=False, whole_entry_eligible=False)

    def _cached_accepted_assembly_source_plan(self, inputs, checked, sim, state, context):
        """Original cached prefix, including the real scalar-Tensor comparison.

        A solve-free cache return still owns its original boolean equality
        output and backend scalar feed. The original implicit bool read is
        unchanged. Deferred custody never treats it as a new retirement
        event. A stale generation reaches a separately source-admitted
        original recompute phase before that phase's first data mutation.
        """
        import torch
        import platform
        from .operation_ownership import OperationPlan
        if (type(inputs) is not dict or set(inputs) != {'ctrl', 'force', 'recompute'} or
                inputs['ctrl'] is not None or inputs['force'] is not None or
                inputs['recompute'] is not False or set(checked) != {'phase'} or
                checked['phase'] != 'borrowed_assembly'):
            raise SourcePlanIncomplete('cached assembly exact original None-input/false phase differs')
        # The unchanged original default call skips the entire cache-test
        # block when this source-owned Python validity flag is false. This
        # prefix performs no Tensor operation/readback/allocation. The actual
        # original fallthrough separately extends borrowed_recompute before
        # its first smooth/held/physical mutation; never reserve a solve twice.
        if getattr(sim, '_assembled_system_valid', None) is False:
            from .simulation import MetalSimulation
            from .device_state import DeviceState
            if (type(sim) is not MetalSimulation or type(state) is not DeviceState or
                    sim._state is not state or state.batch_size != dict(context['selection_metadata'])['batch'] or
                    context['profile'] != 'integrated_euler_v1' or context['device'] != 'mps' or
                    getattr(sim, '_accepted_step', None) is not None or getattr(sim, '_last_coupled', None) is not None or
                    getattr(sim, '_last_coupled_generation', None) is not None):
                raise SourcePlanIncomplete('cold default assembly source owner/empty-history differs')
            return OperationPlan(source_seal=self.source_seal, operation='borrowed_assembly',
                                 creations=(), creation_layouts=(), additional_bytes=0,
                                 reservation_device='mps:0', completion='deferred')
        record = sim._accepted_step
        # Original assembled_system(recompute=True) publishes a borrowed
        # _last_coupled result even before any step/accepted history exists.
        # Its following default query returns that exact dictionary when the
        # Python generation is current. No Tensor comparison/clone/dispatch
        # occurs on this source path. Validate its full independently declared
        # system/view/backing union before admitting an empty deferred prefix.
        if record is None and getattr(sim, '_assembled_system_valid', None) is True:
            from .simulation import MetalSimulation
            from .device_state import DeviceState
            counts, lowering = dict(context['model_counts']), dict(context['lowering_counts'])
            batch = _count('cached recompute declared batch', dict(context['selection_metadata'])['batch'], 1)
            if (type(sim) is not MetalSimulation or type(state) is not DeviceState or
                    self.owner_ref() is not sim or self._state_ref() is not state or sim._state is not state or
                    context['profile'] != 'integrated_euler_v1' or context['device'] != 'mps' or
                    context['source_seal'] != self.source_seal or state.batch_size != batch or sim.batch_size != batch or
                    type(state.generation) is not int or type(getattr(sim, '_last_coupled_generation', None)) is not int or
                    sim._last_coupled_generation != state.generation or type(getattr(sim, '_last_coupled', None)) is not dict):
                raise SourcePlanIncomplete('cached recompute current-generation source owner/metadata differs')
            self._declare_original013_current_source_inputs(
                sim, state, ledger=sim._original013_ownership, model=sim._mjmodel,
                cc=sim._coupled_constraints, counts=counts, lowering=lowering, b=batch,
                nv=counts['nv'], nr=lowering['nr'], nc=lowering['ncontacts_max'])
            return OperationPlan(source_seal=self.source_seal, operation='borrowed_assembly',
                                 creations=(), creation_layouts=(), additional_bytes=0,
                                 reservation_device='mps:0', children=(), transfers=(), completion='deferred')
        if (getattr(sim, '_assembled_system_valid', False) is not True or
                type(record) is not dict or type(state.generation) is not int or
                type(record.get('system')) is not dict):
            raise SourcePlanIncomplete('cached assembly accepted-history prefix source differs')
        generation = record.get('generation')
        if type(generation) not in (int, torch.Tensor):
            raise SourcePlanIncomplete('cached assembly original generation metadata differs')
        if (getattr(sim, '_last_coupled', None) is not None and
                type(getattr(sim, '_last_coupled_generation', None)) is not int):
            raise SourcePlanIncomplete('cached fallback generation requires a separate source branch')
        # Independent model-derived record layouts and complete backing union;
        # no getter, export, clone, scalar read, or Plan payload is executed.
        self._accepted_export_source_plan({}, {'phase': 'accepted_output'}, sim, state, context)
        tensor_generation = type(generation) is torch.Tensor
        if tensor_generation:
            version = platform.mac_ver()[0].split('.')
            if not version or not version[0].isdigit() or int(version[0]) < 15:
                raise SourcePlanIncomplete('cached comparison older-Mac gather/copy branch remains OPEN')
        rows = (('borrowed_cached_generation_equal', 1),) if tensor_generation else ()
        layouts = (((), 'bool', 'mps:0'),) if tensor_generation else ()
        # Pinned eq_scalar_out_mps -> binaryOpScalar -> wrapped CPU int64
        # scalar -> getMPSScalar(Long)=8 -> graph scalar feed (8). The original
        # bool result is one compact byte, with no Mac15 output gather copy.
        # Original bool->is_nonzero->item has one HOST byte and no MPS copy
        # temporary. SDK pools/headers are not inferred from these payloads.
        return OperationPlan(source_seal=self.source_seal, operation='borrowed_assembly',
                             creations=rows, creation_layouts=layouts,
                             additional_bytes=9 if tensor_generation else 0,
                             reservation_device='mps:0', children=(), transfers=(),
                             completion='deferred')

    def bind_original013_finalizer_input_fault_source(self, sim, *, writer_code, source_path, source_sha256):
        """Bind one independently frozen original fault writer; no device work.

        This private qualification source capability never changes a kernel,
        numerical argument, simulation buffer, Limits or completion policy.
        It must be issued after original constructor publication and before
        the original fixture installs its input-corruption closure.
        """
        import ast
        import hashlib
        import types
        import weakref
        import sys
        from pathlib import Path
        import torch
        from .operation_ownership import _ORIGINAL013_AUTHORITY_KEY
        if (self.owner_ref() is not sim or self._state_ref() is not sim._state or
                not self._constructor_consumed or self._metadata is not None or self._staging is not None or
                self._original013_constructor_birth_catalog_state[0] != 'published_ready' or
                self._original013_finalizer_input_fault_source is not None):
            raise SourcePlanIncomplete('fault writer source has no fresh original published constructor')
        ledger = vars(sim).get('_original013_ownership')
        if (ledger is None or ledger._plan_source is not self or ledger._sim() is not sim or
                ledger._authority_get(_ORIGINAL013_AUTHORITY_KEY) is not None):
            raise SourcePlanIncomplete('fault source may not rebind during an owned operation')
        if type(source_path) is not str or type(source_sha256) is not str or type(writer_code) is not types.CodeType:
            raise SourcePlanIncomplete('frozen original fault writer source/code required')
        path = Path(source_path)
        if not path.is_absolute():
            raise SourcePlanIncomplete('fault source path must be actual absolute source')
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != source_sha256:
            raise SourcePlanIncomplete('original fault source bytes changed')
        module = ast.parse(payload, filename=source_path)
        fixtures = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'test_native_sdf_capacity_failure_clears_loaded_force_outputs']
        if len(fixtures) != 1:
            raise SourcePlanIncomplete('original fault fixture source absent')
        writers = [n for n in fixtures[0].body if isinstance(n, ast.FunctionDef) and n.name == 'finalize']
        if len(writers) != 1 or hashlib.sha256(ast.dump(writers[0], include_attributes=False).encode()).hexdigest() != 'e00698b7c5a73dfbfaf2a806863d6c2729ec80d1c9597f3c92081e5caca1ada0':
            raise SourcePlanIncomplete('fault writer source differs from independently reviewed original AST')
        compiled = compile(payload, source_path, 'exec', dont_inherit=True)
        fixtures_code = [c for c in compiled.co_consts if type(c) is types.CodeType and c.co_name == fixtures[0].name]
        expected = [c for c in fixtures_code[0].co_consts if type(c) is types.CodeType and c.co_name == 'finalize'] if len(fixtures_code) == 1 else []
        if (len(expected) != 1 or writer_code != expected[0] or writer_code.co_filename != source_path or
                writer_code.co_firstlineno != expected[0].co_firstlineno or writer_code.co_freevars != ('inject', 'real_finalize')):
            raise SourcePlanIncomplete('actual original fault writer bytecode/closure source differs')
        frame = sys._getframe().f_back
        while frame is not None and frame.f_code != fixtures_code[0]:
            frame = frame.f_back
        if frame is None or frame.f_code.co_filename != source_path:
            raise SourcePlanIncomplete('fault source has no actual original fixture caller')
        parent_code = frame.f_code
        del frame
        cc = sim._coupled_constraints
        context = dict(self._constructor_source_context)
        batch = dict(context['selection_metadata'])['batch']
        original = cc._contact_sdf_finalize_producer
        if (batch != sim._state.batch_size or batch != cc.batch_size or batch != 3 or
                type(original) is not torch._C._mps_MetalKernel or
                cc._sdf_seed_count != 51 or cc._sdf_seed_tile != 32 or
                int(sim._mjmodel.opt.sdf_initpoints) != cc._sdf_seed_count):
            raise SourcePlanIncomplete('original three-world 51-witness fault source selection differs')
        self._check_original013_binding_witnesses(sim)
        self._original013_finalizer_input_fault_source = (
            weakref.ref(cc), weakref.ref(original), weakref.ref(writer_code),
            source_path, source_sha256, cc._sdf_seed_count, cc._sdf_seed_tile, batch,
            weakref.ref(parent_code))

    def _original013_finalizer_input_fault_source_terms(self, sim):
        """Exact original fault-input stores and hidden C++ scalar payload.

        TensorIndexing::valueToTensor makes one native dtype scalar Tensor
        per assignment. Contiguous nonzero scalar fills also acquire a
        graph scalar of that dtype; zero fills use the existing blit path.
        Same-shape scalar dst.copy_(src) adds no gather or scalar read.
        These are source payload bounds, not an opaque SDK/allocator peak.
        """
        import types
        import sys
        import torch
        cc = sim._coupled_constraints
        callback = cc._contact_sdf_finalize_producer
        binding = self._original013_finalizer_input_fault_source
        if callback is None:
            if binding is not None:
                raise SourcePlanIncomplete('bound finalizer source disappeared')
            return 0
        if type(callback) is torch._C._mps_MetalKernel:
            if binding is not None and callback is not binding[1]():
                raise SourcePlanIncomplete('original finalizer kernel identity changed')
            return 0
        if binding is None or binding[0]() is not cc or type(callback) is not types.FunctionType:
            raise SourcePlanIncomplete('Python finalizer source is not the independently bound original writer')
        code = binding[2]()
        if (code is None or callback.__code__ is not code or callback.__defaults__ is not None or
                callback.__kwdefaults__ is not None or
                callback.__closure__ is None or len(callback.__closure__) != 2):
            raise SourcePlanIncomplete('original fault writer function source/header changed')
        inject, original = (cell.cell_contents for cell in callback.__closure__)
        if type(inject) is not list or len(inject) != 1 or type(inject[0]) is not bool or original is not binding[1]():
            raise SourcePlanIncomplete('original fault writer closure/kernel source changed')
        frame = sys._getframe().f_back
        parent_code = binding[8]()
        while frame is not None and frame.f_code is not parent_code:
            frame = frame.f_back
        if (frame is None or frame.f_locals.get('sim') is not sim or
                frame.f_locals.get('finalize') is not callback or frame.f_locals.get('inject') is not inject or
                frame.f_locals.get('real_finalize') is not original):
            raise SourcePlanIncomplete('fault source escaped its exact original fixture owner/locals')
        del frame
        seeds, tile, batch = binding[5:8]
        if (batch != cc.batch_size or batch != sim._state.batch_size or
                seeds != cc._sdf_seed_count or tile != cc._sdf_seed_tile or
                seeds != int(sim._mjmodel.opt.sdf_initpoints)):
            raise SourcePlanIncomplete('original fault writer staged producer inputs changed')
        # Original exact writer has 2 scalar stores per admitted seed, and
        # only the first record coordinate is zero. The original assertions
        # reject any other control header before the first workspace write.
        assignments = 2 * seeds
        nonzero = assignments - 1
        return 4 * assignments + 4 * nonzero

    def _original013_forward_return_view_sources(self, model, descriptor, b, nv, nr, nc):
        """Original returned-view ABI derived from immutable constructor terms.

        This emits metadata only. It never creates a view/Tensor, reads data,
        infers a bound from a current graph, or normalizes original storage.
        """
        from .capacity import solver_debug_layout, primal_scratch_floats
        from .contact_precision import RECORD_WORDS
        coupled = dict(self._pieces)['coupled']
        meta = dict(coupled.source_metadata)
        if meta['component_header_replacement'] or meta['constructor_batch'] != b:
            raise SourcePlanIncomplete('batched returned views require original dense constructor source')
        nt, nb = int(model.ntree), int(model.nbody)
        debug = solver_debug_layout(nv, nr, descriptor.solver_type, nt, nb, 0, 0, 'dense')
        stride = debug['final_stride']
        if stride != meta['debug_stride']:
            raise SourcePlanIncomplete('batched debug source layout differs from original constructor')
        prefix = nr * nr + 7 * nr
        core = primal_scratch_floats(nv, nr, descriptor.solver_type, 0, 0, 'dense') - 2 * max(nv, 1) - max(nr, 1) - 6 - 12 * max(nv, 1)
        island = prefix + core
        body = island + nv + nr + 2 * max(nt, 1)
        aref_low = prefix + debug['high_low_workspace_offset'] + 8 * max(nv, 1) + 2 * max(nr, 1)
        residents = {term.path: term for term in coupled.residents}
        result = {}
        def add(name, owner, shape, dtype, offset, strides):
            path = ('_coupled_constraints', '_workspace', owner)
            term = residents.get(path)
            if term is None or term.dtype != 'float32' or term.payload_bytes != 4 * term.elements:
                raise SourcePlanIncomplete('returned view source owner absent: ' + name)
            end = offset + sum((size - 1) * step for size, step in zip(shape, strides)) if all(shape) else offset
            if offset < 0 or (all(shape) and end >= term.elements) or max(end,offset,term.elements) > (1 << 31)-1:
                raise SourcePlanIncomplete('returned view source exceeds original owner/int32 extent: ' + name)
            result[name] = (path, term.shape, term.dtype, term.payload_bytes, shape, dtype, offset, strides)
        add('solver_diagnostics','out_diagnostics',(b,2),'float32',0,(10,1))
        add('solver_history','out_diagnostics',(b,8),'float32',2,(10,1))
        add('W','workspace_debug',(b,nr,nr),'float32',0,(nr*nr if b==1 else stride,nr,1))
        for name,multiplier in (('R',0),('ar',1),('rhs',2),('lambda',3),('lo',4),('hi',5)):
            add(name,'workspace_debug',(b,nr),'float32',nr*nr+multiplier*nr,(stride,1))
        add('ar_low','workspace_debug',(b,nr),'float32',aref_low,(stride,1))
        for name,width,offset in (('dof_island',nv,island),('row_island',nr,island+nv),('midpoint_blocked_body',nb,body),('midpoint_blocked_tree',nt,body+max(nb,1))):
            add(name,'workspace_debug',(b,width),'int32',offset,(stride,1))
        for offset,name in enumerate(('contact_mask','contact_distance','contact_velocity','contact_reference','contact_impedance')):
            add(name,'contact_row_data',(b,nc),'float32',offset,(nc*RECORD_WORDS,RECORD_WORDS))
        for offset,name in ((0,'contact_normal'),(3,'contact_tangent1'),(6,'contact_tangent2'),(9,'contact_position')):
            add(name,'contact_frame',(b,nc,3),'float32',offset,(12*nc,12,1))
        add('contact_force','force_outputs',(b,nc),'float32',0,(11*nc,11))
        add('contact_force_rows','force_outputs',(b,nc,5),'float32',0,(11*nc,11,1))
        add('contact_solver_rows','force_outputs',(b,nc,11),'float32',0,(11*nc,11,1))
        if descriptor.cone_type == 1:
            add('contact_wrench','force_outputs',(b,nc,6),'float32',0,(11*nc,11,1))
        if descriptor.nr_joint:
            add('joint_force','force_outputs',(b,descriptor.nr_joint),'float32',max(b*nc*11,1),(descriptor.nr_joint,1))
        return result

    def publish_original013_forward(self, scope, sim, record, result):
        """Bind only source-validated weak identities after original publish."""
        import weakref
        import sys
        from .forward_context_sources import validate_forward_record, ForwardRecordReceipt
        from .operation_ownership import Operation
        from .simulation import _original013_forward_result
        caller=sys._getframe(1)
        if (type(scope)is not Operation or scope._ledger._plan_source is not self or
                scope._ledger._sim()is not sim or self.owner_ref()is not sim or
                not scope._active or scope._plan is None or scope.parent is not None or
                scope.name not in ('forward_position','forward_velocity','forward_actuation','forward_acceleration','forward_constraint') or
                caller.f_code is not _original013_forward_result.__code__ or
                caller.f_locals.get('scope')is not scope or caller.f_locals.get('sim')is not sim or
                caller.f_locals.get('record')is not record or caller.f_locals.get('result')is not result):
            raise SourcePlanIncomplete('forward publication has no exact admitted original return handoff')
        scope._assert_current_authority()
        expected={'forward_position':1,'forward_velocity':2,'forward_actuation':3,'forward_acceleration':4,'forward_constraint':5}[scope.name]
        if int(record.stage)!=expected or (result is not record if expected==1 else result is not record.values[record.stage]):
            raise SourcePlanIncomplete('original forward result/stage publication differs')
        prior=self._original013_forward_publication
        if expected==1:prior=None
        elif prior is None or prior.record()is not record:
            raise SourcePlanIncomplete('later forward publish lacks its own prefix provenance')
        leaves=validate_forward_record(self,sim,record,scope=scope,prior=prior)
        self._original013_forward_publication=ForwardRecordReceipt(weakref.ref(self),weakref.ref(record),int(record.stage),leaves)

    def _forward_source_plan(self, operation, inputs, checked, sim, state, context):
        """Selected unchanged dense/no-optional forward family source admission.

        Pure constructor/source terms and weak prefix provenance precede every
        original write. No device values, physics, copies or waits occur here.
        Full HOST/SDK peak and remaining API selections remain independent gates.
        """
        from .operation_ownership import OperationPlan
        from .forward_context_sources import validate_forward_record, ForwardRecordReceipt
        from .forward_creation_components import forward_creation_rows
        from .forward_data_volume_components import forward_data_volume
        from .forward_control_volume_components import forward_control_volume
        import torch
        schemas={
            'forward_position':{'qpos','mocap_pos','mocap_quat','skipsensor'},
            'forward_velocity':{'record','qvel','skipsensor'},
            'forward_actuation':{'record','ctrl','act','time'},
            'forward_acceleration':{'record','qfrc_applied'},
            'forward_constraint':{'record','skipsensor'},
        }
        if (operation not in schemas or type(inputs)is not dict or set(inputs)!=schemas[operation] or
                set(checked)!={'phase'} or checked['phase']!=operation):
            raise SourcePlanIncomplete('exact original forward entry source required')
        for key,value in inputs.items():
            if key=='record':continue
            if key=='skipsensor':
                if type(value)is not bool:raise SourcePlanIncomplete('forward sensor selector type differs')
            elif value is not None:
                raise SourcePlanIncomplete('original external forward input selection remains uncomposed: '+key)
        for name in ('_force_plugins','_legacy_actuator_plugins','_native_actuator_plugins','_native_plugins'):
            if tuple(getattr(sim,name,())):raise SourcePlanIncomplete('forward plugin callback source remains uncomposed')
        for name in ('_clear_rows_shader','_clear_int_rows_shader','_update_float_rows_shader','_copy_int_rows_shader'):
            if type(getattr(state,name,None))is not torch._C._mps_MetalKernel:
                raise SourcePlanIncomplete('forward native masked-row shader selection differs: '+name)
        if (getattr(sim,'_energy',None)is not None or getattr(sim,'_energy_computed',None)is not None or
                sim._history_program._kinds or len(sim._history_program.entries)or sim._history_program.nu!=0):
            raise SourcePlanIncomplete('forward energy/history selection remains uncomposed')
        current=sim._forward_stages._record
        receipt=self._original013_forward_publication
        if current is not None:
            if type(receipt)is not ForwardRecordReceipt or receipt.provider()is not self or receipt.record()is not current:
                raise SourcePlanIncomplete('forward current record lacks its own source publication')
            validate_forward_record(self,sim,current,prior=receipt)
        if operation!='forward_position':
            if inputs['record']is not current or current is None:
                raise ValueError('forward-stage record is stale or belongs to another simulation')
        # Reuse only the complete independently reviewed dense source selection,
        # constructor/live union and current system ABI checks. This builds HOST
        # metadata; it never executes or reserves another assembly operation.
        self._borrowed_assembly_source_plan({'ctrl':None,'force':None,'recompute':True},
            {'phase':'borrowed_assembly'},sim,state,context)
        counts=dict(context['model_counts']);lowering=dict(context['lowering_counts'])
        b=dict(context['selection_metadata'])['batch'];nv=counts['nv'];nr=lowering['nr'];nc=lowering['ncontacts_max']
        staged,paired,elliptic=self._sdf_route_source_terms(sim,context)
        cold=self._passive_lazy_source_cold(sim,b,nv)
        args=dict(batch=b,nv=nv,nr=nr,ncontacts=nc,sdf_stage_controls=staged,elliptic=elliptic,passive_cold=cold)
        creations=forward_creation_rows(operation,**args)
        data=forward_data_volume(operation,**args)
        cache_count=sum(1 for group,terms in self._pieces for view in getattr(terms,'views',())
                        if view.path[:2]==('_smooth','_position_views'))
        controls=forward_control_volume(operation,cache_rule_count=cache_count,elliptic=elliptic,paired_rows=paired)
        fault=self._original013_finalizer_input_fault_source_terms(sim)if operation=='forward_position'else 0
        return OperationPlan(source_seal=self.source_seal,operation=operation,
            creations=tuple((role,size)for role,size,layout in creations),
            creation_layouts=tuple(layout for role,size,layout in creations),
            additional_bytes=sum(size for _,size in data+controls)+fault,
            reservation_device='mps:0',completion='deferred')

    def _borrowed_assembly_source_plan(self, inputs, checked, sim, state, context):
        """Original direct borrowed assembly, using the owned-query recompute source.

        No rollback/output clones, fake parent query, extra solve or completion
        is introduced. Unknown source selections reject before held mutation.
        """
        import math
        import platform
        import torch
        import torch.utils.deterministic
        import mujoco
        from .operation_ownership import OperationPlan, TorchBackingAdapter
        if checked.get('phase') == 'borrowed_assembly' and type(inputs) is dict and inputs.get('recompute') is False:
            return self._cached_accepted_assembly_source_plan(inputs, checked, sim, state, context)
        if (set(checked) != {'phase'} or checked['phase'] not in ('borrowed_assembly', 'borrowed_recompute') or
                type(inputs) is not dict or set(inputs) != {'ctrl', 'force', 'recompute'} or
                type(inputs['recompute']) is not bool or
                (inputs['recompute'] is not True and checked['phase'] != 'borrowed_recompute') or
                inputs['ctrl'] is not None or inputs['force'] is not None):
            raise SourcePlanIncomplete('direct borrowed assembly requires the composed original recompute/None-input source')
        flags = dict(context['selection_metadata'])
        counts, lowering = (dict(context['model_counts']), dict(context['lowering_counts']))
        b = _count('batch', flags['batch'], 1)
        if context['profile'] != 'integrated_euler_v1' or context['device'] != 'mps' or state.batch_size != b or b > sim._coupled_constraints.limits.max_batch:
            raise SourcePlanIncomplete('original step source branch/layout not composed')
        for name in ('actuation', 'fixed_tendons', 'fluid_forces', 'sensor_query', 'euler_damping', 'component_mass', 'sparse_implicit', 'general_actuation', 'transmissions', 'spatial_tendons', 'flex', 'diag_exact', 'energy_sensors', 'cable', 'touch_grid', 'raw_sensor_replacement', 'sleep'):
            if flags[name] is not False:
                raise SourcePlanIncomplete('uncomposed original step selection: ' + name)
        if flags['passive_forces'] is not True or flags['coupled_constraints'] is not True or context['native_registrations']:
            raise SourcePlanIncomplete('original step passive/coupled/plugin source differs')
        version = platform.mac_ver()[0].split('.')
        if not version or not version[0].isdigit() or int(version[0]) < 15:
            raise SourcePlanIncomplete('original strided MPS graph branch/address composition remains OPEN')
        if self._constructor_empty_fill_mode != (bool(torch.are_deterministic_algorithms_enabled()), bool(torch.utils.deterministic.fill_uninitialized_memory)):
            raise SourcePlanIncomplete('original deterministic allocation source selection changed')
        model, cc = (sim._mjmodel, sim._coupled_constraints)
        d, layout = (cc.descriptor, cc._jacobian_layout)
        if cc.batch_size != b:
            raise SourcePlanIncomplete('original direct assembly batch source differs')
        b, nq, nv, nr, nc = (b, counts['nq'], counts['nv'], lowering['nr'], lowering['ncontacts_max'])
        if nq <= 1 or nv <= 1 or nr <= 0 or (nc < 0) or (nc > 0 and lowering['npairs'] <= 0):
            raise SourcePlanIncomplete('original empty/singleton step helper branches remain OPEN')
        if nc == 0:
            zero_seed_analytic = (lowering['npairs'] > 0 and cc._sdf_seed_count == 0 and cc._has_analytic_sdf_pairs)
            empty_pair_source = (lowering['npairs'] == 0 and not any((cc._has_analytic_sdf_pairs, cc._has_mesh_sdf_pairs, cc._has_source_analytic_pairs, cc._has_source_plane_sphere_pairs)))
            unsupported_hfield_sdf = (nc == 0 and lowering['npairs'] > 0 and
                    all({int(d.geom_type[int(a)]), int(d.geom_type[int(c)])} == {1, 8}
                        for a, c in zip(d.geom1, d.geom2)) and
                    all(int(value) == 0 for value in d.pair_max_contacts) and
                    not any((cc._has_analytic_sdf_pairs, cc._has_mesh_sdf_pairs,
                             cc._has_source_analytic_pairs, cc._has_source_plane_sphere_pairs,
                             cc._has_generic_contact_pairs, cc._has_plane_convex_pairs,
                             cc._common_ccd_requested)))
            if not (zero_seed_analytic or empty_pair_source or unsupported_hfield_sdf):
                raise SourcePlanIncomplete('zero-contact borrowed assembly requires a source-covered zero-contact route')
        if any((int(getattr(model, key)) != value for key, value in counts.items())):
            raise SourcePlanIncomplete('actual original model dimensions changed')
        if any((int(getattr(d, key)) != value for key, value in lowering.items())):
            raise SourcePlanIncomplete('actual original lowered dimensions changed')
        for key in ('nu', 'na', 'neq', 'nmocap', 'ntendon', 'nflex', 'nsensor', 'nhistory', 'nuserdata', 'npluginstate'):
            if int(getattr(model, key)) != 0:
                raise SourcePlanIncomplete('original optional step count remains OPEN: ' + key)
        if not _original013_only_contact_overrides(model) or not _original013_only_collision_disableflags(model) or int(model.opt.solver) == int(mujoco.mjtSolver.mjSOL_PGS) or (int(model.opt.cone) not in (int(mujoco.mjtCone.mjCONE_PYRAMIDAL), int(mujoco.mjtCone.mjCONE_ELLIPTIC))):
            raise SourcePlanIncomplete('original check/solver/cone source branch differs')
        from mujoco_metal.capacity import DENSE_ROW_THRESHOLD
        expected_dense_solver = nr <= DENSE_ROW_THRESHOLD and nv <= 32
        if bool(d.dense_path) != expected_dense_solver:
            raise SourcePlanIncomplete('original solver selection differs from lowering')
        if layout.mode != 0 or not layout.paired or layout.nr != nr or (layout.nv != nv) or (layout.nnz != nr * nv):
            raise SourcePlanIncomplete('original paired dense Jacobian source ABI differs')
        if sim._component_mass_enabled or getattr(sim, '_step1_record', None) is not None:
            raise SourcePlanIncomplete('original component/split-step source remains OPEN')
        absent = ('_rk4', '_effective_implicit', '_implicitfast', '_implicit', '_sparse_flex_implicit', '_flex_implicit', '_midpoint', '_euler_solver', '_sleep_schedule', '_fluid', '_tendons', '_spatial_tendons', '_cable', '_actuators', '_motor', '_transmissions', '_delay', '_sensors', '_raw_sensor_program', '_sensordata', '_raw_sensordata', '_flex', '_constraint_impedance', '_exact_impedance_dense_solver', '_contact', '_joint')
        if any((getattr(sim, name, None) is not None for name in absent)) or tuple(sim._native_plugins):
            raise SourcePlanIncomplete('actual original step program selection changed')
        staged_count, paired_rows, elliptic = self._sdf_route_source_terms(sim, context)
        if cc._has_source_analytic_pairs:
            raise SourcePlanIncomplete('other original rigid producer source remains uncomposed')
        allowed = {int(mujoco.mjtGeom.mjGEOM_SDF), int(mujoco.mjtGeom.mjGEOM_MESH)}
        if state._reset_shader is None or state._invalidate_bool_rows_shader is None:
            raise SourcePlanIncomplete('original native state check helper branch differs')
        ledger = vars(sim).get('_original013_ownership')
        if ledger is None or ledger._plan_source is not self or ledger._sim() is not sim:
            raise SourcePlanIncomplete('original step source ledger owner changed')
        self._owned_query_selector_callback_source_terms(sim, state)
        selected = select_constructor_owners(sim)
        if selected.unresolved_python_owners:
            raise SourcePlanIncomplete('original step has unresolved Python backing owners: ' + repr(selected.unresolved_python_owners))
        for tensor in selected.tensors:
            token, size, device = TorchBackingAdapter.observe(tensor, placeholder=True)
            row = ledger._backings.get(token)
            if device == 'mps:0' and (row is None or row['bytes'] != size or row['device'] != device or (not (row['resident'] or row['created'] or row['export'] or row['pending'] or row['borrows']))):
                raise SourcePlanIncomplete('current original backing is absent from full live ownership union: ' + repr({'selected_roots': tuple((name for name, indices in selected.root_membership if any((selected.tensors[index] is tensor for index in indices)))), 'shape': tuple(tensor.shape), 'dtype': str(tensor.dtype), 'strides': tuple(tensor.stride()), 'storage_offset': int(tensor.storage_offset()), 'full_backing_bytes': size, 'observed_device': device, 'ledger_row': None if row is None else {name: row[name] for name in ('bytes', 'device', 'resident', 'created', 'export')}, 'pending_serials': None if row is None else tuple(sorted(row['pending'])), 'borrow_count': None if row is None else len(row['borrows'])}))
        for group, terms in self._pieces:
            for term in terms.residents:
                value = state if group == 'state' else sim
                for key in term.path:
                    value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (TorchBackingAdapter.canonical_device(value.device) != 'mps:0') or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
                    raise SourcePlanIncomplete('original step source backing changed: ' + term.role)

        def valid_tensor(value, shape, dtype):
            return isinstance(value, torch.Tensor) and tuple(value.shape) == shape and (str(value.dtype) == 'torch.' + dtype) and (TorchBackingAdapter.canonical_device(value.device) == 'mps:0')
        for name, shape, dtype in (('_qpos', (b, nq), 'float32'), ('_qvel', (b, nv), 'float32'), ('_qacc', (b, nv), 'float32'), ('_time', (b,), 'float32'), ('_status', (b,), 'int32')):
            if not valid_tensor(getattr(state, name), shape, dtype):
                raise SourcePlanIncomplete('original state source layout differs: ' + name)
        stage_record = sim._forward_stages._record
        stage_rows = None if stage_record is None else stage_record.row_valid
        if stage_rows is not None and (not valid_tensor(stage_rows, (b,), 'bool') or not stage_rows.is_contiguous()):
            raise SourcePlanIncomplete('original forward record row validity layout changed')
        live_record_header_stores = 0 if stage_rows is None else 3 * 2
        known, schema = self._declare_original013_current_source_inputs(sim, state, ledger=ledger, model=model, cc=cc, counts=counts, lowering=lowering, b=b, nv=nv, nr=nr, nc=nc)
        recompute = self._owned_query_recompute_source_terms(b, nv, nr, nc)
        if recompute.unresolved:
            raise SourcePlanIncomplete('direct original assembly recompute source incomplete')
        return OperationPlan(source_seal=self.source_seal, operation='borrowed_assembly',
            creations=tuple((role, size) for role, size, layout in recompute.creation_rows),
            creation_layouts=tuple(layout for role, size, layout in recompute.creation_rows),
            additional_bytes=(recompute.source_volume_upper_bytes +
                              self._original013_finalizer_input_fault_source_terms(sim)),
            reservation_device='mps:0', completion='deferred')

    def _owned_query_source_plan(self, inputs, checked, sim, state, context):
        """Compile a complete conditional original owned-query source Plan.
    
            This private implementation is unactivated. Source/owner/shape/view
            predicates are checked before every clone. Unknown declarations reject
            before admission; actual native/fault acceptance remains independent.
            """
        collect = walk = None
        try:
            import math
            import platform
            import torch
            import torch.utils.deterministic
            import mujoco
            from mujoco_metal.operation_ownership import TorchBackingAdapter
            if set(inputs) != {'ctrl', 'force'} or any((value is not None for value in inputs.values())):
                raise SourcePlanIncomplete('original query supplied-input conversion source remains OPEN')
            if set(checked) != {'phase', 'planned', 'bookkeeping', 'component', 'stats', 'plugin_bindings'} or checked['phase'] != 'query_capture' or checked['plugin_bindings'] != ():
                raise SourcePlanIncomplete('exact original query capture/source phase required')
            flags = dict(context['selection_metadata'])
            counts, lowering = (dict(context['model_counts']), dict(context['lowering_counts']))
            if context['profile'] != 'integrated_euler_v1' or context['device'] != 'mps' or flags['batch'] != 1 or (state.batch_size != 1):
                raise SourcePlanIncomplete('original step source branch/layout not composed')
            for name in ('actuation', 'fixed_tendons', 'fluid_forces', 'sensor_query', 'euler_damping', 'component_mass', 'sparse_implicit', 'general_actuation', 'transmissions', 'spatial_tendons', 'flex', 'diag_exact', 'energy_sensors', 'cable', 'touch_grid', 'raw_sensor_replacement', 'sleep'):
                if flags[name] is not False:
                    raise SourcePlanIncomplete('uncomposed original step selection: ' + name)
            if flags['passive_forces'] is not True or flags['coupled_constraints'] is not True or context['native_registrations']:
                raise SourcePlanIncomplete('original step passive/coupled/plugin source differs')
            version = platform.mac_ver()[0].split('.')
            if not version or not version[0].isdigit() or int(version[0]) < 15:
                raise SourcePlanIncomplete('original strided MPS graph branch/address composition remains OPEN')
            if self._constructor_empty_fill_mode != (bool(torch.are_deterministic_algorithms_enabled()), bool(torch.utils.deterministic.fill_uninitialized_memory)):
                raise SourcePlanIncomplete('original deterministic allocation source selection changed')
            model, cc = (sim._mjmodel, sim._coupled_constraints)
            d, layout = (cc.descriptor, cc._jacobian_layout)
            b, nq, nv, nr, nc = (1, counts['nq'], counts['nv'], lowering['nr'], lowering['ncontacts_max'])
            empty_pair_source = (nc == 0 and lowering['npairs'] == 0 and
                    not any((cc._has_analytic_sdf_pairs, cc._has_mesh_sdf_pairs,
                             cc._has_source_analytic_pairs, cc._has_source_plane_sphere_pairs,
                             cc._has_generic_contact_pairs, cc._has_plane_convex_pairs,
                             cc._common_ccd_requested)))
            if (nq <= 1 or nv <= 1 or nr <= 0 or nc < 0 or
                    (nc == 0 and not empty_pair_source) or
                    (lowering['npairs'] <= 0 and not empty_pair_source)):
                raise SourcePlanIncomplete('original empty/singleton step helper branches remain OPEN')
            if any((int(getattr(model, key)) != value for key, value in counts.items())):
                raise SourcePlanIncomplete('actual original model dimensions changed')
            if any((int(getattr(d, key)) != value for key, value in lowering.items())):
                raise SourcePlanIncomplete('actual original lowered dimensions changed')
            for key in ('nu', 'na', 'neq', 'nmocap', 'ntendon', 'nflex', 'nsensor', 'nhistory', 'nuserdata', 'npluginstate'):
                if int(getattr(model, key)) != 0:
                    raise SourcePlanIncomplete('original optional step count remains OPEN: ' + key)
            if not _original013_only_contact_overrides(model) or not _original013_only_collision_disableflags(model) or int(model.opt.solver) == int(mujoco.mjtSolver.mjSOL_PGS) or (int(model.opt.cone) not in (int(mujoco.mjtCone.mjCONE_PYRAMIDAL), int(mujoco.mjtCone.mjCONE_ELLIPTIC))):
                raise SourcePlanIncomplete('original check/solver/cone source branch differs')
            from mujoco_metal.capacity import DENSE_ROW_THRESHOLD
            expected_dense_solver = nr <= DENSE_ROW_THRESHOLD and nv <= 32
            if bool(d.dense_path) != expected_dense_solver:
                raise SourcePlanIncomplete('original solver selection differs from lowering')
            if layout.mode != 0 or not layout.paired or layout.nr != nr or (layout.nv != nv) or (layout.nnz != nr * nv):
                raise SourcePlanIncomplete('original paired dense Jacobian source ABI differs')
            if sim._component_mass_enabled or getattr(sim, '_step1_record', None) is not None:
                raise SourcePlanIncomplete('original component/split-step source remains OPEN')
            absent = ('_rk4', '_effective_implicit', '_implicitfast', '_implicit', '_sparse_flex_implicit', '_flex_implicit', '_midpoint', '_euler_solver', '_sleep_schedule', '_fluid', '_tendons', '_spatial_tendons', '_cable', '_actuators', '_motor', '_transmissions', '_delay', '_sensors', '_raw_sensor_program', '_sensordata', '_raw_sensordata', '_flex', '_constraint_impedance', '_exact_impedance_dense_solver', '_contact', '_joint')
            if any((getattr(sim, name, None) is not None for name in absent)) or tuple(sim._native_plugins):
                raise SourcePlanIncomplete('actual original step program selection changed')
            staged_count, paired_rows, elliptic = self._sdf_route_source_terms(sim, context)
            if cc._common_ccd_requested or cc._has_source_analytic_pairs:
                raise SourcePlanIncomplete('other original rigid producer source remains uncomposed')
            allowed = {int(mujoco.mjtGeom.mjGEOM_SDF), int(mujoco.mjtGeom.mjGEOM_MESH)}
            if state._reset_shader is None or state._invalidate_bool_rows_shader is None:
                raise SourcePlanIncomplete('original native state check helper branch differs')
            ledger = vars(sim).get('_original013_ownership')
            if ledger is None or ledger._plan_source is not self or ledger._sim() is not sim:
                raise SourcePlanIncomplete('original step source ledger owner changed')
            self._owned_query_selector_callback_source_terms(sim, state)
            selected = select_constructor_owners(sim)
            if selected.unresolved_python_owners:
                raise SourcePlanIncomplete('original step has unresolved Python backing owners: ' + repr(selected.unresolved_python_owners))
            for tensor in selected.tensors:
                token, size, device = TorchBackingAdapter.observe(tensor, placeholder=True)
                row = ledger._backings.get(token)
                if device == 'mps:0' and (row is None or row['bytes'] != size or row['device'] != device or (not (row['resident'] or row['created'] or row['export'] or row['pending'] or row['borrows']))):
                    raise SourcePlanIncomplete('current original backing is absent from full live ownership union: ' + repr({'selected_roots': tuple((name for name, indices in selected.root_membership if any((selected.tensors[index] is tensor for index in indices)))), 'shape': tuple(tensor.shape), 'dtype': str(tensor.dtype), 'strides': tuple(tensor.stride()), 'storage_offset': int(tensor.storage_offset()), 'full_backing_bytes': size, 'observed_device': device, 'ledger_row': None if row is None else {name: row[name] for name in ('bytes', 'device', 'resident', 'created', 'export')}, 'pending_serials': None if row is None else tuple(sorted(row['pending'])), 'borrow_count': None if row is None else len(row['borrows'])}))
            for group, terms in self._pieces:
                for term in terms.residents:
                    value = state if group == 'state' else sim
                    for key in term.path:
                        value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
                    if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (TorchBackingAdapter.canonical_device(value.device) != 'mps:0') or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
                        raise SourcePlanIncomplete('original step source backing changed: ' + term.role)

            def valid_tensor(value, shape, dtype):
                return isinstance(value, torch.Tensor) and tuple(value.shape) == shape and (str(value.dtype) == 'torch.' + dtype) and (TorchBackingAdapter.canonical_device(value.device) == 'mps:0')
            for name, shape, dtype in (('_qpos', (b, nq), 'float32'), ('_qvel', (b, nv), 'float32'), ('_qacc', (b, nv), 'float32'), ('_time', (b,), 'float32'), ('_status', (b,), 'int32')):
                if not valid_tensor(getattr(state, name), shape, dtype):
                    raise SourcePlanIncomplete('original state source layout differs: ' + name)
            stage_record = sim._forward_stages._record
            stage_rows = None if stage_record is None else stage_record.row_valid
            if stage_rows is not None and (not valid_tensor(stage_rows, (b,), 'bool') or not stage_rows.is_contiguous()):
                raise SourcePlanIncomplete('original forward record row validity layout changed')
            live_record_header_stores = 0 if stage_rows is None else 3 * 2
            known, schema = self._declare_original013_current_source_inputs(sim, state, ledger=ledger, model=model, cc=cc, counts=counts, lowering=lowering, b=b, nv=nv, nr=nr, nc=nc)
            from dataclasses import fields, is_dataclass
            import numpy as np
            from mujoco_metal.native_api import _contains_device_tensor
            source_roots = ('_smooth', '_passive', '_fluid', '_tendons', '_spatial_tendons', '_flex', '_coupled_constraints', '_component_solver', '_forward_stages', '_solver', '_implicit', '_implicitfast', '_effective_implicit', '_velocity_derivative_values', '_flex_implicit', '_sparse_flex_implicit', '_actuators', '_transmissions', '_motor', '_sensors', '_raw_sensor_program', '_state', '_sleep_schedule', '_contact', '_joint_constraints', '_touch_grid', '_cable', '_history_program', '_delay')
            bookkeeping_names = ('_spatial_kin', '_spatial_cache_key', '_forward_position_epoch', '_accepted_step', '_last_actuation_kin', '_last_coupled', '_last_coupled_generation', '_last_coupled_qacc_version', '_last_sensor_qacc', '_last_sensor_qacc_low', '_last_sensor_qacc_generation', '_last_sensor_qacc_version', '_assembled_system_valid', '_step1_record', '_last_native_actuator_outputs')
            scratch_names = ('_component_solve_rhs', '_component_world_status', '_component_solution_vector', '_component_solution_low_vector', '_forward_position_buffers', '_component_tendon_J', '_component_damping_deriv', '_rhs', '_rhs_low', '_act_dot', '_integration_qacc_low', '_actuator_velocity_derivative', '_sensordata', '_act_vel', '_sen_act_force', '_sen_qfrc_act', '_raw_sensordata', '_energy', '_energy_stage', '_energy_position_dims', '_energy_computed', '_sensor_plugin_status', '_legacy_canonical_rows', '_legacy_constraint_rhs', '_control', '_applied_force', '_body_wrench', '_native_actuator_force', '_native_actuator_qfrc')
            programs, seen_programs = ([], set())

            def collect(program):
                if program is None or id(program) in seen_programs or (not hasattr(program, '__dict__')):
                    return
                seen_programs.add(id(program))
                programs.append(program)
                for name, value in vars(program).items():
                    if name != '_owner' and type(value).__module__.startswith('mujoco_metal.'):
                        collect(value)
            for name in source_roots:
                collect(getattr(sim, name, None))
            planned = checked['planned']
            if type(planned) is not list or len(planned) != len(programs):
                raise SourcePlanIncomplete('original query selected program sequence differs')
            for program, item in zip(programs, planned):
                if type(item) is not tuple or len(item) != 3 or item[0] is not program:
                    raise SourcePlanIncomplete('original query program identity/order differs')
            source_nodes, source_tensors = ({}, [])
            clone_rows, unknown = ([], [])
            host_array_bytes = 0

            def walk(node, value, path):
                nonlocal host_array_bytes
                previous_node = source_nodes.get(id(value))
                if previous_node is not None:
                    if previous_node is not node:
                        raise SourcePlanIncomplete('original query node alias memo differs')
                    return
                if type(node) is not tuple or len(node) != 3 or node[1] is not value:
                    raise SourcePlanIncomplete('original query capture node/value binding differs')
                source_nodes[id(value)] = node
                kind, original, children = node
                expected_kind = 'tensor' if isinstance(value, torch.Tensor) else 'array' if isinstance(value, np.ndarray) and value.flags.writeable else 'dict' if isinstance(value, dict) else 'sequence' if isinstance(value, (list, tuple)) else 'record' if is_dataclass(value) and (not isinstance(value, type)) else 'leaf'
                if kind != expected_kind:
                    raise SourcePlanIncomplete('original query node kind differs')
                if kind == 'tensor':
                    source_tensors.append(value)
                    source = known.get(id(value))
                    if source is None or source[0] is not value:
                        unknown.append(path + ': Tensor has no independent constructor/cache/history declaration')
                        return
                    _, shape, dtype, label, gather = source
                    count = math.prod(shape)
                    if count > (1 << 31) - 1:
                        raise SourcePlanIncomplete('original query clone exceeds int32')
                    size = count * {'float32': 4, 'int32': 4, 'int64': 8, 'bool': 1, 'uint8': 1}[dtype]
                    clone_rows.append(('rollback_tensor', size, (shape, dtype, 'mps:0'), gather, label))
                elif kind == 'array':
                    host_array_bytes += int(value.nbytes)
                    unknown.append(path + ': HOST array source copy/lifetime declaration remains OPEN')
                elif kind == 'dict':
                    if type(children) is not dict or len(children) != len(value):
                        raise SourcePlanIncomplete('original query dictionary source differs')
                    for (name, child), (source_name, source_value) in zip(children.items(), value.items()):
                        if name is not source_name:
                            raise SourcePlanIncomplete('original query dictionary key identity/order differs')
                        walk(child, source_value, path + '.' + str(name))
                elif kind == 'sequence':
                    if type(children) is not list or len(children) != len(value):
                        raise SourcePlanIncomplete('original query sequence source differs')
                    for index, (child, source_value) in enumerate(zip(children, value)):
                        walk(child, source_value, path + '.' + str(index))
                elif kind == 'record':
                    declared_fields = tuple(fields(value))
                    if type(children) is not dict or len(children) != len(declared_fields):
                        raise SourcePlanIncomplete('original query record source differs')
                    for (name, child), field in zip(children.items(), declared_fields):
                        if name is not field.name:
                            raise SourcePlanIncomplete('original query record field identity/order differs')
                        walk(child, getattr(value, name), path + '.' + name)
                elif children is not None:
                    raise SourcePlanIncomplete('original query leaf has unexpected child state')
            for index, (program, attributes, storage) in enumerate(planned):
                current = vars(program)
                if type(attributes) is not dict or type(storage) is not dict or tuple(attributes) != tuple(current) or any((value is not current[name] for name, value in attributes.items())):
                    raise SourcePlanIncomplete('original query selected owner before-image changed')
                expected_names = tuple((name for name, value in attributes.items() if _contains_device_tensor(value)))
                if tuple(storage) != expected_names:
                    raise SourcePlanIncomplete('original query selected attribute sequence differs')
                for name, node in storage.items():
                    walk(node, attributes[name], 'program.' + str(index) + '.' + name)
            expected_bookkeeping = tuple((name for name in bookkeeping_names if hasattr(sim, name)))
            bookkeeping = checked['bookkeeping']
            if type(bookkeeping) is not dict or tuple(bookkeeping) != expected_bookkeeping:
                raise SourcePlanIncomplete('original query bookkeeping selection differs')
            for name, node in bookkeeping.items():
                walk(node, getattr(sim, name), 'bookkeeping.' + name)
            scratch_names += tuple((name for name in vars(sim) if name.startswith(('_forward_stage_', '_sleep_')) and isinstance(getattr(sim, name), torch.Tensor)))
            expected_scratch = tuple(dict.fromkeys((name for name in scratch_names if hasattr(sim, name))))
            component = checked['component']
            if type(component) is not dict or tuple(component) != expected_scratch:
                raise SourcePlanIncomplete('original query scratch selection differs')
            for name, node in component.items():
                walk(node, getattr(sim, name), 'component.' + name)
            if unknown:
                raise SourcePlanIncomplete('query has unresolved source inputs: ' + '; '.join(unknown))
            stats = checked['stats']
            if type(stats) is not dict or set(stats) != {'tensor_objects', 'mps_clone_bytes', 'HOST_array_bytes'} or type(stats['tensor_objects']) is not list or (len(stats['tensor_objects']) != len(source_tensors)) or any((a is not b for a, b in zip(stats['tensor_objects'], source_tensors))):
                raise SourcePlanIncomplete('original query capture statistics/source identities differ')
            if type(stats['mps_clone_bytes']) is not int or stats['mps_clone_bytes'] != sum((row[1] for row in clone_rows)) or type(stats['HOST_array_bytes']) is not int or (stats['HOST_array_bytes'] != host_array_bytes):
                raise SourcePlanIncomplete('query statistics disagree with independent source declarations')
            recompute = self._owned_query_recompute_source_terms(b, nv, nr, nc)
            widths = {'float32': 4, 'int32': 4, 'int64': 8, 'bool': 1}
            output_rows = tuple((('owned_export_tensor_result', math.prod(shape) * widths[dtype], (shape, dtype, 'mps:0'), name) for name, shape, dtype, _, _ in schema))
            terms = QueryCaptureSourceTerms(tuple(clone_rows), sum((row[1] for row in clone_rows)), sum((row[3] for row in clone_rows)), host_array_bytes, recompute, output_rows, sum((gather for _, _, _, _, gather in schema)), tuple(unknown) + recompute.unresolved)
            if terms.unresolved:
                raise SourcePlanIncomplete('complete query source has unresolved terms: ' + '; '.join(terms.unresolved))
            for _, _, (shape, _, _), _ in output_rows:
                if math.prod(shape) > (1 << 31) - 1:
                    raise SourcePlanIncomplete('original query owned output exceeds int32')
            from mujoco_metal.operation_ownership import OperationPlan
            child = OperationPlan(source_seal=self.source_seal, operation='borrowed_assembly', creations=tuple(((role, size) for role, size, _ in recompute.creation_rows)), creation_layouts=tuple((layout for _, _, layout in recompute.creation_rows)), additional_bytes=recompute.source_volume_upper_bytes, reservation_device='mps:0', completion='deferred')
            creations = tuple(((role, size) for role, size, _, _, _ in terms.clone_rows)) + tuple(((role, size) for role, size, _, _ in output_rows))
            layouts = tuple((layout for _, _, layout, _, _ in terms.clone_rows)) + tuple((layout for _, _, layout, _ in output_rows))
            complete = terms.mps_clone_bytes + 2 * terms.copy_operand_upper_bytes + recompute.source_volume_upper_bytes + sum((size for _, size, _, _ in output_rows)) + terms.output_copy_operand_upper_bytes
            return OperationPlan(source_seal=self.source_seal, operation='owned_query', creations=creations, creation_layouts=layouts, additional_bytes=complete, reservation_device='mps:0', children=((recompute.parent_edge, (child,)),), completion='query_final_sync', transfers=(('query_owned_output', 'export'),))
        finally:
            collect = None
            walk = None

    def _owned_query_recompute_source_terms(self, b, nv, nr, nc):
        """Whole original selected recomputation recipe, not an eligible Plan.

        Every term belongs to the unchanged positive dense paired MeshSDF route
        already required by the capture source method. Counts below describe
        source output/operand volume, not a native allocation peak. Outstanding
        transitive/control proofs stay explicit before Plan issuance.
        """
        for name, value in (('batch', b), ('nv', nv), ('nr', nr)):
            _count(name, value, 1)
        _count('contacts', nc, 0)
        sim = self.owner_ref()
        if sim is None:
            raise SourcePlanIncomplete('original query recomputation owner expired')
        for fk in (sim._smooth._fk, sim._passive._fk):
            if fk._workspace['batch_size'] != b:
                raise SourcePlanIncomplete('original query FK reprepare source remains OPEN')
        if sim._smooth._workspace['batch_size'] != b:
            raise SourcePlanIncomplete('original query smooth batch source changed')
        cc = sim._coupled_constraints
        d = cc.descriptor
        paired_contact_rows = bool(d.npairs > 0 and nc > 0 and (getattr(cc, '_has_analytic_sdf_pairs', False) or getattr(cc, '_common_ccd_hfield_mesh_requested', False) or getattr(cc, '_has_source_analytic_pairs', False) or getattr(cc, '_has_source_plane_sphere_pairs', False)))
        retained_synchronizations = 3 + int(paired_contact_rows)
        passive_cold = self._passive_lazy_source_cold(sim, b, nv)
        staged_count,paired_rows,elliptic=self._sdf_route_source_terms(sim,dict(self._constructor_source_context))
        creation_rows = (('coupled.return.W_regularized', 4 * b * nr * nr, ((b, nr, nr), 'float32', 'mps:0')), ('coupled.return.J', 4 * b * nr * nv, ((b, nr, nv), 'float32', 'mps:0')), ('coupled.return.contact_wrench', 24 * b * nc, ((b, nc, 6), 'float32', 'mps:0')), ('query.assembly.pose_status', 4 * b, ((b,), 'int32', 'mps:0')))
        creation_rows=tuple(row for row in creation_rows if not ((elliptic or nc == 0) and row[0]=='coupled.return.contact_wrench'))+tuple(('sdf.stage.control',20,((5,),'int32','mps:0')) for _ in range(staged_count))
        if passive_cold:
            creation_rows = (('passive.lazy._force', 4 * b * nv, ((b, nv), 'float32', 'mps:0')), ('passive.lazy._damping_derivative', 4 * b * nv, ((b, nv), 'float32', 'mps:0'))) + creation_rows
        data_terms = (('W_regularized plus diag_embed', 8 * b * nr * nr), ('dense materialization unused zero plus stack', 8 * b * nr * nv), ('source cone wrench arithmetic and stack', (0 if elliptic else 64) * b * nc), ('slot flag contiguous copy', 4 * b * nc), ('original local negative bias HIGH and LOW', 8 * b * nv), ('pose status predicate and selected output', 5 * b))
        data_terms+= (('original staged SDF control tensors',20*staged_count),)
        if passive_cold:
            data_terms = (('original cold passive lazy outputs', 8 * b * nv),) + data_terms
        control_terms = (('paired mass and smooth indexed Int32 stores', 6 * 8), ('retained pose source indexed Int32 stores', retained_synchronizations * 8), ('candidate packed status scalar assignment', 4 * b), ('normal coupled masks and awake fills', 3 * 4), ('normal pair compaction dimensions and two maps', 3 * 4 if nc > 0 else 0), ('unmasked passive selectors', 2 * 4), ('pose status scalar comparison operand', 8), ('source cone strided wrench binary controls rank at most two', 0 if elliptic or nc == 0 else 10 * (4 * 8 * 2 + 4 * 4)), ('diagonal scatter control', 20), ('slot flag gather control', 20 if nc > 0 else 0))
        control_terms+=(('original paired contact velocity copy controls',48*int(paired_rows)),)
        # generate_candidates: one unmasked int32 out_status.fill_(0).
        # The second pair compaction copies its mask into resident dims and
        # launches clear/scan/scatter kernels on resident maps: no new Tensor.
        control_terms+=(('original PlaneSDF status clear scalar',4*int(cc._has_plane_convex_pairs)),)
        return QueryRecomputeSourceTerms('owned_query.assembled_system', creation_rows, data_terms, control_terms, sum((value for _, value in data_terms + control_terms)), ())

    def _sdf_route_source_terms(self, sim, context):
        import mujoco
        cc=sim._coupled_constraints
        pieces=[terms for group,terms in self._pieces if group=='coupled']
        if len(pieces)!=1:raise SourcePlanIncomplete('SDF route constructor source missing')
        meta=dict(pieces[0].source_metadata);seeds,tile,iterations,pairs=meta['sdf_pipeline_source']
        if seeds<0 or tile<=0 or (iterations<0 and not (iterations == -1 and not pairs)) or (cc._sdf_seed_count,cc._sdf_seed_tile,cc._sdf_max_iterations)!=(seeds,tile,iterations):raise SourcePlanIncomplete('SDF pipeline source inputs changed')
        actual=tuple((int(sim._mjmodel.geom_type[int(a)]),int(sim._mjmodel.geom_type[int(c)])) for a,c in zip(cc.descriptor.geom1,cc.descriptor.geom2))
        if actual!=pairs:raise SourcePlanIncomplete('SDF route original geometry kinds changed')
        if any(not ((8 in pair and all(kind in (0,2,3,4,5,6,7,8) for kind in pair)) or set(pair)=={0,2} or set(pair)=={1,8}) for pair in pairs):raise SourcePlanIncomplete('other original rigid route source remains uncomposed')
        if any(set(pair)=={1,8} and int(cc.descriptor.pair_max_contacts[index])!=0
               for index,pair in enumerate(pairs)):
            raise SourcePlanIncomplete('unsupported HFieldSDF runtime boundary has physical contact slots')
        # PlaneSDF uses the unchanged PlaneConvex producer and a second
        # masked pair compaction. No staged SDF search is selected by (0,8).
        plane=any(set(pair)=={0,8} for pair in pairs)
        if (bool(cc._has_plane_convex_pairs)!=plane or
                bool(cc._common_ccd_requested)!=plane or
                cc._common_ccd_hfield_mesh_requested or cc._common_ccd_rigid_requested or
                (cc._contact_plane_convex_producer is not None)!=plane):
            raise SourcePlanIncomplete('original PlaneSDF/common producer source differs')
        analytic=any(8 in pair and min(pair)>=2 and 7 not in pair for pair in pairs)
        mesh=any(set(pair)=={7,8} for pair in pairs);plane_sphere=any(set(pair)=={0,2} for pair in pairs)
        if (bool(cc._has_analytic_sdf_pairs),bool(cc._has_mesh_sdf_pairs),bool(cc._has_source_plane_sphere_pairs))!=(analytic,mesh,plane_sphere) or (cc._contact_sdf_seed_init is not None)!=analytic:raise SourcePlanIncomplete('SDF route original producer binding differs')
        stages=(1 if seeds==0 else ((seeds+tile-1)//tile)*(iterations+2)) if analytic and cc.descriptor.ncontacts_max > 0 else 0
        paired=bool(cc.descriptor.npairs>0 and cc.descriptor.ncontacts_max>0 and (analytic or plane_sphere))
        cone=int(cc.descriptor.cone_type)
        if cone not in (int(mujoco.mjtCone.mjCONE_PYRAMIDAL),int(mujoco.mjtCone.mjCONE_ELLIPTIC)):raise SourcePlanIncomplete('original cone source unsupported')
        return stages,paired,cone==int(mujoco.mjtCone.mjCONE_ELLIPTIC)

    def _held_input_source_terms(self, sim, inputs, context, *, operation):
        """Original supplied-input uploads/copies, before any held mutation.

        Shapes and upload bytes come from compiled model/batch declarations.
        Existing external MPS backings join the borrowed union in full, not
        merely their logical view. Exact float32 HOST arrays preserve the
        original conversion/copy path. Other HOST conversion forms remain
        explicit gaps rather than approving a size inferred from a receiver.
        """
        import math
        import numpy as np
        import torch
        from .operation_ownership import Operation, TorchBackingAdapter
        b = _count('held input batch', dict(context['selection_metadata'])['batch'], 1)
        direct = dict(self._pieces)['direct']
        schemas = (('wrench', '_body_wrench'), ('ctrl', '_control'), ('force', '_applied_force'))
        rows, borrowed = [], []
        for name, target in schemas:
            value = inputs.get(name)
            if value is None:
                continue
            terms = [term for term in direct.residents if term.path == (target,)]
            if len(terms) != 1 or terms[0].dtype != 'float32':
                raise SourcePlanIncomplete('held target lacks its independent original constructor declaration: ' + name)
            shape = terms[0].shape
            if not shape or shape[0] != b:
                raise SourcePlanIncomplete('held target source batch differs')
            elements = math.prod(shape)
            if elements > TorchBackingAdapter.I32:
                raise SourcePlanIncomplete('original held input exceeds individual int32 domain')
            output = getattr(sim, target)
            if (type(output) is not torch.Tensor or tuple(output.shape) != shape or
                    output.dtype is not torch.float32 or not output.is_contiguous() or
                    TorchBackingAdapter.canonical_device(output.device) != 'mps:0'):
                raise SourcePlanIncomplete('original held target/source selection differs: ' + name)
            if type(value) is torch.Tensor:
                if (tuple(value.shape) != shape or value.dtype is not torch.float32 or
                        TorchBackingAdapter.canonical_device(value.device) != 'mps:0' or
                        not value.is_contiguous() or value.is_conj() or value.is_neg()):
                    raise SourcePlanIncomplete('original MPS held-input source requires composition: ' + name)
                # Metadata-only validation includes offset/endpoints and the
                # complete storage extent. No finite/data read or wait occurs.
                TorchBackingAdapter.observe(value, placeholder=True)
                borrowed.append(value)
            elif (type(value) is np.ndarray and tuple(value.shape) == shape and
                  value.dtype == np.dtype('float32') and value.flags.c_contiguous):
                # This is the original HOST validation predicate, before all
                # held mutations. Values are neither transformed nor supplied
                # by this source diagnostic. The original body still performs
                # its original validation and upload, with unchanged operands.
                if not np.all(np.isfinite(value)):
                    label = {'force': 'qfrc_applied', 'wrench': 'xfrc_applied', 'ctrl': 'ctrl'}[name]
                    raise ValueError(label + (' must be finite float32' if name == 'wrench'
                                             else ' must be finite and representable as float32'))
                if terms[0].payload_bytes != 4 * elements:
                    raise SourcePlanIncomplete('held upload differs from declared source payload')
                rows.append(('held_input_upload_tensor_result', terms[0].payload_bytes,
                             (shape, 'float32', 'mps:0')))
            else:
                raise SourcePlanIncomplete('original held HOST conversion form requires composition: ' + name)
        if borrowed:
            ledger = sim._original013_ownership
            scope = ledger._authority_get('original013_current_authority')
            if (type(scope) is not Operation or not scope._active or scope.name != operation or
                    scope.parent is not None or scope._plan is not None or
                    scope.inputs is not inputs or ledger._plan_source is not self or ledger._sim() is not sim):
                raise SourcePlanIncomplete('MPS held input has no exact pre-admission source owner')
            scope._assert_current_authority()
            for value in borrowed:
                scope.borrow(value)
        return tuple(rows)

    def _step_source_plan(self, inputs, checked, sim, state, context):
        """Selected original Euler step source contract, not native acceptance.

        Entry identity checks precede this operation-specific validation.
        Constructor-wide future-work notes remain recorded in the context.
        Source qualification and a producing guard precede native execution.
        """
        import math
        import platform
        import torch
        import torch.utils.deterministic
        import mujoco
        from mujoco_metal.operation_ownership import OperationPlan, TorchBackingAdapter
        if set(checked) != {'phase'} or checked['phase'] != 'step_before_held_inputs' or set(inputs) != {'steps', 'ctrl', 'force', 'wrench'}:
            raise SourcePlanIncomplete('exact original step phase/inputs required')
        steps = _count('steps', inputs['steps'], 1)
        flags = dict(context['selection_metadata'])
        counts, lowering = (dict(context['model_counts']), dict(context['lowering_counts']))
        b = _count('batch', flags['batch'], 1)
        if context['profile'] != 'integrated_euler_v1' or context['device'] != 'mps' or state.batch_size != b or b > sim._coupled_constraints.limits.max_batch:
            raise SourcePlanIncomplete('original step source branch/layout not composed')
        for name in ('actuation', 'fixed_tendons', 'fluid_forces', 'sensor_query', 'euler_damping', 'component_mass', 'sparse_implicit', 'general_actuation', 'transmissions', 'spatial_tendons', 'flex', 'diag_exact', 'energy_sensors', 'cable', 'touch_grid', 'raw_sensor_replacement', 'sleep'):
            if flags[name] is not False:
                raise SourcePlanIncomplete('uncomposed original step selection: ' + name)
        if flags['passive_forces'] is not True or flags['coupled_constraints'] is not True or context['native_registrations']:
            raise SourcePlanIncomplete('original step passive/coupled/plugin source differs')
        version = platform.mac_ver()[0].split('.')
        if not version or not version[0].isdigit() or int(version[0]) < 15:
            raise SourcePlanIncomplete('original strided MPS graph branch/address composition remains OPEN')
        if self._constructor_empty_fill_mode != (bool(torch.are_deterministic_algorithms_enabled()), bool(torch.utils.deterministic.fill_uninitialized_memory)):
            raise SourcePlanIncomplete('original deterministic allocation source selection changed')
        model, cc = (sim._mjmodel, sim._coupled_constraints)
        d, layout = (cc.descriptor, cc._jacobian_layout)
        if cc.batch_size != b:
            raise SourcePlanIncomplete('original batched step coupled source differs')
        b, nq, nv, nr, nc = (b, counts['nq'], counts['nv'], lowering['nr'], lowering['ncontacts_max'])
        unsupported_hfield_sdf = (nc == 0 and lowering['npairs'] > 0 and
                all({int(d.geom_type[int(a)]), int(d.geom_type[int(c)])} == {1, 8}
                    for a, c in zip(d.geom1, d.geom2)) and
                all(int(value) == 0 for value in d.pair_max_contacts) and
                not any((cc._has_analytic_sdf_pairs, cc._has_mesh_sdf_pairs,
                         cc._has_source_analytic_pairs, cc._has_source_plane_sphere_pairs,
                         cc._has_generic_contact_pairs, cc._has_plane_convex_pairs,
                         cc._common_ccd_requested)))
        empty_pair_source = (nc == 0 and lowering['npairs'] == 0 and
                not any((cc._has_analytic_sdf_pairs, cc._has_mesh_sdf_pairs,
                         cc._has_source_analytic_pairs, cc._has_source_plane_sphere_pairs,
                         cc._has_generic_contact_pairs, cc._has_plane_convex_pairs,
                         cc._common_ccd_requested)))
        if (nq <= 1 or nv <= 1 or nr <= 0 or nc < 0 or
                (nc == 0 and not (unsupported_hfield_sdf or empty_pair_source)) or
                (lowering['npairs'] <= 0 and not empty_pair_source)):
            raise SourcePlanIncomplete('original empty/singleton step helper branches remain OPEN')
        if any((int(getattr(model, key)) != value for key, value in counts.items())):
            raise SourcePlanIncomplete('actual original model dimensions changed')
        if any((int(getattr(d, key)) != value for key, value in lowering.items())):
            raise SourcePlanIncomplete('actual original lowered dimensions changed')
        for key in ('nu', 'na', 'neq', 'nmocap', 'ntendon', 'nflex', 'nsensor', 'nhistory', 'nuserdata', 'npluginstate'):
            if int(getattr(model, key)) != 0:
                raise SourcePlanIncomplete('original optional step count remains OPEN: ' + key)
        if not _original013_only_contact_overrides(model) or not _original013_only_collision_disableflags(model) or int(model.opt.solver) == int(mujoco.mjtSolver.mjSOL_PGS) or (int(model.opt.cone) not in (int(mujoco.mjtCone.mjCONE_PYRAMIDAL), int(mujoco.mjtCone.mjCONE_ELLIPTIC))):
            raise SourcePlanIncomplete('original check/solver/cone source branch differs')
        from mujoco_metal.capacity import DENSE_ROW_THRESHOLD
        expected_dense_solver = nr <= DENSE_ROW_THRESHOLD and nv <= 32
        if bool(d.dense_path) != expected_dense_solver:
            raise SourcePlanIncomplete('original solver selection differs from lowering')
        if layout.mode != 0 or not layout.paired or layout.nr != nr or (layout.nv != nv) or (layout.nnz != nr * nv):
            raise SourcePlanIncomplete('original paired dense Jacobian source ABI differs')
        if sim._component_mass_enabled or getattr(sim, '_step1_record', None) is not None:
            raise SourcePlanIncomplete('original component/split-step source remains OPEN')
        absent = ('_rk4', '_effective_implicit', '_implicitfast', '_implicit', '_sparse_flex_implicit', '_flex_implicit', '_midpoint', '_euler_solver', '_sleep_schedule', '_fluid', '_tendons', '_spatial_tendons', '_cable', '_actuators', '_motor', '_transmissions', '_delay', '_sensors', '_raw_sensor_program', '_sensordata', '_raw_sensordata', '_flex', '_constraint_impedance', '_exact_impedance_dense_solver', '_contact', '_joint')
        if any((getattr(sim, name, None) is not None for name in absent)) or tuple(sim._native_plugins):
            raise SourcePlanIncomplete('actual original step program selection changed')
        staged_count, paired_rows, elliptic = self._sdf_route_source_terms(sim, context)
        if cc._has_source_analytic_pairs:
            raise SourcePlanIncomplete('other original rigid producer source remains uncomposed')
        allowed = {int(mujoco.mjtGeom.mjGEOM_SDF), int(mujoco.mjtGeom.mjGEOM_MESH)}
        if state._reset_shader is None or state._invalidate_bool_rows_shader is None:
            raise SourcePlanIncomplete('original native state check helper branch differs')
        ledger = vars(sim).get('_original013_ownership')
        if ledger is None or ledger._plan_source is not self or ledger._sim() is not sim:
            raise SourcePlanIncomplete('original step source ledger owner changed')
        selected = select_constructor_owners(sim)
        if selected.unresolved_python_owners:
            raise SourcePlanIncomplete('original step has unresolved Python backing owners: ' + repr(selected.unresolved_python_owners))
        for tensor in selected.tensors:
            token, size, device = TorchBackingAdapter.observe(tensor, placeholder=True)
            row = ledger._backings.get(token)
            if device == 'mps:0' and (row is None or row['bytes'] != size or row['device'] != device or (not (row['resident'] or row['created'] or row['export'] or row['pending'] or row['borrows']))):
                raise SourcePlanIncomplete('current original backing is absent from full live ownership union: ' + repr({'selected_roots': tuple((name for name, indices in selected.root_membership if any((selected.tensors[index] is tensor for index in indices)))), 'shape': tuple(tensor.shape), 'dtype': str(tensor.dtype), 'strides': tuple(tensor.stride()), 'storage_offset': int(tensor.storage_offset()), 'full_backing_bytes': size, 'observed_device': device, 'ledger_row': None if row is None else {name: row[name] for name in ('bytes', 'device', 'resident', 'created', 'export')}, 'pending_serials': None if row is None else tuple(sorted(row['pending'])), 'borrow_count': None if row is None else len(row['borrows'])}))
        for group, terms in self._pieces:
            for term in terms.residents:
                value = state if group == 'state' else sim
                for key in term.path:
                    value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (TorchBackingAdapter.canonical_device(value.device) != 'mps:0') or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
                    raise SourcePlanIncomplete('original step source backing changed: ' + term.role)

        def valid_tensor(value, shape, dtype):
            return isinstance(value, torch.Tensor) and tuple(value.shape) == shape and (str(value.dtype) == 'torch.' + dtype) and (TorchBackingAdapter.canonical_device(value.device) == 'mps:0')
        for name, shape, dtype in (('_qpos', (b, nq), 'float32'), ('_qvel', (b, nv), 'float32'), ('_qacc', (b, nv), 'float32'), ('_time', (b,), 'float32'), ('_status', (b,), 'int32')):
            if not valid_tensor(getattr(state, name), shape, dtype):
                raise SourcePlanIncomplete('original state source layout differs: ' + name)
        stage_record = sim._forward_stages._record
        stage_rows = None if stage_record is None else stage_record.row_valid
        if stage_rows is not None and (not valid_tensor(stage_rows, (b,), 'bool') or not stage_rows.is_contiguous()):
            raise SourcePlanIncomplete('original forward record row validity layout changed')
        live_record_header_stores = 0 if stage_rows is None else 3 * 2
        passive_cold = self._passive_lazy_source_cold(sim, b, nv)

        def payload(shape, dtype):
            n = math.prod(shape)
            if any((type(x) is not int or x < 0 for x in shape)) or n > (1 << 31) - 1:
                raise SourcePlanIncomplete('individual original step source extent exceeds int32')
            return n * {'bool': 1, 'int32': 4, 'float32': 4, 'int64': 8}[dtype]

        def slot(rows, role, shape, dtype='float32'):
            rows.append((role, payload(shape, dtype), (shape, dtype, 'mps:0')))
        trees, bodies = (int(cc._solver_island_ntree), int(cc._solver_island_nbody))
        if bodies != counts['nbody'] or trees != int(model.ntree):
            raise SourcePlanIncomplete('original solver island metadata differs')
        schema = _original013_query_field_schema(b, nv, nr, nc, bodies, trees, lowering['nr_joint'], cone_type=int(d.cone_type))
        previous = sim._accepted_step
        metadata_layouts = {'accepted_mask': ((b,), 'bool'), 'status': ((b,), 'int32'), 'acceleration': ((b, nv), 'float32'), 'input_time': ((b,), 'float32'), 'generation': ((), 'int64'), 'input_generation': ((), 'int64')}
        if previous is not None:
            if type(previous) is not dict or set(previous) != {'system', *metadata_layouts}:
                raise SourcePlanIncomplete('original accepted record metadata shape differs')
            for key, (shape, dtype) in metadata_layouts.items():
                if not valid_tensor(previous[key], shape, dtype):
                    raise SourcePlanIncomplete('original accepted record Tensor metadata differs: ' + key)
            if previous['system'] is not None and type(previous['system']) is not dict:
                raise SourcePlanIncomplete('original accepted system container remains OPEN')
        children = []
        old_system = None if previous is None else previous['system']
        for iteration in range(steps):
            slots, child_extra = ([], 0)
            slot(slots, 'history_tensor_result_may_alias', (b,), 'bool')
            for name, shape, dtype, role, gather in schema:
                old_value = None if old_system is None else old_system.get(name)
                reinitialize = iteration == 0 and (old_value is None or not isinstance(old_value, torch.Tensor) or tuple(old_value.shape) != shape or (str(old_value.dtype) != 'torch.' + dtype))
                if iteration == 0 and (not reinitialize) and (role == 'world'):
                    if TorchBackingAdapter.canonical_device(old_value.device) != 'mps:0' or not old_value.is_contiguous():
                        raise SourcePlanIncomplete('original retained world history output device/layout source remains OPEN')
                if reinitialize:
                    slot(slots, 'history_tensor_result_may_alias', shape, dtype)
                    child_extra += gather
                    if role == 'world':
                        slot(slots, 'history_tensor_result_may_alias', shape, dtype)
            cold = previous is None and iteration == 0
            if cold:
                for shape, dtype in [((b,), 'bool'), ((b,), 'int32'), ((b, nv), 'float32'), ((b,), 'float32'), ((), 'int64'), ((), 'int64')]:
                    slot(slots, 'history_tensor_result_may_alias', shape, dtype)
            for shape, dtype in [((), 'int64'), ((), 'int64'), ((), 'bool'), ((), 'int64'), ((), 'int64'), ((b,), 'float32'), ((b,), 'int32'), ((b, nv), 'float32'), ((b,), 'bool')]:
                slot(slots, 'history_tensor_result_may_alias', shape, dtype)
            child_bytes = child_extra + sum((n for _, n, _ in slots))
            children.append(OperationPlan(source_seal=self.source_seal, operation='history_publish_consume_precommit_parent', creations=tuple(((r, n) for r, n, _ in slots)), creation_layouts=tuple((l for _, _, l in slots)), additional_bytes=child_bytes, reservation_device='mps:0', completion='deferred'))
        roots = list(self._held_input_source_terms(sim, inputs, context, operation='step'))
        held_upload_bytes = sum(row[1] for row in roots)
        if passive_cold:
            slot(roots, 'passive.lazy._force', (b, nv))
            slot(roots, 'passive.lazy._damping_derivative', (b, nv))
        for iteration in range(steps):
            slot(roots, 'step.clone.source_4814_30', (b, 1))
            slot(roots, 'step.clone.source_4817_36', (b,))
            slot(roots, 'step.clone.source_4823_35', (b, nr))
            for invocation in range(2):
                slot(roots, 'coupled.return.W_regularized', (b, nr, nr))
                slot(roots, 'coupled.return.J', (b, nr, nv))
                if not elliptic and nc > 0:slot(roots, 'coupled.return.contact_wrench', (b, nc, 6))
                for stage_index in range(staged_count):slot(roots,'sdf.stage.control',(5,),'int32')
            slot(roots, 'step.checked_acceleration.HIGH', (b, nv))
            slot(roots, 'step.checked_acceleration.LOW', (b, nv))
            slot(roots, 'step.operator.status_compare.source_5100_32', (b,), 'bool')
            slot(roots, 'step.operator.status_compare.source_5101_40', (b,), 'bool')
            slot(roots, 'step.factory.where.source_5132_48', (b, nv))
            slot(roots, 'step.factory.where.source_5157_38', (b, nr))
        body_outputs = 16 * b * nr * nr + 16 * b * nr * nv + (8 if elliptic else 136) * b * nc + 50 * b * nq + 84 * b * nv + 12 * b * nr + 142 * b + 72
        state_header_stores = 3 * ((6 + 1 + 1) * 3 + 4) + 8 + 42
        coupled_header_stores = (12 + 7) * 6 + 9 + 12
        body_backend = (state_header_stores + coupled_header_stores + live_record_header_stores) * 8
        normal_pair_compaction_scalars = 3 * 4 if nc > 0 else 0
        normal_coupled_fill_scalars = 3 * 4
        body_backend += 4 * b + normal_coupled_fill_scalars + normal_pair_compaction_scalars + 8
        body_backend += 8 * 8 + 2 * 8 + 3 * 4
        body_backend += (0 if elliptic or nc == 0 else 2 * 10 * (4 * 8 * 2 + 4 * 4))
        body_backend += 2 * 20 + (2 * 20 if nc > 0 else 0)
        body_outputs+=2*20*staged_count
        body_backend+=2*56*int(paired_rows)
        # Two unchanged candidate calls, each with one PlaneSDF status fill.
        body_backend+=2*4*int(cc._has_plane_convex_pairs)
        complete_bytes = held_upload_bytes + steps * (body_outputs + body_backend) + sum((child.additional_bytes for child in children)) + (8 * b * nv if passive_cold else 0)
        return OperationPlan(source_seal=self.source_seal, operation='step', creations=tuple(((r, n) for r, n, _ in roots)), creation_layouts=tuple((l for _, _, l in roots)), additional_bytes=complete_bytes, reservation_device='mps:0', children=(('step.history_publish', tuple(children)),), completion='deferred')

    def _host_checkpoint_source_plan(self, inputs, checked, sim, state, context):
        """Original native checkpoint readbacks after typed pre-reconcile admission.

            This supports the source-selected no-optional-stage checkpoint branch.
            It does not admit reset/restore, supplied inputs or unknown callbacks.
            The original synchronize/readback bodies and their work are untouched.
            """
        import types
        import platform
        import mujoco
        import math
        import numpy as np
        import torch
        import torch.utils.deterministic
        from mujoco_metal.operation_ownership import OperationPlan, TorchBackingAdapter
        from mujoco_metal.simulation import MetalSimulation
        from mujoco_metal.device_state import DeviceState
        from mujoco_metal.retained_state import RetainedState
        from mujoco_metal.coupled_constraints import MetalCoupledConstraints
        from mujoco_metal.islands import IslandManager
        if inputs or set(checked) != {'phase'} or checked['phase'] != 'checkpoint_before_reconcile':
            raise SourcePlanIncomplete('exact original host checkpoint phase/inputs required')
        version = platform.mac_ver()[0].split('.')
        if not version or not version[0].isdigit() or int(version[0]) < 15:
            raise SourcePlanIncomplete('checkpoint modern MPS indexed-scalar source branch not composed')
        counts, lowering = (dict(context['model_counts']), dict(context['lowering_counts']))
        flags = dict(context['selection_metadata'])
        b = state.batch_size
        if context['profile'] != 'integrated_euler_v1' or context['device'] != 'mps' or type(b) is not int or b < 1 or flags['batch'] != b or b != sim._coupled_constraints.batch_size or b > sim._coupled_constraints.limits.max_batch:
            raise SourcePlanIncomplete('checkpoint source profile/batch/device not composed')
        mode = (bool(torch.are_deterministic_algorithms_enabled()), bool(torch.utils.deterministic.fill_uninitialized_memory))
        if self._constructor_empty_fill_mode != mode or mode[0]:
            raise SourcePlanIncomplete('checkpoint indexed-scalar deterministic source mode not composed')
        model, cc, precision = (sim._mjmodel, sim._coupled_constraints, state._precision)
        if type(sim) is not MetalSimulation or type(state) is not DeviceState or type(precision) is not RetainedState or (type(cc) is not MetalCoupledConstraints):
            raise SourcePlanIncomplete('checkpoint source owner class differs')
        if any((int(getattr(model, key)) != value for key, value in counts.items())) or any((int(getattr(cc.descriptor, key)) != value for key, value in lowering.items())):
            raise SourcePlanIncomplete('checkpoint compiled dimensions changed')
        for key in ('nu', 'na', 'neq', 'nmocap', 'ntendon', 'nflex', 'nsensor', 'nhistory', 'nuserdata', 'npluginstate'):
            if int(getattr(model, key)) != 0:
                raise SourcePlanIncomplete('checkpoint optional state source not composed: ' + key)
        if not _original013_only_contact_overrides(model) or not _original013_only_collision_disableflags(model) or context['native_registrations'] or tuple(sim._native_plugins):
            raise SourcePlanIncomplete('checkpoint optional source flags/plugins not composed')
        absent = ('_sensors', '_raw_sensor_program', '_sensordata', '_raw_sensordata', '_energy', '_energy_computed', '_delay', '_sleep_schedule', '_flex')
        if any((getattr(sim, key, None) is not None for key in absent)) or bool(sim._energy_manual):
            raise SourcePlanIncomplete('checkpoint optional output source not composed')
        if state._neq or state._nmocap or state._na:
            raise SourcePlanIncomplete('checkpoint optional DeviceState schema not composed')
        nq, nv, nr = (counts['nq'], counts['nv'], lowering['nr'])
        if nq <= 0 or nv <= 0 or nr <= 0 or (precision.nq != nq) or (precision.nv != nv) or (precision.batch != b) or (precision._kernel is None):
            raise SourcePlanIncomplete('checkpoint native reconcile/source dimensions differ')
        ledger = vars(sim).get('_original013_ownership')
        if ledger is None or ledger._sim() is not sim or ledger._plan_source is not self:
            raise SourcePlanIncomplete('checkpoint ownership ledger changed')
        selected = select_constructor_owners(sim)
        if selected.unresolved_python_owners:
            raise SourcePlanIncomplete('checkpoint unresolved source Python owner')
        for tensor in selected.tensors:
            token, size, device = TorchBackingAdapter.observe(tensor, placeholder=True)
            row = ledger._backings.get(token)
            if device == 'mps:0' and (row is None or row['bytes'] != size or row['device'] != device or (not (row['resident'] or row['created'] or row['export'] or row['pending'] or row['borrows']))):
                raise SourcePlanIncomplete('checkpoint backing outside admitted live union')
        for group, terms in self._pieces:
            for term in terms.residents:
                value = state if group == 'state' else sim
                for key in term.path:
                    value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (TorchBackingAdapter.canonical_device(value.device) != 'mps:0') or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
                    raise SourcePlanIncomplete('checkpoint constructor source backing changed: ' + term.role)

        def direct(value, shape, dtype, what):
            elements = math.prod(shape)
            if elements > (1 << 31) - 1 or not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or (str(value.dtype) != 'torch.' + dtype) or (TorchBackingAdapter.canonical_device(value.device) != 'mps:0') or (not value.is_contiguous()) or (value.storage_offset() != 0) or (value.untyped_storage().nbytes() != 4 * elements):
                raise SourcePlanIncomplete('checkpoint native/readback source differs: ' + what)
        nwarn = int(mujoco.mjtWarning.mjNWARNING)
        for name, shape, dtype in (('_qpos', (b, nq), 'float32'), ('_qvel', (b, nv), 'float32'), ('_qacc', (b, nv), 'float32'), ('_time', (b,), 'float32'), ('_status', (b,), 'int32'), ('_qacc_warmstart', (b, nv), 'float32'), ('_history', (b, 0), 'float32'), ('_userdata', (b, 0), 'float32'), ('_plugin_state', (b, 0), 'float32'), ('_warning_number', (b, nwarn), 'int32'), ('_warning_lastinfo', (b, nwarn), 'int32'), ('_row_reset_epoch', (b,), 'int32')):
            direct(getattr(state, name), shape, dtype, name)
        for name, shape, dtype in (('words', (b, 2 * nq + 2 * nv), 'float32'), ('qpos_shadow', (b, nq), 'float32'), ('qvel_shadow', (b, nv), 'float32'), ('dims', (4,), 'int32')):
            direct(getattr(precision, name), shape, dtype, 'precision.' + name)
        for name, shape, dtype in (('_control', (b, 0), 'float32'), ('_applied_force', (b, nv), 'float32'), ('_body_wrench', (b, counts['nbody'], 6), 'float32'), ('_sensor_plugin_status', (b,), 'int32')):
            direct(getattr(sim, name), shape, dtype, name)
        debug = cc._workspace['workspace_debug']
        if cc.batch_size != b or debug.numel() != b * cc._debug_stride or b * cc._debug_stride > (1 << 31) - 1 or b * nr > (1 << 31) - 1 or (nr * nr + 4 * nr > cc._debug_stride):
            raise SourcePlanIncomplete('checkpoint retained multiplier readback endpoint differs')
        ctor_code = MetalSimulation.__init__.__code__
        callback_codes = tuple((code for code in ctor_code.co_consts if type(code) is types.CodeType and code.co_name == '_handle_state_snapshot'))
        callback = getattr(state, '_on_snapshot', None)
        if len(callback_codes) != 1 or type(callback) is not types.FunctionType or callback.__code__ is not callback_codes[0] or (callback.__code__.co_freevars != ('self',)) or (callback.__closure__ is None) or (len(callback.__closure__) != 1) or (callback.__closure__[0].cell_contents is not sim):
            raise SourcePlanIncomplete('checkpoint original snapshot callback owner/code differs')
        islands = sim._islands
        if type(islands) is not IslandManager or type(islands.tree_asleep) is not np.ndarray or type(islands._stationary_steps) is not np.ndarray or (islands.tree_asleep.dtype != np.dtype('bool')) or (islands._stationary_steps.dtype != np.dtype('int32')) or (islands.tree_asleep.shape != (b, max(int(model.ntree), 1))) or (islands._stationary_steps.shape != (b, max(int(model.ntree), 1))) or (islands.batch_size != b) or (islands.model is not model):
            raise SourcePlanIncomplete('checkpoint HOST island copy source differs')
        # Two original get_warmstart calls (callback and outer snapshot).
        # Pinned Copy.mm/View.mm gather: F32(B,nr) + 2 uint32 rank2 arrays + threadcount.
        readback_gather_upper = 2 * (4 * b * nr + 20) if b > 1 else 0
        return OperationPlan(source_seal=self.source_seal, operation='host_checkpoint', creations=(), creation_layouts=(), additional_bytes=8 + readback_gather_upper, reservation_device='mps:0', children=(), completion='deferred')

    def _full_restore_native_snapshot_source_schema(self, inputs, sim, state, context):
        """Independent complete grammar of this original native snapshot route.
    
                Array values are neither inspected nor copied. Original numerical
                validators still execute once. This source component never authorizes
                activation, other snapshot routes, or an error-contract waiver.
                """
        import math
        import numpy as np
        from mujoco_metal.device_state import StateSnapshot, DeviceState
        from mujoco_metal.simulation import MetalSimulation
        grammar = dict(_ORIGINAL013_NATIVE_SNAPSHOT_SOURCE_GRAMMAR)
        if type(inputs) is not dict or set(inputs) != {'snapshot', 'env_ids'} or inputs['env_ids'] is not None or (type(sim) is not MetalSimulation) or (type(state) is not DeviceState):
            raise SourcePlanIncomplete('native snapshot source requires exact original full input/owner')
        snapshot = inputs['snapshot']
        if type(snapshot) is not dict or set(snapshot) != set(grammar['snapshot_keys']):
            raise SourcePlanIncomplete('native snapshot input source key grammar differs')
        device = snapshot['device']
        if type(device) is not StateSnapshot or set(vars(device)) != set(grammar['state_record_fields']):
            raise SourcePlanIncomplete('native StateSnapshot source record grammar differs')
        model = sim._mjmodel
        counts, lowering = (dict(context['model_counts']), dict(context['lowering_counts']))
        b, nq, nv, nr, nb, nt = (state.batch_size, counts['nq'], counts['nv'], lowering['nr'], counts['nbody'], int(model.ntree))
        if type(b) is not int or b < 1 or b != dict(context['selection_metadata'])['batch'] or b != sim._coupled_constraints.batch_size or b > sim._coupled_constraints.limits.max_batch or context['profile'] != 'integrated_euler_v1' or context['device'] != 'mps' or (nr <= 0) or (nq <= 0) or (nv <= 0):
            raise SourcePlanIncomplete('native snapshot source profile/batch/dimensions not composed')
        for name in ('nu', 'na', 'neq', 'nmocap', 'ntendon', 'nflex', 'nsensor', 'nsensordata', 'nhistory', 'nuserdata', 'npluginstate'):
            if int(getattr(model, name)) != 0:
                raise SourcePlanIncomplete('native snapshot optional source count not composed: ' + name)

        def scalar(value, expected, label):
            if type(value) is not type(expected) or value != expected:
                raise SourcePlanIncomplete('native snapshot source scalar differs: ' + label)
        for name, value in (('schema_version', 1), ('model_fingerprint', state._model_fingerprint), ('profile_fingerprint', state._profile_fingerprint), ('batch_size', b), ('nr', nr), ('nsensordata', 0), ('nu', 0), ('nv', nv), ('nbody', nb), ('sensor_diagnostics_version', 1), ('energy_manual', False)):
            scalar(snapshot[name], value, 'snapshot.' + name)
        for name in ('sensordata', 'raw_sensordata', 'energy', 'sensordata_low', 'raw_sensordata_low', 'delay', 'sleep_schedule', 'flex'):
            if snapshot[name] is not None:
                raise SourcePlanIncomplete('native snapshot optional source payload not composed: ' + name)
        for name, value in (('schema_version', 7), ('model_fingerprint', state._model_fingerprint), ('profile_fingerprint', state._profile_fingerprint), ('timestep', float(state.profile.timestep)), ('nq', nq), ('nv', nv), ('batch_size', b), ('neq', 0), ('nmocap', 0), ('nact', 0)):
            scalar(getattr(device, name), value, 'device.' + name)
        for name in ('eq_active', 'mpos', 'mquat', 'act'):
            if getattr(device, name) is not None:
                raise SourcePlanIncomplete('native StateSnapshot optional source payload not composed: ' + name)
        if type(snapshot['plugins']) is not dict or snapshot['plugins']:
            raise SourcePlanIncomplete('native snapshot plugin source not composed')
        for name, keys in (('held', tuple((x[0] for x in grammar['held_fields']))), ('native_state', tuple((x[0] for x in grammar['native_fields']))), ('islands', grammar['island_keys'])):
            if type(snapshot[name]) is not dict or set(snapshot[name]) != set(keys):
                raise SourcePlanIncomplete('native snapshot nested source key grammar differs: ' + name)
        source_state = {term.path: term for group, terms in self._pieces if group == 'state' for term in terms.residents}
        source_direct = {term.path: term for group, terms in self._pieces if group == 'direct' for term in terms.residents}
        rows, spans, objects = ([], [], set())

        def array(value, shape, dtype, label, kind):
            size = math.prod(shape) * {'float32': 4, 'int32': 4, 'bool': 1}[dtype]
            if math.prod(shape) > (1 << 31) - 1 or type(value) is not np.ndarray or value.shape != shape or (value.dtype != np.dtype(dtype)) or (not value.dtype.isnative) or (not value.flags.c_contiguous) or (value.nbytes != size) or (id(value) in objects):
                raise SourcePlanIncomplete('native snapshot array source shape/dtype/object differs: ' + label)
            objects.add(id(value))
            begin = int(value.ctypes.data)
            if size and any((begin < end and first < begin + size for first, end in spans)):
                raise SourcePlanIncomplete('native snapshot source-distinct array backings overlap: ' + label)
            if size:
                spans.append((begin, begin + size))
            if kind == 'readonly_state_bytes':
                base = value.base
                readonly_source = not (value.flags.writeable or type(base) is not np.ndarray or base.shape != (math.prod(shape),) or (base.dtype != np.dtype(dtype)) or base.flags.writeable or (not base.flags.c_contiguous) or (int(base.ctypes.data) != begin) or (type(base.base) is not bytes) or (len(base.base) != size))
                owned_source = value.flags.owndata and value.flags.writeable and (value.base is None)
                if not (readonly_source or owned_source):
                    raise SourcePlanIncomplete('native StateSnapshot original immutable-or-owned source differs: ' + label)
                if owned_source:
                    kind = 'owned_native_state_copy'
            elif kind == 'owned_snapshot_copy':
                if not value.flags.owndata or not value.flags.writeable or value.base is not None:
                    raise SourcePlanIncomplete('native snapshot original detached copy owner differs: ' + label)
            else:
                raise SourcePlanIncomplete('unknown native snapshot source backing kind')
            rows.append((label, shape, dtype, size, kind))
        for name, attr in (('qpos', '_qpos'), ('qvel', '_qvel'), ('qacc', '_qacc'), ('time', '_time'), ('status', '_status'), ('warning_number', '_warning_number'), ('warning_lastinfo', '_warning_lastinfo'), ('row_reset_epoch', '_row_reset_epoch')):
            term = source_state[attr,]
            array(getattr(device, name), term.shape, term.dtype, 'device.' + name, 'readonly_state_bytes')
        term = source_state['_precision', 'words']
        array(device.precision_words, term.shape, term.dtype, 'device.precision_words', 'readonly_state_bytes')
        array(device.warmstart_multiplier, (b, nr), 'float32', 'device.warmstart_multiplier', 'owned_snapshot_copy')
        array(snapshot['warmstart'], (b, nr), 'float32', 'snapshot.warmstart', 'owned_snapshot_copy')
        for name, attr in grammar['held_fields']:
            term = source_direct[attr,]
            array(snapshot['held'][name], term.shape, term.dtype, 'held.' + name, 'owned_snapshot_copy')
        for name, attr in grammar['native_fields']:
            term = source_state[attr,]
            array(snapshot['native_state'][name], term.shape, term.dtype, 'native_state.' + name, 'owned_snapshot_copy')
        array(snapshot['energy_computed'], (b, 2), 'int32', 'snapshot.energy_computed', 'owned_snapshot_copy')
        array(snapshot['sensor_plugin_status'], (b,), 'int32', 'snapshot.sensor_plugin_status', 'owned_snapshot_copy')
        array(snapshot['islands']['tree_asleep'], (b, max(nt, 1)), 'bool', 'islands.tree_asleep', 'owned_snapshot_copy')
        array(snapshot['islands']['_stationary_steps'], (b, max(nt, 1)), 'int32', 'islands._stationary_steps', 'owned_snapshot_copy')
        input_dict_entries = len(grammar['snapshot_keys']) + len(grammar['held_fields']) + len(grammar['native_fields']) + len(grammar['island_keys'])
        return dict(source_complete=False, input_array_declarations=tuple(rows), caller_owned_input_payload_bytes=sum((row[3] for row in rows)), input_dictionary_entry_count=input_dict_entries, state_record_field_count=len(grammar['state_record_fields']), source_input_grammar_complete=True, actual_metadata_validation_only=True, numerical_value_validation='original validators once, unchanged', HOST_CPU_validation_backend_container_lifetime_complete=False)

    def _full_restore_simple_validation_array_source_terms(self, schema):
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
        outer('snapshot.warmstart', False)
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

    def _full_restore_precision_validation_source_terms(self, schema, sim, state):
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
        if bv != b or type(b) is not int or b < 1 or b != state.batch_size or b != sim._coupled_constraints.batch_size or b > sim._coupled_constraints.limits.max_batch or nq <= 0 or (nv <= 0):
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
        warm_shape = source['snapshot.warmstart'][1]
        for label in ('live_callback_validate_warm', 'callback_set_warm', 'outer_set_warm'):
            add(label + '.f64', warm_shape, 'float64', 'original_asarray_cast')
            finite(label + '.f64', warm_shape)
            add(label + '.f32', warm_shape, 'float32', 'original_asarray_or_astype_cast')
            finite(label + '.f32', warm_shape)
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

    def _restore_replacement_declarations(self, context, blueprint):
        """Tie original full-restore assignments to constructor layout roles."""
        residents = {row[1]: row for row in blueprint['published_resident_rows']}
        declarations = []
        for role, kind, path, dtype, mode, guards in _ORIGINAL013_STATE_RESTORE_SOURCE_SITES:
            if kind != 'as_tensor' or mode not in ('both', 'full') or len(path) != 1:
                continue
            target = ('_state',) + path
            source = residents.get(target)
            if source is not None:
                declarations.append((target, source[2], role))
        diagnostic = ('_sensor_plugin_status',)
        if diagnostic in residents:
            declarations.append((diagnostic, residents[diagnostic][2], 'restore.sensor_diagnostics._sensor_plugin_status.staged'))
        return tuple(declarations)

    def _restore_publication_births(self, sim, blueprint):
        import weakref
        publication = self._original013_restore_publication
        if publication is None:
            return ()
        if type(publication) is not Original013RestorePublication:
            raise SourcePlanIncomplete('lifecycle publication foreign source type')
        context = dict(self._constructor_source_context)
        allowed = self._restore_replacement_declarations(context, blueprint) + self._reset_replacement_declarations(context, blueprint) + self._lifecycle_state_scratch_declarations(context, blueprint)
        paths = set()
        roles = set()
        if publication.source_seal != self.source_seal or type(publication.operation_ref) is not weakref.ReferenceType or type(publication.operation_serial) is not int or (publication.operation_serial <= 0) or (publication.model_fingerprint != context['state_model_fingerprint']) or (publication.profile_fingerprint != context['state_profile_fingerprint']) or (type(publication.births) is not tuple) or (len(publication.births) > len(allowed)):
            raise SourcePlanIncomplete('lifecycle publication source/epoch changed')
        for born in publication.births:
            if type(born) is not Original013RestoreBirthRecord or (born.path, born.constructor_role, born.restore_role) not in allowed or born.path in paths or (born.constructor_role in roles) or (type(born.value_ref) is not weakref.ReferenceType) or (type(born.slot) is not int) or (born.slot < 0):
                raise SourcePlanIncomplete('lifecycle publication write declaration differs')
            paths.add(born.path)
            roles.add(born.constructor_role)
        return publication.births

    def publish_original013_restore_bindings(self, scope, sim):
        """Publish only actual outputs of the admitted original restore sites."""
        import weakref
        import torch
        from .operation_ownership import TorchBackingAdapter
        if scope.name not in ('restore', 'reset') or scope.parent is not None or scope._root is not scope or (not scope._active) or (scope._ledger._plan_source is not self) or (scope._ledger._sim() is not sim) or (self.owner_ref() is not sim) or (scope._phases != ({'restore_entry', 'restore_checked'} if scope.name == 'restore' else {'reset'})) or scope._unknown_prefix or scope._child_incomplete or (scope._children != ({'restore.validation': 1} if scope.name == 'restore' else {})) or (scope._finished_children != scope._children):
            raise SourcePlanIncomplete('restore publication lacks its exact source authority')
        scope._assert_current_authority()
        context = dict(self._constructor_source_context)
        blueprint = self._constructor_publication_catalog_source_terms(context)
        declarations = (self._restore_replacement_declarations if scope.name == 'restore' else self._reset_replacement_declarations)(context, blueprint)
        births = []
        values = []
        for path, constructor_role, restore_role in declarations:
            value = sim
            for key in path:
                value = object.__getattribute__(value, '__dict__')[key]
            indexes = [index for index, (role, _) in enumerate(scope._plan.creations) if role == restore_role]
            if len(indexes) != 1:
                raise SourcePlanIncomplete('restore publication has no unique declared birth')
            index = indexes[0]
            reference = scope._created_object_refs.get(index)
            identity = scope._created_slots.get(index)
            if index not in scope._used or type(reference) is not weakref.ReferenceType or reference() is not value or (type(value) is not torch.Tensor) or (identity is None) or (TorchBackingAdapter.observe(value, placeholder=True) != identity):
                raise SourcePlanIncomplete('restore publication is not its actual emitted Tensor')
            token, size, device = identity
            births.append(Original013RestoreBirthRecord(path, constructor_role, restore_role, index, weakref.ref(value), token, size, device))
            values.append(value)
        catalog = self._original013_constructor_birth_catalog_state[1]
        scratch_roles = set()
        for scratch_name in ('qpos', 'qvel', 'qacc', 'time', 'status'):
            scratch_birth, scratch_role = self._lifecycle_state_scratch_birth(sim, context, blueprint, catalog, scratch_name)
            if scratch_birth is not None:
                births.append(scratch_birth)
            scratch_roles.add(scratch_role)
        replaced = {born.constructor_role for born in births} | scratch_roles
        births.extend((born for born in self._restore_publication_births(sim, blueprint) if born.constructor_role not in replaced))
        bindings = self._constructor_catalog_binding_records(sim, blueprint, catalog.births, restore_births=tuple(births), step_bindings=())
        publication = Original013RestorePublication(self.source_seal, weakref.ref(scope), scope._serial, context['state_model_fingerprint'], context['state_profile_fingerprint'], tuple(births), bindings)
        scope.transfer('restore_current_state', tuple(values))
        self._original013_restore_publication = publication
        self._original013_step_exchange = None
        self._publish_original013_lifecycle_binding_witnesses(scope, sim)

    @staticmethod
    def _step_exchange_paths():
        return tuple(path for name in ('qpos', 'qvel', 'qacc', 'time', 'status')
                     for path in (('_state', '_' + name), ('_next_' + name,)))

    @staticmethod
    def _step_exchange_value(sim, path):
        value = sim
        for key in path:
            value = object.__getattribute__(value, '__dict__')[key]
        return value

    @staticmethod
    def _step_exchange_origin_value(origin):
        import weakref
        if type(origin) is Original013ConstructorBirthRecord:
            reference = origin.tensor_ref
        elif type(origin) is Original013RestoreBirthRecord:
            reference = origin.value_ref
        else:
            raise SourcePlanIncomplete('step exchange has no actual allocation-origin record')
        if type(reference) is not weakref.ReferenceType:
            raise SourcePlanIncomplete('step exchange allocation-origin weak identity differs')
        return reference()

    def _step_exchange_binding_records(self, sim, blueprint):
        import weakref
        from .operation_ownership import TorchBackingAdapter, Operation
        publication = self._original013_step_exchange
        if publication is None:
            return ()
        context = dict(self._constructor_source_context)
        paths = self._step_exchange_paths()
        if (type(publication) is not Original013StepExchangePublication or
                publication.source_seal != self.source_seal or
                type(publication.producing_operation_ref) is not weakref.ReferenceType or
                type(publication.producing_serial) is not int or publication.producing_serial <= 0 or
                type(publication.producing_generation) is not int or
                not 0 < publication.producing_generation <= sim._state.generation or
                (publication.binding_model_fingerprint, publication.binding_profile_fingerprint) !=
                (context['state_model_fingerprint'], context['state_profile_fingerprint']) or
                type(publication.origin_model_fingerprint) is not str or not publication.origin_model_fingerprint or
                type(publication.origin_profile_fingerprint) is not str or not publication.origin_profile_fingerprint or
                type(publication.bindings) is not tuple or len(publication.bindings) != len(paths) or
                type(publication.origins) is not tuple or tuple(p for p, origin in publication.origins) != paths):
            raise SourcePlanIncomplete('step exchange source/producer/current binding epoch differs')
        producer = publication.producing_operation_ref()
        if producer is not None and (type(producer) is not Operation or producer.name != 'step' or
                producer._serial != publication.producing_serial or producer._ledger._sim() is not sim or
                producer._ledger._seal != self.source_seal):
            raise SourcePlanIncomplete('step exchange live producing operation identity differs')
        declarations = {row[1]: row for row in blueprint['published_resident_rows']}
        origins = dict(publication.origins)
        for path, binding in zip(paths, publication.bindings):
            value = self._step_exchange_value(sim, path)
            if (type(binding) is not Original013ConstructorBindingRecord or binding.kind != 'resident' or
                    binding.declaration != declarations.get(path) or binding.owner_ref is not None or
                    binding.value_type is not type(value) or binding.shape != tuple(value.shape) or
                    binding.strides != tuple(value.stride()) or binding.storage_offset != value.storage_offset() or
                    binding.shape != binding.declaration[3] or str(value.dtype) != 'torch.' + binding.declaration[4] or
                    binding.storage_offset != binding.declaration[5] or binding.backing_bytes != binding.declaration[6] or
                    not value.is_contiguous() or
                    type(binding.value_ref) is not weakref.ReferenceType or binding.value_ref() is not value or
                    self._step_exchange_origin_value(origins[path]) is not value or
                    TorchBackingAdapter.observe(value, placeholder=True) !=
                    (binding.backing_token, binding.backing_bytes, binding.device) or
                    (origins[path].backing_token, origins[path].backing_bytes, origins[path].device) !=
                    (binding.backing_token, binding.backing_bytes, binding.device)):
                raise SourcePlanIncomplete('step exchange current Tensor/backing differs from exact allocation origin')
        return publication.bindings

    def _catalog_expected_binding_records(self, sim, blueprint):
        catalog = self._original013_constructor_birth_catalog_state[1]
        publication = self._original013_restore_publication
        baseline = catalog.bindings if publication is None else publication.bindings
        exchanged = {binding.declaration[1]: binding for binding in
                     self._step_exchange_binding_records(sim, blueprint)}
        return tuple(exchanged.get(binding.declaration[1], binding) for binding in baseline)

    def stage_original013_step_exchange(self, scope, sim):
        import weakref
        from .operation_ownership import Operation
        if (type(scope) is not Operation or scope.name != 'step' or scope.parent is not None or
                not scope._active or scope._plan is None or scope._ledger._plan_source is not self or
                scope._ledger._sim() is not sim or self.owner_ref() is not sim or
                scope._step_exchange_before is not None):
            raise SourcePlanIncomplete('step exchange stage has no exact admitted original step')
        scope._assert_current_authority()
        self._check_original013_constructor_birth_catalog(sim)
        blueprint = self._constructor_publication_catalog_source_terms(dict(self._constructor_source_context))
        expected = {binding.declaration[1]: binding for binding in
                    self._catalog_expected_binding_records(sim, blueprint)}
        if self._original013_step_exchange is None:
            births = {born.source_row[1]: born for born in self._original013_constructor_birth_catalog_state[1].births}
            births.update((born.constructor_role, born) for born in self._restore_publication_births(sim, blueprint))
            origins = tuple((path, births[expected[path].declaration[2]]) for path in self._step_exchange_paths())
        else:
            origins = self._original013_step_exchange.origins
        for path, origin in origins:
            if self._step_exchange_origin_value(origin) is not expected[path].value_ref():
                raise SourcePlanIncomplete('step stage lost exact allocation-origin identity')
        return (sim._state.generation, _count('steps', scope.inputs['steps'], 1),
                tuple(expected[path] for path in self._step_exchange_paths()), origins)

    def publish_original013_step_exchange(self, scope, sim):
        import sys, weakref
        from dataclasses import replace
        from .operation_ownership import Operation, TorchBackingAdapter
        from .simulation import MetalSimulation
        caller = sys._getframe(2)  # actual Simulation.step -> scope -> provider
        if (type(scope) is not Operation or not scope._active or scope.name != 'step' or
                scope.parent is not None or scope._ledger._plan_source is not self or
                scope._ledger._sim() is not sim or caller.f_code is not MetalSimulation.step.__code__ or
                caller.f_locals.get('self') is not sim or caller.f_locals.get('_r013') is not scope or
                caller.f_locals.get('state') is not sim._state or scope._unknown_prefix or
                scope._child_incomplete or scope._children != scope._finished_children or
                type(scope._step_exchange_before) is not tuple or len(scope._step_exchange_before) != 4):
            raise SourcePlanIncomplete('step exchange publication has no complete original source boundary')
        scope._assert_current_authority()
        generation, steps, before, origin_rows = scope._step_exchange_before
        paths = self._step_exchange_paths()
        if (type(generation) is not int or type(steps) is not int or steps <= 0 or
                steps != caller.f_locals.get('steps') or sim._state.generation != generation + steps or
                type(before) is not tuple or len(before) != len(paths) or
                tuple(binding.declaration[1] for binding in before) != paths or
                type(origin_rows) is not tuple or tuple(path for path, origin in origin_rows) != paths):
            raise SourcePlanIncomplete('step exchange original count/generation/source endpoints changed')
        originals = dict(origin_rows);bindings=[];origins=[]
        for index,path in enumerate(paths):
            source_path = paths[index ^ 1] if steps % 2 else path
            source = before[index ^ 1] if steps % 2 else before[index]
            value = self._step_exchange_value(sim,path)
            if (source.value_ref() is not value or self._step_exchange_origin_value(originals[source_path]) is not value or
                    TorchBackingAdapter.observe(value,placeholder=True) !=
                    (source.backing_token,source.backing_bytes,source.device)):
                raise SourcePlanIncomplete('actual original State/next pair is not its exact declared exchange')
            bindings.append(replace(source,declaration=before[index].declaration))
            origins.append((path,originals[source_path]))
        context=dict(self._constructor_source_context)
        publication=Original013StepExchangePublication(self.source_seal,weakref.ref(scope),scope._serial,
            sim._state.generation,context['state_model_fingerprint'],context['state_profile_fingerprint'],
            context['state_model_fingerprint'],context['state_profile_fingerprint'],tuple(bindings),tuple(origins))
        prior=self._original013_step_exchange
        self._original013_step_exchange=publication
        try:
            blueprint=self._constructor_publication_catalog_source_terms(context)
            self._check_original013_constructor_birth_catalog(sim)
        except BaseException:
            self._original013_step_exchange=prior
            raise
        if self._original013_preserved_passive_cache is not None:
            if sim._damping_tangent is not sim._passive._damping_derivative or sim._passive._damping_derivative is None:
                raise SourcePlanIncomplete('original completed step did not overwrite its preserved passive cache')
            self._original013_preserved_passive_cache=None
        scope._step_exchange_before=None

    def _reset_replacement_declarations(self, context, blueprint):
        residents = {row[1]: row for row in blueprint['published_resident_rows']}
        names = ('_qpos', '_qvel', '_qacc', '_time', '_status', '_warning_number', '_warning_lastinfo', '_history', '_qacc_warmstart', '_userdata', '_plugin_state')
        result = []
        for name in names:
            path = ('_state', name)
            if path not in residents:
                raise SourcePlanIncomplete('reset constructor binding source missing: ' + name)
            result.append((path, residents[path][2], 'reset.state.' + name))
        return tuple(result)

    def _lifecycle_state_scratch_declarations(self, context, blueprint):
        residents = {row[1]: row for row in blueprint['published_resident_rows']}
        sources = self._restore_replacement_declarations(context, blueprint) + self._reset_replacement_declarations(context, blueprint)
        result = []
        for name in ('qpos', 'qvel', 'qacc', 'time', 'status'):
            path = ('_next_' + name,)
            if path not in residents:
                raise SourcePlanIncomplete('original state swap scratch source missing: ' + name)
            role = residents[path][2]
            result.extend(((path, role, birth_role) for source_path, constructor_role, birth_role in sources if source_path == ('_state', '_' + name)))
            result.append((path, role, 'lifecycle.state_swap.constructor.state._' + name))
        return tuple(result)

    def _lifecycle_state_scratch_birth(self, sim, context, blueprint, catalog, name):
        import weakref
        from .operation_ownership import TorchBackingAdapter
        if name not in ('qpos', 'qvel', 'qacc', 'time', 'status'):
            raise SourcePlanIncomplete('unknown original state swap endpoint')
        declarations = self._lifecycle_state_scratch_declarations(context, blueprint)
        path = ('_next_' + name,)
        role = next((role for target, role, origin in declarations if target == path))
        value = getattr(sim, path[0])
        identity = TorchBackingAdapter.observe(value, placeholder=True)
        by_role = {born.source_row[1]: born for born in catalog.births}
        original = by_role.get(role)
        if original is None:
            raise SourcePlanIncomplete('original state scratch has no constructor birth: ' + name)
        if original.tensor_ref() is value and identity == (original.backing_token, original.backing_bytes, original.device):
            return (None, role)
        prior = self._restore_publication_births(sim, blueprint)
        endpoints = (('_state', '_' + name), path)
        candidates = [born for born in prior if born.path in endpoints and born.value_ref() is value and (identity == (born.backing_token, born.backing_bytes, born.device))]
        if len(candidates) == 1:
            born = candidates[0]
            return (Original013RestoreBirthRecord(path, role, born.restore_role, born.slot, weakref.ref(value), *identity), role)
        state_role = next((row[2] for row in blueprint['published_resident_rows'] if row[1] == endpoints[0]))
        original_state = by_role.get(state_role)
        if not candidates and original_state is not None and (original_state.tensor_ref() is value) and (identity == (original_state.backing_token, original_state.backing_bytes, original_state.device)):
            return (Original013RestoreBirthRecord(path, role, 'lifecycle.state_swap.constructor.state._' + name, original_state.slot, weakref.ref(value), *identity), role)
        raise SourcePlanIncomplete('state scratch has no unique original swap producer: ' + name)

    def _full_reset_storage_plan(self, inputs, checked, sim, state, context):
        """Source-declared original full reset; opaque SDK/HOST costs separate."""
        import math
        import numpy as np
        from .operation_ownership import OperationPlan
        if checked != {'phase': 'reset'} or type(inputs) is not dict or set(inputs) != {'env_ids', 'prepared'} or (inputs['env_ids'] is not None):
            raise SourcePlanIncomplete('only original full reset source is composed')
        if any((int(getattr(sim._mjmodel, name)) for name in ('neq', 'nmocap', 'na', 'nhistory', 'nuserdata', 'npluginstate', 'nu', 'nsensor'))) or sim._energy is not None or sim._sensordata is not None or (getattr(sim, '_flex', None) is not None) or (getattr(sim, '_sleep_schedule', None) is not None):
            raise SourcePlanIncomplete('reset optional source branch remains uncomposed')
        self._owned_query_selector_callback_source_terms(sim, state)
        b, nq, nv = (state.batch_size, int(sim._mjmodel.nq), int(sim._mjmodel.nv))
        prepared = inputs['prepared']
        if type(prepared) is not tuple or len(prepared) != 6 or any((x is not None for x in prepared[3:])):
            raise SourcePlanIncomplete('reset original prepared source tuple differs')
        ids, pos, vel = prepared[:3]
        if type(ids) is not np.ndarray or ids.dtype != np.dtype('int64') or ids.shape != (b,) or (not ids.flags.c_contiguous) or (not np.array_equal(ids, np.arange(b, dtype=np.int64))):
            raise SourcePlanIncomplete('reset original full source selection differs')
        for value, shape in ((pos, (b, nq)), (vel, (b, nv))):
            if type(value) is not np.ndarray or value.shape != shape or value.dtype not in (np.dtype('float32'), np.dtype('float64')) or (not value.flags.c_contiguous):
                raise SourcePlanIncomplete('reset original prepared state layout differs')
        late = self._lifecycle_source_terms('reset', checked, sim, state, inputs=inputs)
        if not late['source_HOST_array_terms']['all_selected_arrays_independently_declared']:
            raise SourcePlanIncomplete('reset HOST before-image source incomplete')
        pieces = [terms for group, terms in self._pieces if group == 'state']
        if len(pieces) != 1:
            raise SourcePlanIncomplete('reset state source blueprint differs')
        source = {term.path: term for term in pieces[0].residents}
        creations = list(late['source_rollback_slots'])
        layouts = list(late['source_rollback_layouts'])

        def add(role, shape, dtype):
            widths = {'float32': 4, 'int32': 4, 'int64': 8}
            size = math.prod(shape) * widths[dtype]
            if size < 0 or math.prod(shape) > (1 << 31) - 1:
                raise SourcePlanIncomplete('reset source extent exceeds unchanged int32 domain')
            creations.append((role, size))
            layouts.append((shape, dtype, 'mps:0'))
        add('reset.upload.index', (b,), 'int64')
        add('reset.upload.qpos', (b, nq), 'float32')
        add('reset.upload.qvel', (b, nv), 'float32')
        add('reset.zero.qacc', (b, nv), 'float32')
        add('reset.zero.time', (b,), 'float32')
        add('reset.zero.status', (b,), 'int32')
        names = ('_qpos', '_qvel', '_qacc', '_time', '_status', '_warning_number', '_warning_lastinfo', '_history', '_qacc_warmstart', '_userdata', '_plugin_state')
        for name in names:
            term = source.get((name,))
            if term is None:
                raise SourcePlanIncomplete('reset source clone shape missing: ' + name)
            add('reset.state.' + name, term.shape, term.dtype)
        add('reset.upload.precision', (b, 2 * nq + 2 * nv), 'float32')
        fill_names = ('_warning_number', '_warning_lastinfo', '_qacc_warmstart')
        index_fill_operands = sum((8 + 8 * math.prod(source[name,].shape) for name in fill_names))
        epoch_operands = 4 * b + 8
        selected_zero_operands = 2 * (4 + 8 * b)
        retained_dims_operands = 8
        additional = sum((size for (_, size), (_, _, domain) in zip(creations, layouts) if domain == 'mps:0')) + 2 * late['MPS_clone_copy_operand_upper_bytes'] + index_fill_operands + epoch_operands + selected_zero_operands + retained_dims_operands
        return OperationPlan(source_seal=self.source_seal, operation='reset', creations=tuple(creations), creation_layouts=tuple(layouts), additional_bytes=additional, reservation_device='mps:0', children=(), completion='deferred', transfers=(('restore_current_state', 'resident'),), lifecycle_capture=late['candidate_root_before_image'])

    def _full_restore_storage_plan(self, inputs, checked, sim, state, context):
        """Compile all declared storage sites before original restore mutation.

        CPU logical validation/staging sources and opaque framework overhead
        retain their separate attribution. This plan reserves the existing
        ledger's MPS data domain and never changes Limits or numerical work.
        """
        from .operation_ownership import OperationPlan
        self._owned_query_selector_callback_source_terms(sim, state)
        candidate = self._full_restore_entry_source_candidate(inputs, checked, sim, state, context)
        late = candidate['source_late_components']
        body = late['source_body_terms']
        if not late['source_HOST_array_terms']['all_selected_arrays_independently_declared']:
            raise SourcePlanIncomplete('restore HOST rollback data has no source declaration')
        creations = late['source_original_prefix_slots'] + late['source_rollback_slots'] + late['source_state_restore_slots'] + body['slots']
        layouts = late['source_original_prefix_layouts'] + late['source_rollback_layouts'] + late['source_state_restore_layouts'] + body['layouts']
        child = OperationPlan(source_seal=self.source_seal, operation='restore_validation', creations=candidate['CPU_validation_creations'], creation_layouts=candidate['CPU_validation_layouts'], additional_bytes=0, reservation_device='mps:0', completion='deferred')
        mps_bytes = sum((size for (_, size), (_, _, device) in zip(creations, layouts) if device == 'mps:0'))
        additional = mps_bytes + 2 * late['MPS_clone_copy_operand_upper_bytes'] + 8
        return OperationPlan(source_seal=self.source_seal, operation='restore', creations=creations, creation_layouts=layouts, additional_bytes=additional, reservation_device='mps:0', children=(('restore.validation', (child,)),), completion='deferred', transfers=(('restore_current_state', 'resident'),), lifecycle_capture=late['candidate_root_before_image'], lifecycle_births=late['source_pending_energy_births'], restore_checked_staging=candidate['checked_staging_source'])

    def _full_restore_entry_source_candidate(self, inputs, checked, sim, state, context):
        """Compose source-selected entry components; never publish a Plan.

        Original HOST/CPU validation, container and backend/error lifetime
        completeness are still required before any entry can be activated.
        """
        import math
        import numpy as np
        from mujoco_metal.device_state import StateSnapshot
        if set(checked) != {'phase'} or checked['phase'] != 'restore_entry' or type(inputs) is not dict or (set(inputs) != {'snapshot', 'env_ids'}) or (inputs['env_ids'] is not None):
            raise SourcePlanIncomplete('exact full original restore entry selection required')
        snapshot = inputs['snapshot']
        if type(snapshot) is not dict or type(snapshot.get('device')) is not StateSnapshot or snapshot['device'].schema_version != 7:
            raise SourcePlanIncomplete('original native modern snapshot source schema required')
        # Preserve the original public invalid-model/profile/batch error before
        # the stricter source scalar grammar. This pure HOST predicate admits
        # no Plan, reads no array/device values, and performs no mutation.
        if snapshot.get('schema_version') == 1 and (snapshot.get('model_fingerprint') != state._model_fingerprint or snapshot.get('profile_fingerprint') != state._profile_fingerprint or snapshot.get('batch_size') != state.batch_size):
            raise ValueError('snapshot model, profile, or batch size do not match')
        input_schema = self._full_restore_native_snapshot_source_schema(inputs, sim, state, context)
        validation_array_terms = self._full_restore_simple_validation_array_source_terms(input_schema)
        precision_validation_terms = self._full_restore_precision_validation_source_terms(input_schema, sim, state)
        parts = dict(self._pieces)
        source_state = {term.path: term for term in parts['state'].residents}
        source_direct = {term.path: term for term in parts['direct'].residents}
        b = state.batch_size
        nr = dict(context['lowering_counts'])['nr']

        def metadata(value, shape, dtype):
            if type(value) is not np.ndarray or value.shape != shape or value.dtype != np.dtype(dtype) or (not value.flags.c_contiguous):
                raise SourcePlanIncomplete('restore entry input differs from independent native snapshot source schema')
            return (shape, dtype, math.prod(shape) * np.dtype(dtype).itemsize)
        staging = {'energy': None, 'flags': metadata(snapshot['energy_computed'], (b, 2), 'int32'), 'warmstart': metadata(snapshot['warmstart'], (b, nr), 'float32'), 'held': {}, 'native_state': {}, 'sensor_sample': None, 'sensor_low': None, 'raw_sensor_low': None, 'diagnostics': (None, metadata(snapshot['sensor_plugin_status'], (b,), 'int32')), 'selection': None, 'new_energy_storage': False, 'manual_energy': False, 'delay_checked_present': False, 'target': (b, state._model.nq, state._model.nv, 0)}
        for name, attr in (('history', '_history'), ('qacc_warmstart', '_qacc_warmstart'), ('userdata', '_userdata'), ('plugin_state', '_plugin_state')):
            term = source_state[attr,]
            staging['native_state'][name] = metadata(snapshot['native_state'][name], term.shape, term.dtype)
        for name, attr in (('control', '_control'), ('wrench', '_body_wrench'), ('force', '_applied_force')):
            term = source_direct[attr,]
            staging['held'][name] = metadata(snapshot['held'][name], term.shape, term.dtype)
        if snapshot.get('energy') is not None or snapshot.get('energy_manual') is not False or snapshot.get('delay') is not None or (snapshot.get('sensordata') is not None) or (snapshot.get('sensordata_low') is not None) or (snapshot.get('raw_sensordata_low') is not None) or (snapshot.get('raw_sensordata') is not None) or (type(snapshot.get('plugins')) is not dict) or (len(snapshot['plugins']) != 0):
            raise SourcePlanIncomplete('restore entry optional snapshot source not composed')
        late = self._lifecycle_source_terms('restore', {'phase': 'restore', 'checked_staging': staging}, sim, state, inputs=inputs)
        CPU_slots, CPU_layouts = ([], [])

        def cpu(role, shape, dtype):
            size = math.prod(shape) * {'float32': 4, 'int32': 4, 'int64': 8, 'bool': 1, 'uint8': 1}[dtype]
            CPU_slots.append((role, size))
            CPU_layouts.append((shape, dtype, 'cpu'))
        for field, role in (('_qpos', 'restore.validation.initial_qpos'), ('_qvel', 'restore.validation.initial_qvel')):
            term = source_state[field,]
            cpu(role, term.shape, term.dtype)
        for term in parts['state'].residents:
            if term.path[0] == '_precision':
                cpu(term.role, term.shape, term.dtype)
        for term in parts['state'].residents:
            if len(term.path) == 1:
                cpu('restore.validation.direct_empty.' + term.path[0], term.shape, term.dtype)
        CPU_slots.extend(late['source_state_restore_slots'])
        CPU_layouts.extend(((shape, dtype, 'cpu') for shape, dtype, _ in late['source_state_restore_layouts']))
        return dict(source_complete=False, source_input_schema=input_schema, source_validation_array_terms=validation_array_terms, source_precision_validation_terms=precision_validation_terms, checked_staging_source=freeze_original013_restore_checked_staging(staging), source_late_components=late, CPU_validation_creations=tuple(CPU_slots), CPU_validation_layouts=tuple(CPU_layouts), validation_child_edge='restore.validation', validation_child_operation='restore_validation', HOST_CPU_container_backend_error_queue_complete=False, no_Plan_published=True)

    def validate_restore_checked_handoff(self, scope, sim, staging):
        from mujoco_metal.operation_ownership import Operation
        if not isinstance(scope, Operation) or scope.name != 'restore' or (not scope._active) or (scope._ledger._sim() is not sim) or (scope._ledger._plan_source is not self) or (scope._root is not scope) or (scope.parent is not None) or (scope._plan is None) or (scope._plan.source_seal != self.source_seal) or (scope._phases != {'restore_entry'}) or (self.owner_ref() is not sim) or (self._state_ref() is not sim._state):
            raise SourcePlanIncomplete('restore checked handoff has no exact original source entry owner')
        if scope._children != {'restore.validation': 1} or scope._finished_children != {'restore.validation': 1}:
            raise SourcePlanIncomplete('restore checked handoff requires exactly one completed original CPU validation child')
        if freeze_original013_restore_checked_staging(staging) != scope._plan.restore_checked_staging:
            raise SourcePlanIncomplete('original checked restore staging differs from prior independent source certificate')

    def _full_restore_body_source_terms(self, inputs, checked, sim, state, context):
        """Source declarations for original full modern restore body uploads.

            This component never publishes an OperationPlan. It does not declare
            HOST/queue/error/backend completeness or authorize native execution.
            """
        import math
        import types
        import numpy as np
        from mujoco_metal.device_state import StateSnapshot, DeviceState
        from mujoco_metal.simulation import MetalSimulation
        from mujoco_metal.coupled_constraints import MetalCoupledConstraints
        if type(inputs) is not dict or set(inputs) != {'snapshot', 'env_ids'} or inputs['env_ids'] is not None:
            raise SourcePlanIncomplete('restore body only composes original full-world input selection')
        snapshot = inputs['snapshot']
        if type(snapshot) is not dict or type(snapshot.get('device')) is not StateSnapshot or snapshot['device'].schema_version != 7:
            raise SourcePlanIncomplete('restore body requires original complete modern StateSnapshot')
        if type(sim) is not MetalSimulation or type(state) is not DeviceState or type(sim._coupled_constraints) is not MetalCoupledConstraints:
            raise SourcePlanIncomplete('restore body original source classes differ')
        counts, lowering = (dict(context['model_counts']), dict(context['lowering_counts']))
        flags = dict(context['selection_metadata'])
        b, nr, nv = (state.batch_size, lowering['nr'], counts['nv'])
        if type(b) is not int or b < 1 or b != dict(context['selection_metadata'])['batch'] or b != sim._coupled_constraints.batch_size or b > sim._coupled_constraints.limits.max_batch or flags['batch'] != b or context['profile'] != 'integrated_euler_v1' or (context['device'] != 'mps') or (nr <= 0):
            raise SourcePlanIncomplete('restore body profile/batch/row source not composed')
        for key in ('nu', 'na', 'neq', 'nmocap', 'ntendon', 'nflex', 'nsensor', 'nhistory', 'nuserdata', 'npluginstate'):
            if int(getattr(sim._mjmodel, key)) != 0:
                raise SourcePlanIncomplete('restore body optional source not composed: ' + key)
        for key in ('actuation', 'fixed_tendons', 'fluid_forces', 'sensor_query', 'euler_damping', 'component_mass', 'sparse_implicit', 'general_actuation', 'transmissions', 'spatial_tendons', 'flex', 'diag_exact', 'energy_sensors', 'cable', 'touch_grid', 'raw_sensor_replacement', 'sleep'):
            if flags[key] is not False:
                raise SourcePlanIncomplete('restore body optional program source not composed: ' + key)
        if context['native_registrations'] or tuple(sim._native_plugins) or (not _original013_only_contact_overrides(sim._mjmodel)) or not _original013_only_collision_disableflags(sim._mjmodel):
            raise SourcePlanIncomplete('restore body optional flag/plugin source not composed')
        for name in ('_sensors', '_raw_sensor_program', '_sensordata', '_raw_sensordata', '_energy', '_energy_computed', '_delay', '_sleep_schedule', '_flex'):
            if getattr(sim, name, None) is not None:
                raise SourcePlanIncomplete('restore body optional output source not composed: ' + name)
        staging = checked['checked_staging']
        if staging['selection'] is not None or staging['energy'] is not None or staging['manual_energy'] is not False or (staging['new_energy_storage'] is not False) or (staging['delay_checked_present'] is not False) or (staging['sensor_sample'] is not None) or (staging['sensor_low'] is not None) or (staging['raw_sensor_low'] is not None):
            raise SourcePlanIncomplete('restore body selected optional snapshot source not composed')
        ctor = MetalSimulation.__init__.__code__
        for name in ('_handle_state_validate_restore', '_handle_state_restore'):
            codes = tuple((c for c in ctor.co_consts if type(c) is types.CodeType and c.co_name == name))
            callback = getattr(state, '_on_validate_restore' if name == '_handle_state_validate_restore' else '_on_restore', None)
            if len(codes) != 1 or type(callback) is not types.FunctionType or callback.__code__ is not codes[0] or (callback.__code__.co_freevars != ('self',)) or (callback.__closure__ is None) or (len(callback.__closure__) != 1) or (callback.__closure__[0].cell_contents is not sim):
                raise SourcePlanIncomplete('restore body original callback owner/code differs: ' + name)
        parts = dict(self._pieces)
        source_state = {term.path: term for term in parts['state'].residents}
        source_direct = {term.path: term for term in parts['direct'].residents}
        slots, layouts, operations = ([], [], [])

        def append(role, shape, dtype, metadata):
            size = math.prod(shape) * 4
            if dtype != 'float32' or metadata != (shape, dtype, size) or math.prod(shape) > (1 << 31) - 1:
                raise SourcePlanIncomplete('restore body HOST source staging differs: ' + role)
            slots.append((role, size))
            layouts.append((shape, dtype, 'mps:0'))
            operations.append((role, 'original_as_tensor_HOST', shape, dtype, 'mps:0'))
        inner = snapshot['device'].warmstart_multiplier
        if type(inner) is not np.ndarray or inner.shape != (b, nr) or inner.dtype != np.dtype('float32') or (not inner.flags.c_contiguous):
            raise SourcePlanIncomplete('restore callback warmstart original HOST source differs')
        append('restore.callback.warmstart.value', (b, nr), 'float32', (tuple(inner.shape), str(inner.dtype), int(inner.nbytes)))
        for name, attr in (('history', '_history'), ('qacc_warmstart', '_qacc_warmstart'), ('userdata', '_userdata'), ('plugin_state', '_plugin_state')):
            term = source_state[attr,]
            append('restore.body.native_state.' + name, term.shape, term.dtype, staging['native_state'][name])
        append('restore.body.warmstart.value', (b, nr), 'float32', staging['warmstart'])
        for name, attr in (('control', '_control'), ('wrench', '_body_wrench'), ('force', '_applied_force')):
            term = source_direct[attr,]
            append('restore.body.held.' + name, term.shape, term.dtype, staging['held'][name])
        return dict(source_complete=False, slots=tuple(slots), layouts=tuple(layouts), operations=tuple(operations), warmstart_executions=('restore.callback.warmstart.value', 'restore.body.warmstart.value'), backend_address_HOST_queue_error_complete=False)

    def _plane_common_lifecycle_HOST_source_terms(self, sim, state, context):
        """Existing writable common HOST uploads and typed layout declarations.

        Independent sizes use the same original HOST model/count source as
        the constructor. No geometry regeneration/copy, physics or Tensor is
        performed; generic lifecycle snapshot/rollback bodies stay unchanged.
        """
        cc = sim._coupled_constraints
        coupled = [terms for group, terms in self._pieces if group == 'coupled']
        if len(coupled) != 1:
            raise SourcePlanIncomplete('PlaneSDF original coupled source missing')
        meta = dict(coupled[0].source_metadata)
        if meta['common_geometry'] is False:
            return None
        # This rejects other common rigid/HField branches rather than adding
        # a blanket common-CCD lifecycle route.
        self._sdf_route_source_terms(sim, context)
        if not cc._has_plane_convex_pairs or cc._common_ccd_hfield_mesh_requested or cc._common_ccd_rigid_requested:
            raise SourcePlanIncomplete('other common geometry HOST lifecycle source remains uncomposed')
        from .common_ccd_bridge import production_upload_sizes, production_ccd_layout
        b = state.batch_size
        if type(b) is not int or b < 1 or b != dict(context['selection_metadata'])['batch'] or b != cc.batch_size or b > cc.limits.max_batch:
            raise SourcePlanIncomplete('PlaneSDF common HOST source batch differs')
        sizes = production_upload_sizes(sim._mjmodel, cc.descriptor.mesh_hull, cc.descriptor.mesh_hull_info, b, int(cc.descriptor.npairs))
        layout = cc._common_ccd_layout
        keys, words = _original013_plane_common_layout_schema(layout)
        expected_work = production_ccd_layout(b, int(cc.descriptor.npairs), int(sim._mjmodel.opt.ccd_iterations))
        for key, value in expected_work.items():
            if key not in ('bytes_total', 'bytes_total_is_upper_bound') and layout[key] != value:
                raise SourcePlanIncomplete('PlaneSDF original common work layout differs: ' + key)
        if layout['total_words'] != sizes['hull']:
            raise SourcePlanIncomplete('PlaneSDF original common HOST extent differs')
        return (('_common_ccd_mesh_hull', (sizes['hull'],), 'float32'),
                ('_common_ccd_mesh_hull_info', (sizes['info'],), 'int32')), keys, words

    def _declare_full_restore_HOST_array_sources(self, sim, state, context):
        """Independent logical ndarray clone declarations, no value copies.

        The original selector graph and statistics only validate this source
        table. Python/container helpers and lifecycle custody remain OPEN.
        Unknown writable arrays reject; zero optional counts do not waive
        original mutable placeholder arrays or metadata-only rollback work.
        """
        import math
        import numpy as np
        from mujoco_metal.islands import IslandManager, IslandPartition
        from mujoco_metal.history import DeviceHistory
        from mujoco_metal.smooth_metal import MetalSmoothDynamics
        from mujoco_metal.coupled_constraints import MetalCoupledConstraints
        model, smooth, cc, islands, history = (sim._mjmodel, sim._smooth, sim._coupled_constraints, sim._islands, sim._history_program)
        counts, lowering = (dict(context['model_counts']), dict(context['lowering_counts']))
        b, nv, nb, nr, nt = (state.batch_size, counts['nv'], counts['nbody'], lowering['nr'], int(model.ntree))
        if (b < 1 or b != dict(context['selection_metadata'])['batch'] or
                b != cc.batch_size or b > sim._coupled_constraints.limits.max_batch or
                nv <= 0 or nr <= 0 or nt <= 0 or int(model.ntendon) != 0 or
                int(model.nhistory) != 0 or int(model.nu) != 0 or int(model.nsensor) != 0):
            raise SourcePlanIncomplete('HOST restore ndarray source branch not composed')
        if type(islands) is not IslandManager or type(islands.partition) is not IslandPartition or islands.model is not model or (islands.batch_size != b) or (islands.partition.ntree != nt) or (type(history) is not DeviceHistory) or (history.nhistory != 0) or (history.nu != 0) or (history.nsensordata != 0) or (history.batch_size != b):
            raise SourcePlanIncomplete('HOST restore island/history original source owner differs')
        if type(smooth) is not MetalSmoothDynamics or type(cc) is not MetalCoupledConstraints or smooth.ntree != nt or (smooth.ncomponent != nt) or (cc._solver_island_ntree != nt) or (cc._solver_island_nbody != nb):
            raise SourcePlanIncomplete('HOST restore rigid tree/component source selection differs')
        known, declared, spans = ({}, [], [])

        def declare(value, shape, dtype, label, *, model_alias=None):
            if any((type(n) is not int or n < 0 for n in shape)) or dtype not in ('bool', 'int32', 'float32'):
                raise SourcePlanIncomplete('HOST restore independent source shape/dtype invalid: ' + label)
            elements = math.prod(shape)
            width = 1 if dtype == 'bool' else 4
            size = elements * width
            if elements > (1 << 31) - 1 or type(value) is not np.ndarray or value.shape != shape or (value.dtype != np.dtype(dtype)) or (not value.dtype.isnative) or (not value.flags.c_contiguous) or (not value.flags.writeable) or (value.nbytes != size):
                raise SourcePlanIncomplete('HOST restore array differs from independent source declaration: ' + label)
            if id(value) in known:
                raise SourcePlanIncomplete('HOST restore source-distinct ndarray objects alias: ' + label)
            begin = int(value.ctypes.data)
            if size and any((begin < end and first < begin + size for first, end, _ in spans)):
                raise SourcePlanIncomplete('HOST restore source-distinct ndarray storage overlaps: ' + label)
            if model_alias is not None:
                original = getattr(model, model_alias)
                if type(original) is not np.ndarray or original.shape != shape or original.dtype != np.dtype(dtype) or (not original.flags.c_contiguous) or (int(original.ctypes.data) != begin):
                    raise SourcePlanIncomplete('HOST restore original compiled-model alias differs: ' + label)
            if size:
                spans.append((begin, begin + size, label))
            row = (label, shape, dtype, size, 'original_numpy_copy_C_order', model_alias)
            known[id(value)] = (value, row)
            declared.append(row)
        # Original DeviceState adoption copies these three immutable-byte
        # constructor defaults into writable HOST arrays; reset_model_history
        # then copies history once more. Declare the entire existing family.
        # This source selection remains the original zero-optional-state domain.
        if int(model.nhistory) != 0 or int(model.nuserdata) != 0 or int(model.npluginstate) != 0:
            raise SourcePlanIncomplete('adopted HOST default optional-state source not composed')
        for field in ('_history0', '_userdata0', '_plugin_state0'):
            value = getattr(state, field)
            if type(value) is not np.ndarray or value.shape != (0,) or value.dtype != np.dtype('float32') or not value.dtype.isnative or not value.flags.c_contiguous or value.nbytes != 0:
                raise SourcePlanIncomplete('original HOST default differs from zero-state source: ' + field)
            if value.flags.writeable:
                declare(value, (0,), 'float32', '_state.' + field)
        declare(islands.tree_asleep, (b, max(nt, 1)), 'bool', '_islands.tree_asleep')
        declare(islands._stationary_steps, (b, max(nt, 1)), 'int32', '_islands._stationary_steps')
        partition = islands.partition
        for name, shape in (('body_tree', (nb,)), ('dof_tree', (nv,)), ('tree_sleep_policy', (nt,))):
            declare(getattr(partition, name), shape, 'int32', '_islands.partition.' + name)
        if type(partition.tree_dof_length) is not list or len(partition.tree_dof_length) != nt:
            raise SourcePlanIncomplete('HOST restore tree DOF length source structure differs')
        for tree in range(nt):
            count = int(model.tree_dofnum[tree])
            if count < 0 or count > nv:
                raise SourcePlanIncomplete('HOST restore compiled tree DOF count invalid')
            declare(partition.tree_dof_length[tree], (count,), 'float32', '_islands.partition.tree_dof_length.' + str(tree))
        declare(history.entries, (0, 6), 'int32', '_history_program.entries')
        declare(history.reset_template, (0,), 'float32', '_history_program.reset_template')
        for name, shape in (('_tree_dofadr', (nt,)), ('_tree_dofnum', (nt,)), ('_tree_mass_offsets', (nt,)), ('_dof_treeid', (nv,)), ('_component_dof_offsets', (nt + 1,)), ('_component_dof_ids', (nv,)), ('_component_dofnum', (nt,)), ('_component_mass_offsets', (nt,)), ('_dof_component', (nv,)), ('_dof_local_index', (nv,))):
            declare(getattr(smooth, name), shape, 'int32', '_smooth.' + name)
        declare(smooth._effective_tendon_armature, (0,), 'float32', '_smooth._effective_tendon_armature')
        declare(cc._solver_island_row_metadata, (nr, 10), 'int32', '_coupled_constraints._solver_island_row_metadata')
        declare(cc._row_velocity_scales_cpu, (nr,), 'float32', '_coupled_constraints._row_velocity_scales_cpu')
        declare(cc._row_velocity_scales_low_cpu, (nr,), 'float32', '_coupled_constraints._row_velocity_scales_low_cpu')
        declare(cc._solver_island_dof_tree, (nv,), 'int32', '_coupled_constraints._solver_island_dof_tree', model_alias='dof_treeid')
        descriptor = cc.descriptor
        for name, dtype in (('ten_limited', 'int32'), ('ten_margin', 'float32'), ('ten_length0', 'float32'), ('ten_invweight0', 'float32'), ('ten_frictionloss', 'float32')):
            declare(getattr(descriptor, name), (1,), dtype, '_coupled_constraints.descriptor.' + name)
        common = self._plane_common_lifecycle_HOST_source_terms(sim, state, context)
        if common is not None:
            for field, shape, dtype in common[0]:
                declare(getattr(cc, field), shape, dtype, '_coupled_constraints.' + field)
        return (known, declared)

    def _full_restore_HOST_array_source_terms(self, sim, state, context, storage_plan, *, _source_arrays=None):
        visit = None
        try:
            known, declared = self._declare_full_restore_HOST_array_sources(sim, state, context) if _source_arrays is None else _source_arrays
            saved, stats = storage_plan
            seen_nodes, seen_arrays, rows = (set(), set(), [])

            def visit(node):
                if type(node) is not tuple or len(node) != 3:
                    raise SourcePlanIncomplete('HOST restore original selected node schema differs')
                if id(node) in seen_nodes:
                    return
                seen_nodes.add(id(node))
                kind, value, children = node
                if kind == 'array':
                    source = known.get(id(value))
                    if source is None or source[0] is not value or id(value) in seen_arrays:
                        raise SourcePlanIncomplete('HOST restore selected writable ndarray lacks an independent source declaration')
                    seen_arrays.add(id(value))
                    rows.append(source[1])
                elif kind in ('dict', 'record'):
                    if type(children) is not dict:
                        raise SourcePlanIncomplete('HOST restore original mapping structure differs')
                    for child in children.values():
                        visit(child)
                elif kind == 'sequence':
                    if type(children) is not list:
                        raise SourcePlanIncomplete('HOST restore original sequence structure differs')
                    for child in children:
                        visit(child)
                elif kind not in ('tensor', 'leaf'):
                    raise SourcePlanIncomplete('HOST restore unknown original selected node kind')
            for program, attributes, storage in saved:
                for node in storage.values():
                    visit(node)
            if seen_arrays != set(known):
                raise SourcePlanIncomplete('HOST restore declared source ndarray missing from original selector graph')
            source_clone_payload = sum((row[3] for row in rows))
            if type(stats['HOST_array_bytes']) is not int or stats['HOST_array_bytes'] != source_clone_payload:
                raise SourcePlanIncomplete('HOST restore observed selector bytes differ from independent source volume')
            return dict(source_complete=False, array_declarations=tuple(declared), selected_array_declarations=tuple(rows), source_array_clone_payload_bytes=source_clone_payload, all_selected_arrays_independently_declared=True, metadata_container_lifetime_complete=False, unknown_array_policy='reject-before-mutation')
        finally:
            visit = None

    def _full_restore_program_attribute_source_terms(self, sim, storage_plan=None):
        """Finite source site/field upper component, never a whole restore Plan.

        Source path tables, exact classes and constructor aliases declare the
        upper. Actual selector metadata validates membership only. This does
        not size nested containers, wrappers, allocators, helpers or errors.
        """
        import importlib
        declarations = {(unit, name): names for unit, name, names in _ORIGINAL013_RESTORE_PROGRAM_FIELDS}
        types = {(unit, name): getattr(importlib.import_module('mujoco_metal.' + unit), name) for unit, name in declarations}

        def at(path, nullable=False):
            value = sim
            for name in path:
                if value is None:
                    if nullable:
                        return None
                    raise SourcePlanIncomplete('restore source program parent is absent')
                attrs = object.__getattribute__(value, '__dict__')
                if name not in attrs:
                    if nullable:
                        return None
                    raise SourcePlanIncomplete('restore source program field is absent: ' + '.'.join(path))
                value = attrs[name]
            return value
        # Constructor source capacities, not an observed receiver shape, decide
        # whether these two programs exist. Keep the source site/field upper
        # unchanged and retain exact class/alias checks for every present site.
        context = self._constructor_source_context
        if type(context) is not tuple:
            raise SourcePlanIncomplete('restore constructor source context differs')
        context = dict(context)
        source_counts = context.get('lowering_counts')
        if (context.get('source_seal') != self.source_seal or
                type(source_counts) is not tuple):
            raise SourcePlanIncomplete('restore constructor source capacities missing')
        lowering = dict(source_counts)
        if (len(lowering) != len(source_counts) or
                set(lowering) != {'npairs', 'ncontacts_max', 'nr', 'nr_joint', 'neq'}):
            raise SourcePlanIncomplete('restore constructor source capacity schema differs')
        cc = at(('_coupled_constraints',))
        descriptor_type = getattr(importlib.import_module('mujoco_metal.coupled_constraints'),
                                  'CoupledConstraintDescriptor')
        if (type(cc) is not types['coupled_constraints', 'MetalCoupledConstraints'] or
                type(cc.descriptor) is not descriptor_type):
            raise SourcePlanIncomplete('restore original coupled source owner differs')
        absent_compaction_roots = []
        for field, count_name in (('_pair_compaction', 'npairs'),
                                  ('_slot_compaction', 'ncontacts_max')):
            expected = lowering[count_name]
            actual = getattr(cc.descriptor, count_name)
            if (type(expected) is not int or expected < 0 or
                    type(actual) is not int or actual != expected):
                raise SourcePlanIncomplete('restore compaction source capacity differs: ' + count_name)
            root = ('_coupled_constraints', field)
            program = at(root)
            if expected == 0:
                if program is not None:
                    raise SourcePlanIncomplete('restore zero-capacity source program must be absent: ' + field)
                absent_compaction_roots.append(root)
            elif program is None:
                raise SourcePlanIncomplete('restore source program exact type differs: ' + '.'.join(root))
        known = {}
        for path, unit, name, nullable in _ORIGINAL013_RESTORE_PROGRAM_SITES:
            # A zero-capacity root is exactly None, so its output path is not
            # traversed. No other nullable or program membership rule changes.
            if absent_compaction_roots and path[:2] in absent_compaction_roots:
                continue
            value = at(path, nullable)
            if value is None and nullable:
                continue
            if type(value) is not types[unit, name]:
                raise SourcePlanIncomplete('restore source program exact type differs: ' + '.'.join(path))
            allowed = declarations[unit, name]
            attrs = object.__getattribute__(value, '__dict__')
            if type(attrs) is not dict or len(attrs) > len(allowed) or any((type(key) is not str or len(key) > max((len(name) for name in allowed), default=0) or key not in allowed for key in attrs)):
                raise SourcePlanIncomplete('restore source program attributes exceed independent source schema: ' + '.'.join(path))
            previous = known.get(id(value))
            if previous is not None and previous[1:] != (unit, name, allowed):
                raise SourcePlanIncomplete('restore source program alias type/schema conflicts')
            known[id(value)] = (value, unit, name, allowed)
        for left, right in _ORIGINAL013_RESTORE_PROGRAM_ALIASES:
            value = at(left, True)
            if value is not None and value is not at(right):
                raise SourcePlanIncomplete('restore original constructor program alias differs')
        if storage_plan is None:
            return dict(source_complete=False, source_program_objects=known, source_program_site_upper=len(_ORIGINAL013_RESTORE_PROGRAM_SITES), source_attribute_entry_upper=sum((len(declarations[unit, name]) for path, unit, name, nullable in _ORIGINAL013_RESTORE_PROGRAM_SITES)), original_selector_not_called=True, HOST_helper_allocator_error_complete=False)
        saved, stats = storage_plan
        seen = set()
        for program, attributes, storage in saved:
            row = known.get(id(program))
            if row is None or row[0] is not program or id(program) in seen:
                raise SourcePlanIncomplete('restore lifecycle selected uncomposed or duplicate source program')
            seen.add(id(program))
            current = object.__getattribute__(program, '__dict__')
            if type(attributes) is not dict or type(storage) is not dict or set(attributes) != set(current) or any((attributes[key] is not current[key] for key in attributes)) or (not set(storage) <= set(attributes)):
                raise SourcePlanIncomplete('restore original program before-image selector differs')
        source_program_sites = len(_ORIGINAL013_RESTORE_PROGRAM_SITES)
        source_attribute_entries = sum((len(declarations[unit, name]) for path, unit, name, nullable in _ORIGINAL013_RESTORE_PROGRAM_SITES))
        return dict(source_complete=False, program_attribute_component_source_declared=True, source_program_site_upper=source_program_sites, source_attribute_entry_upper=source_attribute_entries, source_selected_attribute_root_upper=source_attribute_entries, source_program_snapshot_reference_slot_upper=3 * source_program_sites + 4 * source_attribute_entries, source_aliases_preserved=True, actual_selector_metadata_membership_only=True, Python_enum_forward_readset_required=True, nested_container_node_edge_and_type_grammar_complete=False, CPython_wrapper_helper_allocator_error_lifetime_complete=False, whole_entry_eligible=False, no_Plan_published=True)

    def _full_restore_profile_metadata_source_terms(self, sim, state, context):
        """Validate original integrated profile metadata from source templates.
    
            Existing metadata only; no original builder, Plan, Model, Simulation,
            PipelineStageSpec or Tensor is constructed by this source checker.
            Helper/error/allocator and whole restore readiness remain OPEN.
            """
        render = None
        try:
            import math
            from mujoco_metal.stepping import SteppingProfile, ExecutionPlan, PipelineStageSpec
            from mujoco_metal.capacity import primal_scratch_floats
            fields = dict(_ORIGINAL013_PROFILE_METADATA_FIELDS)
            ir = dict(_ORIGINAL013_PROFILE_METADATA_IR)
            upper = dict(_ORIGINAL013_PROFILE_METADATA_UPPER)
            counts, lowering, flags = (dict(context['model_counts']), dict(context['lowering_counts']), dict(context['selection_metadata']))
            if context['profile'] != 'integrated_euler_v1' or flags['passive_forces'] is not True or flags['coupled_constraints'] is not True:
                raise SourcePlanIncomplete('profile metadata source branch differs')
            for name in ('actuation', 'fixed_tendons', 'fluid_forces', 'sensor_query', 'euler_damping', 'component_mass', 'flex', 'sleep'):
                if flags[name] is not False:
                    raise SourcePlanIncomplete('profile metadata optional source not composed')
            model = sim._mjmodel
            for name in ('nu', 'na', 'neq', 'nmocap', 'ntendon', 'nflex', 'nsensor', 'nsensordata', 'nhistory', 'nuserdata', 'npluginstate'):
                if int(getattr(model, name)) != 0:
                    raise SourcePlanIncomplete('profile metadata optional source count differs')
            if not _original013_only_contact_overrides(model) or not _original013_only_collision_disableflags(model):
                raise SourcePlanIncomplete('profile metadata option source not composed')
            for name, value in counts.items():
                if type(value) is not int or not 0 <= value < 1 << 31 or int(getattr(model, name)) != value:
                    raise SourcePlanIncomplete('profile metadata compiled source count differs')
            for name in ('nr', 'nr_joint', 'npairs', 'ncontacts_max'):
                value = lowering[name]
                if type(value) is not int or not 0 <= value < 1 << 31:
                    raise SourcePlanIncomplete('profile metadata source lowering count differs')
            if (counts['nv'] <= 0 or counts['nbody'] <= 0 or
                    (lowering['npairs'] == 0 and lowering['ncontacts_max'] != 0)):
                raise SourcePlanIncomplete('profile metadata positive rigid source differs')
            nt = int(model.ntree)
            if not 0 < nt <= counts['nbody']:
                raise SourcePlanIncomplete('profile metadata tree source count differs')
            solver = int(model.opt.solver)
            debug = lowering['nr'] * lowering['nr'] + 7 * lowering['nr'] + primal_scratch_floats(counts['nv'], lowering['nr'], solver, nt, counts['nbody'])
            if type(debug) is not int or not 0 <= debug < 1 << 31:
                raise SourcePlanIncomplete('profile audit source decimal extent exceeds declared int32 layout')
            dt = float(model.opt.timestep)
            if not math.isfinite(dt) or dt <= 0:
                raise SourcePlanIncomplete('profile metadata source timestep differs')
            symbols = dict(bundled_plugins_present=bool(int(model.nplugin)), nq=counts['nq'], nv=counts['nv'], neq=0, nsensor=0, nsensordata=0, nr=lowering['nr'], nr_joint=lowering['nr_joint'], npairs=lowering['npairs'], ncontacts_max=lowering['ncontacts_max'], coupled_debug_stride=debug, timestep=dt, profile='integrated_euler_v1', passive_enabled=True, fluid_enabled=False, tendons_enabled=False, actuation_enabled=False, coupled_constraints_enabled=True, euler_damping_enabled=False)

            def render(node):
                tag = node[0]
                if tag == 'const':
                    return node[1]
                if tag == 'symbol':
                    return symbols[node[1]]
                if tag == 'seq':
                    return tuple((render(item) for item in node[1]))
                if tag == 'concat':
                    return tuple((item for part in node[1] for item in render(part)))
                if tag == 'if':
                    return render(node[2] if render(node[1]) else node[3])
                if tag == 'and':
                    return all((render(item) for item in node[1]))
                if tag == 'or':
                    return any((render(item) for item in node[1]))
                if tag == 'not':
                    return not render(node[1])
                if tag in ('gt', 'ne', 'eq', 'is_not'):
                    left, right = (render(node[1]), render(node[2]))
                    return left > right if tag == 'gt' else left != right if tag == 'ne' else left == right if tag == 'eq' else left is not right
                if tag == 'float':
                    return float(render(node[1]))
                if tag == 'bool':
                    return bool(render(node[1]))
                if tag == 'max':
                    return max((render(item) for item in node[1]))
                if tag == 'mul':
                    left, right = (render(node[1]), render(node[2]))
                    if type(left) is not int or type(right) is not int or (not 0 <= left < 1 << 31) or (not 0 <= right < 1 << 31):
                        raise SourcePlanIncomplete('profile source format integer operands differ')
                    return left * right
                if tag == 'decimal':
                    value = render(node[1])
                    if type(value) is not int or not 0 <= value < 1 << 31:
                        raise SourcePlanIncomplete('profile source formatted integer extent differs')
                    return str(value)
                if tag == 'text':
                    return ''.join((render(item) for item in node[1]))
                if tag in ('mapping', 'record'):
                    return (tag, tuple(((name, render(item)) for name, item in node[1])))
                raise SourcePlanIncomplete('uncomposed original profile metadata source expression')
            owners = {}
            distinct_records = set()
            distinct_audit = set()

            def retain(value):
                owners[id(value)] = value

            def mapping(value, names):
                self._restore_source_mapping_header(value, names)
                if type(value) is not dict or len(value) != len(names):
                    raise SourcePlanIncomplete('profile metadata exact source fields differ')

            def scalar(actual, expected):
                if type(actual) is not type(expected):
                    raise SourcePlanIncomplete('profile metadata source scalar type differs')
                if type(expected) is str and len(actual) != len(expected):
                    raise SourcePlanIncomplete('profile metadata source text extent differs')
                if actual != expected:
                    raise SourcePlanIncomplete('profile metadata source scalar value differs')

            def strings(actual, expected):
                if type(actual) is not tuple or len(actual) != len(expected):
                    raise SourcePlanIncomplete('profile metadata source string tuple arity differs')
                retain(actual)
                for value, source in zip(actual, expected):
                    scalar(value, source)
            profile = state.profile
            if type(profile) is not SteppingProfile or sim.profile is not profile:
                raise SourcePlanIncomplete('profile metadata original owner/type alias differs')
            attrs = object.__getattribute__(profile, '__dict__')
            mapping(attrs, fields['SteppingProfile'])
            for name, expected in (('name', 'integrated_euler_v1'), ('timestep', dt), ('nq', counts['nq']), ('nv', counts['nv']), ('passive_damping_enabled', True), ('implicit_euler_damping', False)):
                scalar(attrs[name], expected)
            for name, key in (('model_fingerprint', 'state_model_fingerprint'), ('descriptor_fingerprint', 'descriptor_fingerprint')):
                value = attrs[name]
                expected = context[key]
                if type(value) is not str or type(expected) is not str or len(value) != 64 or (len(expected) != 64) or any((c not in '0123456789abcdef' for c in value)):
                    raise SourcePlanIncomplete('profile metadata source SHA256 text differs')
                scalar(value, expected)
            joint_types = attrs['joint_types']
            if type(joint_types) is not tuple or len(joint_types) != counts['njnt']:
                raise SourcePlanIncomplete('profile metadata compiled joint tuple arity differs')
            retain(joint_types)
            for index, value in enumerate(joint_types):
                scalar(value, int(model.jnt_type[index]))
            # Exact original SteppingProfile source order: the immutable
            # override and builtin SDF descriptions follow the base prefix.
            extra_supported = ()
            import mujoco
            if int(model.opt.enableflags) & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE):
                extra_supported += ('pinned global contact overrides for margin, solref, solimp, and friction',)
            if int(model.nplugin):
                _original013_stateless_sdf_plugin_source(model, sim._bundled_plugin_model)
                extra_supported += ('MuJoCo 3.10 bundled bolt/bowl/gear/nut/torus SDF geom collision',)
            supported = ir['supported'][:3] + extra_supported + ir['supported'][3:]
            if len(supported) > upper['supported']:
                raise SourcePlanIncomplete('profile supported source tuple exceeds declared original branches')
            strings(attrs['supported'], supported)
            strings(attrs['irrelevant'], render(ir['irrelevant']))
            strings(attrs['rejected'], render(ir['rejected']))
            plan = attrs['execution_plan']
            if type(plan) is not ExecutionPlan:
                raise SourcePlanIncomplete('execution metadata source type differs')
            pa = object.__getattribute__(plan, '__dict__')
            mapping(pa, fields['ExecutionPlan'])
            scalar(pa['profile_name'], 'integrated_euler_v1')
            scalar(pa['timestep'], dt)
            for name in ('stages', 'on_demand_queries'):
                values = pa[name]
                if type(values) is not tuple or len(values) > upper[name]:
                    raise SourcePlanIncomplete('execution metadata tuple exceeds original source arity')
                expected = render(ir[name])
                if len(values) != len(expected):
                    raise SourcePlanIncomplete('execution metadata source record tuple arity differs')
                retain(values)
                for record, source in zip(values, expected):
                    if type(record) is not PipelineStageSpec or id(record) in distinct_records or source[0] != 'record':
                        raise SourcePlanIncomplete('execution metadata source-distinct record/type differs')
                    distinct_records.add(id(record))
                    retain(record)
                    ra = object.__getattribute__(record, '__dict__')
                    mapping(ra, fields['PipelineStageSpec'])
                    for field, value in source[1]:
                        if type(value) is tuple:
                            strings(ra[field], value)
                        else:
                            scalar(ra[field], value)
            audit = pa['buffer_audit']
            if type(audit) is not tuple or len(audit) > upper['buffer_audit']:
                raise SourcePlanIncomplete('execution metadata audit exceeds source arity')
            expected = render(ir['buffer_audit'])
            if len(audit) != len(expected):
                raise SourcePlanIncomplete('execution metadata audit source row arity differs')
            retain(audit)
            for row, source in zip(audit, expected):
                if source[0] != 'mapping' or id(row) in distinct_audit:
                    raise SourcePlanIncomplete('execution metadata source-distinct audit mapping differs')
                distinct_audit.add(id(row))
                names = tuple((name for name, value in source[1]))
                mapping(row, names)
                retain(row)
                for name, value in source[1]:
                    scalar(row[name], value)
            return dict(source_complete=False, profile_and_execution_metadata_source_validated=True, existing_metadata_objects=owners, source_stage_record_upper=upper['stages'] + upper['on_demand_queries'], source_audit_row_upper=upper['buffer_audit'], actual_lengths_not_bounds=True, original_builders_executed=False, original_metadata_classes_constructed=False, helper_wrapper_scalar_allocator_error_complete=False, whole_entry_eligible=False)
        finally:
            render = None

    def _constructor_catalog_scope(self, scope, sim, *, exited=False):
        from mujoco_metal.operation_ownership import Operation, OwnershipLedger
        from mujoco_metal.simulation import MetalSimulation
        from mujoco_metal.device_state import DeviceState
        if type(scope) is not Operation or type(scope._ledger) is not OwnershipLedger or type(sim) is not MetalSimulation or (type(sim._state) is not DeviceState) or (scope.name != 'construct') or (scope.parent is not None) or (scope._root is not scope) or (scope._plan is None) or (scope._plan.operation != 'construct') or (scope._plan.source_seal != self.source_seal) or (scope._ledger._plan_source is not self) or (scope._ledger._sim() is not sim) or (self.owner_ref() is not sim) or (self._state_ref() is not sim._state) or (scope._phases != {'construct_before_first_device'}) or (type(scope._serial) is not int) or (scope._serial <= 0):
            raise SourcePlanIncomplete('catalog has no exact original constructor source owner')
        if exited:
            if scope._active:
                raise SourcePlanIncomplete('catalog abort boundary is not an exited constructor')
        elif not scope._active:
            raise SourcePlanIncomplete('catalog publication needs active constructor')
        if not self._constructor_consumed or self._metadata is not None or self._staging is not None or (scope._plan.transfers != (('constructor_resident', 'resident'),)) or (scope._transferred != {'constructor_resident'}):
            raise SourcePlanIncomplete('catalog precedes original bind/transfer publication')

    def _constructor_catalog_binding_records(self, sim, blueprint, births, *, restore_births=None, adoption_source=None, step_bindings=None):
        """Capture only independently declared bindings, without data reads."""
        import weakref
        import torch
        from mujoco_metal.operation_ownership import TorchBackingAdapter
        by_role = {row.source_row[1]: row for row in births}
        if restore_births is None:
            restore_births = self._restore_publication_births(sim, blueprint)
        for born in restore_births:
            if type(born) is not Original013RestoreBirthRecord or born.constructor_role not in by_role:
                raise SourcePlanIncomplete('restore birth has no original layout role')
            by_role[born.constructor_role] = born
        if step_bindings is None:
            step_bindings = self._step_exchange_binding_records(sim, blueprint)
        for binding in step_bindings:
            by_role[binding.declaration[2]] = binding
        resident_roles = {}
        edges = {}
        for row in blueprint['published_resident_rows']:
            resident_roles.setdefault(row[1], []).append(row[2])
        for row in blueprint['published_view_rows'] + blueprint['published_exact_alias_rows']:
            edges.setdefault(row[1], []).append(row[2])
        resolved = {path: tuple(dict.fromkeys(roles)) for path, roles in resident_roles.items()}
        pending = set(edges) - set(resolved)
        while pending:
            ready = tuple((path for path in pending if all((owner in resolved for owner in edges[path]))))
            if not ready:
                break
            for path in ready:
                roles = set()
                for owner in edges[path]:
                    roles.update(resolved[owner])
                resolved[path] = tuple(sorted(roles))
            pending.difference_update(ready)

        def source_roles(path):
            if path not in resolved:
                raise SourcePlanIncomplete('catalog Tensor source alias/view cycle or missing resident root')
            return resolved[path]

        def at(path):
            # Original apply_lifecycle preserves these live roots and every
            # State Tensor; all other published paths come from fresh. This
            # resolves actual pre-mutation objects, never a proxy simulation
            # or an inferred backing. The ordinary constructor path is exact.
            value = sim if adoption_source is None or path[0] in _ORIGINAL013_BINDING_ADOPTION_KEEP_ROOTS else adoption_source
            for key in path:
                value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
            return value

        def tensor_metadata(value, roles):
            if not isinstance(value, torch.Tensor) or not roles:
                raise SourcePlanIncomplete('catalog Tensor binding has no declared source resident origin')
            token, size, device = TorchBackingAdapter.observe(value, placeholder=True)
            for role in roles:
                born = by_role.get(role)
                if born is None or (token, size, device) != (born.backing_token, born.backing_bytes, born.device):
                    raise SourcePlanIncomplete('catalog published backing differs from its actual source birth')
            return (token, size, device, tuple(value.shape), tuple(value.stride()), int(value.storage_offset()))
        records = []
        for kind, rows in (('resident', blueprint['published_resident_rows']), ('view', blueprint['published_view_rows'])):
            for row in rows:
                value = at(row[1])
                owner = None if kind == 'resident' else at(row[2])
                roles = (row[2],) if kind == 'resident' else source_roles(row[2])
                token, size, device, shape, strides, offset = tensor_metadata(value, roles)
                if shape != row[3] or str(value.dtype) != 'torch.' + row[4] or offset != row[5] or (size != row[6]) or (device != 'mps:0') or (row[7] == 'contiguous' and (not value.is_contiguous())) or (row[7] == 'exact_strides' and strides != row[8]):
                    raise SourcePlanIncomplete('catalog actual published layout differs from independent source')
                if owner is not None:
                    owner_token, owner_size, owner_device = TorchBackingAdapter.observe(owner, placeholder=True)
                    if (token, size, device) != (owner_token, owner_size, owner_device):
                        raise SourcePlanIncomplete('catalog actual view differs from declared owner backing')
                records.append(Original013ConstructorBindingRecord(kind, row, weakref.ref(value), None if owner is None else weakref.ref(owner), type(value), token, size, device, shape, strides, offset))
        for row in blueprint['published_exact_alias_rows']:
            value, owner = (at(row[1]), at(row[2]))
            if value is not owner:
                raise SourcePlanIncomplete('catalog exact alias differs from original source')
            if isinstance(value, torch.Tensor):
                metadata = tensor_metadata(value, source_roles(row[2]))
            else:
                metadata = (None, None, None, None, None, None)
            try:
                value_ref, owner_ref = (weakref.ref(value), weakref.ref(owner))
            except TypeError as error:
                raise SourcePlanIncomplete('catalog nonweak exact-alias source domain not composed') from error
            records.append(Original013ConstructorBindingRecord('exact_alias', row, value_ref, owner_ref, type(value), *metadata))
        return tuple(records)

    def _stage_model_adoption_catalog(self, scope, sim, fresh, provider):
        """Compose existing birth/catalog records through the original keep set.

        This source component grants no admission. Every carried birth keeps
        its original source row, slot, storage key and weak Tensor reference;
        a differing old/new declaration is rejected, never relabeled to fit.
        State/scratch publication records retain their actual producing
        operation and serial. Only their current model epoch is advanced.
        """
        import weakref
        from dataclasses import replace
        self._model_adoption_cross_owner_source_terms(scope, sim, fresh)
        source = fresh._original013_ownership._plan_source
        if (provider is source or provider is self or type(provider) is not type(self) or
                provider.owner_ref() is not sim or provider._state_ref() is not sim._state or
                provider._pieces is not source._pieces or
                provider._constructor_source_context is not source._constructor_source_context):
            raise SourcePlanIncomplete('adoption catalog needs the exact detached rebased fresh provider')
        self._check_original013_constructor_birth_catalog(sim)
        source._check_original013_constructor_birth_catalog(fresh)
        context = dict(source._constructor_source_context)
        blueprint = source._constructor_publication_catalog_source_terms(context)
        keep = _ORIGINAL013_BINDING_ADOPTION_KEEP_ROOTS
        for row in blueprint['published_view_rows'] + blueprint['published_exact_alias_rows']:
            if (row[1][0] in keep) != (row[2][0] in keep):
                raise SourcePlanIncomplete('original adoption cross-owner alias requires source composition')
        resident_paths = {}
        for row in blueprint['published_resident_rows']:
            resident_paths.setdefault(row[2], set()).add(row[1])
        old_catalog = self._original013_constructor_birth_catalog_state[1]
        fresh_catalog = source._original013_constructor_birth_catalog_state[1]
        old_births = {row.source_row[1]: row for row in old_catalog.births}
        fresh_births = {row.source_row[1]: row for row in fresh_catalog.births}
        births = []
        for index, row in enumerate(blueprint['planned_callback_birth_rows']):
            paths = resident_paths.get(row[1], ())
            origins = {path[0] in keep for path in paths}
            if len(origins) > 1:
                raise SourcePlanIncomplete('one original source resident has mixed adoption origins')
            carried = origins == {True}
            born = (old_births if carried else fresh_births).get(row[1])
            if born is None and not paths:
                # The constructor catalog preserves actual callback births,
                # including conditionally unmaterialized temporary slots.
                continue
            if (type(born) is not Original013ConstructorBirthRecord or
                    born.slot != index or born.source_row != row):
                raise SourcePlanIncomplete('adoption cannot reuse a changed original source birth declaration')
            births.append(born)
        births = tuple(births)
        publication = self._original013_restore_publication
        carried = () if publication is None else tuple(
            born for born in self._restore_publication_births(sim,
                self._constructor_publication_catalog_source_terms(dict(self._constructor_source_context)))
            if born.path[0] in keep)
        old_exchange = self._original013_step_exchange
        exchanged = self._step_exchange_binding_records(sim,
            self._constructor_publication_catalog_source_terms(dict(self._constructor_source_context)))
        bindings = provider._constructor_catalog_binding_records(
            sim, blueprint, births, restore_births=carried, adoption_source=fresh,
            step_bindings=exchanged)
        provider._original013_step_exchange = None if old_exchange is None else replace(
            old_exchange, binding_model_fingerprint=context['state_model_fingerprint'],
            binding_profile_fingerprint=context['state_profile_fingerprint'])
        if publication is not None:
            provider._original013_restore_publication = replace(
                publication, model_fingerprint=context['state_model_fingerprint'],
                profile_fingerprint=context['state_profile_fingerprint'],
                births=carried, bindings=bindings)
        else:
            provider._original013_restore_publication = None
        source_rows = tuple(blueprint[key] for key in (
            'planned_callback_birth_rows', 'published_resident_rows',
            'published_view_rows', 'published_exact_alias_rows'))
        catalog = Original013ConstructorBirthCatalog(
            self.source_seal, weakref.ref(provider), weakref.ref(sim),
            weakref.ref(sim._state), weakref.ref(scope), scope._serial,
            context['state_model_fingerprint'], context['state_profile_fingerprint'],
            context['descriptor_fingerprint'], source_rows, births, bindings)
        provider._original013_constructor_birth_catalog_state = ('staged', catalog)
        return dict(source_complete=False, actual_old_fresh_birth_records_preserved=True,
                    actual_carried_scratch_publication_origin_preserved=True,
                    hybrid_catalog_staged_before_original_writes=True,
                    native_adoption_or_error_qualified=False, whole_entry_eligible=False)

    def _commit_model_adoption_catalog(self, scope, sim):
        from .operation_ownership import PreparedAdoption
        receipt = scope._prepared_adoption
        current = self._original013_constructor_birth_catalog_state
        if (not scope._active or scope.name != 'replace_model' or scope.parent is not None or
                scope._root is not scope or scope._unknown_prefix or
                type(receipt) is not PreparedAdoption or receipt.provider is not self or
                receipt.owner_ref() is not sim or scope._ledger._sim() is not sim or
                scope._ledger._plan_source is not scope._adoption_old_provider or
                type(current) is not tuple or current[0] != 'staged' or
                current[1].operation_ref() is not scope or
                current[1].operation_serial != scope._serial):
            raise SourcePlanIncomplete('adoption catalog commit has no exact prepared source origin')
        self._check_original013_constructor_birth_catalog(sim, _staged=True)
        self._original013_constructor_birth_catalog_state = ('published_ready', current[1])

    def _stage_original013_constructor_birth_catalog(self, scope, sim, published):
        """Stage records from the original publication selection.

        Source-only caller joining grants no native admission or queue health.
        Complete helper/allocator/error and runtime proof remain required.
        """
        import weakref
        self._constructor_catalog_scope(scope, sim)
        if scope._unknown_prefix or scope._child_incomplete or scope._children != scope._finished_children or (self._original013_constructor_birth_catalog_state != ('empty', None)):
            raise SourcePlanIncomplete('catalog staging has no healthy unused source state')
        context = dict(self._constructor_source_context or ())
        if context.get('state_model_fingerprint') != sim._state._model_fingerprint or context.get('state_profile_fingerprint') != sim._state._profile_fingerprint or context.get('descriptor_fingerprint') != sim._state.profile.descriptor_fingerprint:
            raise SourcePlanIncomplete('catalog original constructor epoch differs')
        blueprint = self._constructor_publication_catalog_source_terms(context)
        rows = blueprint['planned_callback_birth_rows']
        if tuple(((row[1], row[5]) for row in rows)) != scope._plan.creations or tuple(((row[2], row[3], row[4]) for row in rows)) != scope._plan.creation_layouts:
            raise SourcePlanIncomplete('catalog independent source table differs from admitted Plan')
        used = scope._used
        if type(used) is not set or len(used) > len(rows) or any((type(i) is not int or i < 0 or i >= len(rows) for i in used)):
            raise SourcePlanIncomplete('catalog consumed source slot domain differs')
        for mapping in (scope._created_slots, scope._created_object_refs, scope._created_fresh):
            if type(mapping) is not dict or len(mapping) != len(used) or set(mapping) != used:
                raise SourcePlanIncomplete('catalog source birth maps differ from consumed slots')
        births = []
        for index in sorted(used):
            identity = scope._created_slots[index]
            reference = scope._created_object_refs[index]
            novel = scope._created_fresh[index]
            if type(identity) is not tuple or len(identity) != 3 or identity[1:] != (rows[index][5], rows[index][4]) or (type(reference) is not weakref.ReferenceType) or (type(novel) is not bool):
                raise SourcePlanIncomplete('catalog original consumed birth identity/layout differs')
            births.append(Original013ConstructorBirthRecord(index, rows[index], identity[0], identity[1], identity[2], reference, novel))
        births = tuple(births)
        bindings = self._constructor_catalog_binding_records(sim, blueprint, births)
        if type(published) is not ConstructorOwners or type(published.tensors) is not tuple or published.unresolved_python_owners or (len(published.tensors) > blueprint['published_binding_source_upper']):
            raise SourcePlanIncomplete('catalog original published selection exceeds independent binding grammar')
        expected = {id(row.value_ref()) for row in bindings if row.backing_token is not None}
        actual = {id(value) for value in published.tensors}
        if len(actual) != len(published.tensors) or actual != expected:
            raise SourcePlanIncomplete('catalog source bindings do not cover original published Tensor objects')
        source_rows = tuple((blueprint[key] for key in ('planned_callback_birth_rows', 'published_resident_rows', 'published_view_rows', 'published_exact_alias_rows')))
        catalog = Original013ConstructorBirthCatalog(self.source_seal, weakref.ref(self), weakref.ref(sim), weakref.ref(sim._state), weakref.ref(scope), scope._serial, context['state_model_fingerprint'], context['state_profile_fingerprint'], context['descriptor_fingerprint'], source_rows, births, bindings)
        self._original013_constructor_birth_catalog_state = ('staged', catalog)
        return dict(source_complete=False, catalog_staged=True, original_publication_argument_source_joined=True, opaque_SDK_ownership_complete=False, mutation_authority_issued=False, whole_entry_eligible=False)

    def _check_original013_constructor_birth_catalog(self, sim, *, _staged=False):
        import weakref
        from mujoco_metal.simulation import MetalSimulation
        from mujoco_metal.device_state import DeviceState
        if type(sim) is not MetalSimulation or type(sim._state) is not DeviceState:
            raise SourcePlanIncomplete('constructor catalog current source class differs')
        state = self._original013_constructor_birth_catalog_state
        if type(state) is not tuple or len(state) != 2 or state[0] != ('staged' if _staged else 'published_ready') or (type(state[1]) is not Original013ConstructorBirthCatalog):
            raise SourcePlanIncomplete('constructor catalog is not in the required publication state')
        catalog = state[1]
        context = dict(self._constructor_source_context or ())
        if any((type(reference) is not weakref.ReferenceType for reference in (catalog.provider_ref, catalog.simulation_ref, catalog.state_ref, catalog.operation_ref))):
            raise SourcePlanIncomplete('constructor catalog source weak-reference schema differs')
        if catalog.source_seal != self.source_seal or catalog.provider_ref() is not self or catalog.simulation_ref() is not sim or (catalog.state_ref() is not sim._state) or (self.owner_ref() is not sim) or (self._state_ref() is not sim._state) or (type(catalog.operation_ref) is not weakref.ReferenceType) or (type(catalog.operation_serial) is not int) or (catalog.operation_serial <= 0) or ((catalog.model_fingerprint, catalog.profile_fingerprint, catalog.descriptor_fingerprint) != (sim._state._model_fingerprint, sim._state._profile_fingerprint, sim._state.profile.descriptor_fingerprint)):
            raise SourcePlanIncomplete('constructor catalog source/current owner epoch differs')
        blueprint = self._constructor_publication_catalog_source_terms(context)
        source_rows = tuple((blueprint[key] for key in ('planned_callback_birth_rows', 'published_resident_rows', 'published_view_rows', 'published_exact_alias_rows')))
        if type(catalog.source_rows) is not tuple or catalog.source_rows != source_rows or type(catalog.births) is not tuple or (len(catalog.births) > len(source_rows[0])) or (type(catalog.bindings) is not tuple) or (len(catalog.bindings) > blueprint['published_binding_source_upper']):
            raise SourcePlanIncomplete('constructor catalog independent source grammar differs')
        seen = set()
        for born in catalog.births:
            if type(born) is not Original013ConstructorBirthRecord or type(born.slot) is not int or born.slot < 0 or (born.slot >= len(source_rows[0])) or (born.slot in seen) or (type(born.source_row) is not tuple) or (born.source_row != source_rows[0][born.slot]) or ((born.backing_bytes, born.device) != (born.source_row[5], born.source_row[4])) or (type(born.tensor_ref) is not weakref.ReferenceType) or (type(born.ledger_local_novel) is not bool):
                raise SourcePlanIncomplete('constructor catalog immutable birth source differs')
            seen.add(born.slot)
        current = self._constructor_catalog_binding_records(sim, blueprint, catalog.births)
        if len(current) != len(catalog.bindings):
            raise SourcePlanIncomplete('constructor catalog binding arity differs')
        publication = self._original013_restore_publication
        expected_bindings = self._catalog_expected_binding_records(sim, blueprint)
        if len(expected_bindings) != len(current):
            raise SourcePlanIncomplete('restore publication binding arity changed')
        for expected, actual in zip(expected_bindings, current):
            if type(expected) is not Original013ConstructorBindingRecord or type(expected.value_ref) is not weakref.ReferenceType or (expected.owner_ref is not None and type(expected.owner_ref) is not weakref.ReferenceType) or (expected.kind != actual.kind) or (expected.declaration != actual.declaration) or (expected.value_ref() is None) or (expected.value_ref() is not actual.value_ref()) or ((None if expected.owner_ref is None else expected.owner_ref()) is not (None if actual.owner_ref is None else actual.owner_ref())) or ((expected.value_type, expected.backing_token, expected.backing_bytes, expected.device, expected.shape, expected.strides, expected.storage_offset) != (actual.value_type, actual.backing_token, actual.backing_bytes, actual.device, actual.shape, actual.strides, actual.storage_offset)):
                raise SourcePlanIncomplete('constructor catalog current object/view/full backing changed')
        return dict(source_complete=False, declared_catalog_bindings_matched=True, origin_scope_active_required=False, native_value_or_alias_or_completion_proof=False, mutation_authority_issued=False, whole_entry_eligible=False)

    def _commit_original013_constructor_birth_catalog(self, scope, sim):
        self._constructor_catalog_scope(scope, sim)
        state = self._original013_constructor_birth_catalog_state
        if scope._unknown_prefix or scope._child_incomplete or scope._children != scope._finished_children or (type(state) is not tuple) or (len(state) != 2) or (state[0] != 'staged') or (type(state[1]) is not Original013ConstructorBirthCatalog) or (state[1].operation_ref() is not scope) or (state[1].operation_serial != scope._serial):
            raise SourcePlanIncomplete('catalog commit does not own the exact staged source operation')
        self._check_original013_constructor_birth_catalog(sim, _staged=True)
        self._original013_constructor_birth_catalog_state = ('metadata_committed', state[1])
        return dict(source_complete=False, catalog_metadata_committed=True, mutation_authority_issued=False, whole_entry_eligible=False)

    def _abort_original013_constructor_birth_catalog(self, scope, sim):
        state = self._original013_constructor_birth_catalog_state
        if type(state) is not tuple or len(state) != 2 or state[0] not in ('staged', 'published', 'metadata_committed', 'published_ready') or (type(state[1]) is not Original013ConstructorBirthCatalog) or (state[1].operation_ref() is not scope) or (state[1].operation_serial != scope._serial) or (state[1].provider_ref() is not self) or (state[1].simulation_ref() is not sim):
            raise SourcePlanIncomplete('catalog abort is not the exact constructor metadata origin')
        self._original013_constructor_birth_catalog_state = ('invalid', None)
        self._constructor_catalog_scope(scope, sim, exited=not scope._active)
        return dict(source_complete=False, catalog_metadata_invalidated=True, native_custody_retired=False, physical_rollback_qualified=False, mutation_authority_issued=False, whole_entry_eligible=False)

    def _constructor_publication_catalog_source_terms(self, context):
        """Compile independent callback-birth and published-binding grammar.

        Unjoined blueprint only. It reads immutable source pieces, never
        observes current owners, issues a catalog or constructs a Plan.
        """
        import math
        if type(context) is not dict or self._constructor_source_context is None or context != dict(self._constructor_source_context) or (context.get('source_seal') != self.source_seal) or (context.get('profile') != 'integrated_euler_v1') or (context.get('device') != 'mps'):
            raise SourcePlanIncomplete('constructor catalog needs unchanged original source context')
        if type(self._pieces) is not tuple or any((type(row) is not tuple or len(row) != 2 for row in self._pieces)):
            raise SourcePlanIncomplete('constructor catalog original pieces differ')
        pieces = dict(self._pieces)
        kinds = {'state': StateConstructorTerms, 'direct': ConstructorDirectTerms, 'core': ConstructorCoreProgramTerms, 'nested': ConstructorSmoothPassiveTerms, 'coupled': ConstructorCoupledTerms, 'energy': ConstructorEnergyTerms, 'component': ConstructorComponentTerms, 'implicit': ConstructorImplicitTerms, 'secondary': ConstructorSecondaryTerms, 'sensors': ConstructorSensorTerms, 'flex': ConstructorFlexTerms}
        if not _original013_constructor_coupled_selected(context):
            del kinds['coupled']
        if len(pieces) != len(self._pieces) or set(pieces) != set(kinds):
            raise SourcePlanIncomplete('constructor catalog source group domain not composed')
        widths = {'float32': 4, 'int32': 4, 'float64': 8, 'int64': 8, 'uint8': 1, 'bool': 1}

        def path(value):
            if type(value) is not tuple or not value or any((type(k) not in (str, int) or (type(k) is str and (not k)) or (type(k) is int and k < 0) for k in value)):
                raise SourcePlanIncomplete('constructor catalog independent source path differs')
            return value

        def rooted(group, value):
            return ('_state',) + path(value) if group == 'state' else path(value)

        def layout(shape, dtype, size):
            if type(shape) is not tuple or any((type(n) is not int or n < 0 for n in shape)) or dtype not in widths or (type(size) is not int) or (size < 0) or (math.prod(shape) > (1 << 31) - 1):
                raise SourcePlanIncomplete('constructor catalog source layout domain differs')
        births = []
        residents = []
        views = []
        aliases = []
        roles = set()
        schemas = {row[0]: row[1:] for row in _ORIGINAL013_CONSTRUCTOR_CATALOG_GROUP_SCHEMA}
        for group, terms in self._pieces:
            kind, pending_field, alias_field, view_kind = schemas[group]
            if type(terms) is not kinds[group] or terms.device != 'mps' or type(terms.residents) is not tuple:
                raise SourcePlanIncomplete('constructor catalog original term class/device differs')
            pending = () if pending_field is None else getattr(terms, pending_field)
            if type(pending) is not tuple:
                raise SourcePlanIncomplete('constructor catalog original pending source differs')
            for source_kind, sequence in (('resident', terms.residents), ('pending', pending)):
                for term in sequence:
                    if type(term) is not (StateConstructorTerm if group == 'state' else ConstructorDirectTerm) or type(term.role) is not str or (not term.role.startswith('constructor.')) or (term.role in roles):
                        raise SourcePlanIncomplete('constructor catalog source role/class missing or repeated')
                    layout(term.shape, term.dtype, term.payload_bytes)
                    if type(term.elements) is not int or term.elements != math.prod(term.shape) or term.payload_bytes != term.elements * widths[term.dtype]:
                        raise SourcePlanIncomplete('constructor catalog source extent differs')
                    roles.add(term.role)
                    births.append((group, term.role, term.shape, term.dtype, 'mps:0', term.payload_bytes, source_kind))
                    if source_kind == 'resident':
                        residents.append((group, rooted(group, term.path), term.role, term.shape, term.dtype, 0, term.payload_bytes, 'contiguous', None))
            if view_kind is not None:
                if type(terms.views) is not tuple:
                    raise SourcePlanIncomplete('constructor catalog view source differs')
                for view in terms.views:
                    if view_kind == 'strided_tuple6':
                        if type(view) is not tuple or len(view) != 6:
                            raise SourcePlanIncomplete('constructor catalog strided view source differs')
                        p, owner, shape, strides, offset, size = view
                        dtype = 'float32'
                        policy = 'exact_strides'
                    else:
                        if type(view) is not ConstructorBackingView:
                            raise SourcePlanIncomplete('constructor catalog backing view source class differs')
                        p, owner, shape, dtype, offset, size = (view.path, view.owner_path, view.shape, view.dtype, view.storage_offset, view.backing_bytes)
                        strides = None
                        policy = 'contiguous'
                    layout(shape, dtype, size)
                    if type(offset) is not int or offset < 0 or offset > (1 << 31) - 1 or (policy == 'exact_strides' and (type(strides) is not tuple or len(strides) != len(shape) or any((type(n) is not int or n < 0 for n in strides)))):
                        raise SourcePlanIncomplete('constructor catalog source view index domain differs')
                    views.append((group, rooted(group, p), rooted(group, owner), shape, dtype, offset, size, policy, strides))
            if alias_field is not None:
                source_aliases = getattr(terms, alias_field)
                if type(source_aliases) is not tuple:
                    raise SourcePlanIncomplete('constructor catalog alias source differs')
                for row in source_aliases:
                    if type(row) is not tuple or len(row) != 2:
                        raise SourcePlanIncomplete('constructor catalog source alias pair differs')
                    aliases.append((group, rooted(group, row[0]), rooted(group, row[1])))
        return dict(source_complete=False, row_schema=_ORIGINAL013_CONSTRUCTOR_CATALOG_ROW_SCHEMA, planned_callback_birth_rows=tuple(births), published_resident_rows=tuple(residents), published_view_rows=tuple(views), published_exact_alias_rows=tuple(aliases), callback_birth_slot_source_upper=len(births), published_binding_source_upper=len(residents) + len(views) + len(aliases), observed_volumes_used_as_bounds=False, actual_catalog_issued=False, source_plan_table_match_verified=False, pending_temporary_liveness_required=False, post_constructor_energy_births_composed=False, backend_internal_allocations_composed=False, HOST_allocator_error_lifetime_complete=False, complete_operation_peak=False, native_backing_alias_complete=False, mutation_authority_issued=False, whole_entry_eligible=False)

    def _model_adoption_cross_owner_source_terms(self, scope, sim, fresh):
        """Check bounded source receiver/callback metadata before preparation.

        Unjoined component; it grants no mutation authority and checks no
        numerical data or native backing alias/liveness/completion.
        """
        import types
        from mujoco_metal.operation_ownership import Operation, OwnershipLedger
        from mujoco_metal.simulation import MetalSimulation
        from mujoco_metal.device_state import DeviceState
        from mujoco_metal.capacity import CapacityLimits
        if type(scope) is not Operation or not scope._active or scope.name != 'replace_model' or (scope._root is not scope) or (scope.parent is not None) or (scope._plan is None) or (scope._plan.source_seal != self.source_seal) or (scope._ledger._plan_source is not self) or (scope._ledger._sim() is not sim) or (scope._phases != {'replace_model'}) or scope._unknown_prefix or (scope._prepared_adoption is not None):
            raise SourcePlanIncomplete('cross-owner metadata needs exact active pre-adoption phase')
        if type(sim) is not MetalSimulation or type(fresh) is not MetalSimulation or fresh is sim or (type(sim._state) is not DeviceState) or (type(fresh._state) is not DeviceState) or (fresh._state is sim._state) or (self.owner_ref() is not sim) or (self._state_ref() is not sim._state):
            raise SourcePlanIncomplete('cross-owner original simulation/State owners differ')
        ledger = vars(fresh).get('_original013_ownership')
        if type(ledger) is not OwnershipLedger or ledger is scope._ledger or ledger._sim() is not fresh or (ledger._seal != self.source_seal) or (ledger._device != scope._ledger._device):
            raise SourcePlanIncomplete('cross-owner fresh ledger owner/seal differs')
        source = ledger._plan_source
        if type(source) is not type(self) or source is self or source.source_seal != self.source_seal or (source.owner_ref() is not fresh) or (source._state_ref() is not fresh._state):
            raise SourcePlanIncomplete('cross-owner fresh source differs')
        for provider, owner in ((self, sim), (source, fresh)):
            context = dict(provider._constructor_source_context or ())
            if not provider._constructor_consumed or provider._metadata is not None or provider._staging is not None or (context.get('source_seal') != self.source_seal) or (context.get('profile') != 'integrated_euler_v1') or (context.get('device') != 'mps') or (dict(context['selection_metadata']).get('sleep') is not False) or (getattr(owner, '_sleep_schedule', None) is not None):
                raise SourcePlanIncomplete('cross-owner publication/no-sleep source branch not composed')
        if fresh.limits is not sim.limits or (sim.limits is not None and type(sim.limits) is not CapacityLimits):
            raise SourcePlanIncomplete('cross-owner original unchanged Limits sharing differs')
        old_terms = self._full_restore_program_attribute_source_terms(sim)
        fresh_terms = source._full_restore_program_attribute_source_terms(fresh)
        old_known = old_terms['source_program_objects']
        fresh_known = fresh_terms['source_program_objects']
        if sim.limits is not None:
            attrs = object.__getattribute__(sim.limits, '__dict__')
            if type(attrs) is not dict or len(attrs) != len(_ORIGINAL013_ADOPTION_LIMIT_SCALARS) or any((name not in attrs for name, nullable in _ORIGINAL013_ADOPTION_LIMIT_SCALARS)):
                raise SourcePlanIncomplete('cross-owner original Limits scalar schema differs')
            for name, nullable in _ORIGINAL013_ADOPTION_LIMIT_SCALARS:
                value = attrs[name]
                if type(value) is not int and (not (nullable and value is None)):
                    raise SourcePlanIncomplete('cross-owner builtin Limits scalar source not composed')

        def at(owner, path):
            value = owner
            for key in path:
                attrs = object.__getattribute__(value, '__dict__')
                if type(attrs) is not dict or key not in attrs:
                    raise SourcePlanIncomplete('cross-owner mutable receiver source path missing')
                value = attrs[key]
            return value
        for path in _ORIGINAL013_ADOPTION_MUTABLE_RECEIVER_PATHS:
            old = at(sim, path)
            new = at(fresh, path)
            if id(old) not in old_known or old_known[id(old)][0] is not old or id(new) not in fresh_known or (fresh_known[id(new)][0] is not new) or (id(new) in old_known) or (id(old) in fresh_known):
                raise SourcePlanIncomplete('cross-owner mutable receiver is uncomposed or shared')
        ctor = MetalSimulation.__init__.__code__
        for owner in (sim, fresh):
            for field, name, freevars in _ORIGINAL013_ADOPTION_STATE_CALLBACKS:
                codes = tuple((code for code in ctor.co_consts if type(code) is types.CodeType and code.co_name == name))
                callback = object.__getattribute__(owner._state, '__dict__').get(field)
                if len(codes) != 1 or type(callback) is not types.FunctionType or callback.__code__ is not codes[0] or (callback.__code__.co_freevars != freevars) or (freevars != ('self',)) or (callback.__closure__ is None) or (len(callback.__closure__) != 1) or (callback.__closure__[0].cell_contents is not owner):
                    raise SourcePlanIncomplete('cross-owner original State callback code/closure differs: ' + field)
        return dict(source_complete=False, existing_namespace_membership_component_reused=True, declared_mutable_receiver_metadata_checked=True, original_State_callback_code_closure_checked=True, unchanged_Limits_identity_checked=True, optional_scheduler_composed=False, native_backing_alias_complete=False, retained_export_and_transitive_alias_complete=False, native_birth_and_value_equivalence_verified=False, HOST_helper_allocator_error_complete=False, actual_completion_and_error_verified=False, journal_implemented=False, representation_change_implemented=False, mutation_authority_issued=False, whole_entry_eligible=False)

    def _model_adoption_field_source_terms(self, context):
        """Declare prospective adoption field origins; never authorize writes.

        Unjoined source component. Strong reference slot count bounds only
        declared root metadata, not actual namespace membership or a peak.
        Existing original copies, provider transition and witnesses are unchanged.
        """
        import math
        if type(context) is not dict or self._constructor_source_context is None or context != dict(self._constructor_source_context) or (context.get('source_seal') != self.source_seal):
            raise SourcePlanIncomplete('adoption field source needs unchanged independent constructor context')
        if context.get('profile') != 'integrated_euler_v1' or context.get('device') != 'mps':
            raise SourcePlanIncomplete('adoption field source profile/device not composed')
        if type(self._pieces) is not tuple or any((type(row) is not tuple or len(row) != 2 for row in self._pieces)):
            raise SourcePlanIncomplete('adoption field source pieces differ')
        pieces = dict(self._pieces)
        if len(pieces) != len(self._pieces) or 'state' not in pieces or type(pieces['state']) is not StateConstructorTerms or (pieces['state'].device != 'mps') or (type(pieces['state'].residents) is not tuple):
            raise SourcePlanIncomplete('adoption independent State source missing or repeated')
        manifest = dict(_ORIGINAL013_ADOPTION_FIELD_SOURCE_MANIFEST)
        updated_paths = manifest['inplace_updated_old_state_paths']
        widths = {'float32': 4, 'int32': 4}
        seen = set()
        rows = []
        for term in pieces['state'].residents:
            if type(term) is not StateConstructorTerm or type(term.path) is not tuple or (not term.path) or any((type(key) is not str for key in term.path)) or (term.path in seen) or (term.role != 'constructor.state.' + '.'.join(term.path)) or (term.lifetime != 'resident'):
                raise SourcePlanIncomplete('adoption original State role/path source differs')
            if type(term.shape) is not tuple or any((type(n) is not int or n < 0 for n in term.shape)) or term.dtype not in widths or (type(term.elements) is not int) or (term.elements != math.prod(term.shape)) or (term.elements > (1 << 31) - 1) or (type(term.payload_bytes) is not int) or (term.payload_bytes != term.elements * widths[term.dtype]):
                raise SourcePlanIncomplete('adoption independent State layout source differs')
            seen.add(term.path)
            origin = 'preserve_old_inplace_update' if term.path in updated_paths else 'preserve_old'
            rows.append((origin, ('_state',) + term.path, term.role, term.shape, term.dtype, term.payload_bytes))
        if not set(updated_paths) <= seen:
            raise SourcePlanIncomplete('adoption preserved State in-place update source is incomplete')
        slots = sum((len(fields) for unit, kind, fields in manifest['retained_namespace_schemas'])) + len(manifest['provider_journal_roots'])
        return dict(source_complete=False, field_manifest=_ORIGINAL013_ADOPTION_FIELD_SOURCE_MANIFEST, state_binding_rows=tuple(rows), strong_root_reference_slots_source_upper=slots, actual_namespace_membership_verified=False, all_State_Tensor_backings_preserved_by_original_methods=True, fresh_State_backing_reuse_selected=False, transitive_storage_and_allocator_peak_complete=False, original_copy_equivalence_verified=False, actual_alias_and_export_lifetimes_verified=False, actual_completion_and_error_verified=False, representation_change_implemented=False, mutation_authority_issued=False, whole_entry_eligible=False)

    def _stage_original013_adoption_binding_witnesses(self, scope, sim, fresh, provider):
        """Stage source-verified old/fresh witnesses on the detached provider.

        Unjoined metadata candidate. It creates no data or custody transfer;
        complete physical/error/alias/prepare/rollback admission remains open.
        """
        import weakref
        from mujoco_metal.operation_ownership import Operation, OwnershipLedger
        if type(scope) is not Operation or not scope._active or scope.name != 'replace_model' or (scope._root is not scope) or (scope.parent is not None) or scope._unknown_prefix or (scope._plan is None) or (scope._plan.source_seal != self.source_seal) or (scope._ledger._plan_source is not self) or (scope._ledger._sim() is not sim) or (scope._phases != {'replace_model'}) or (scope._prepared_adoption is not None):
            raise SourcePlanIncomplete('hybrid witness staging has no exact active pre-adoption source edge')
        if self.owner_ref() is not sim or self._state_ref() is not sim._state or fresh is sim or (type(fresh) is not type(sim)):
            raise SourcePlanIncomplete('hybrid witness old/fresh simulation owner differs')
        fresh_ledger = vars(fresh).get('_original013_ownership')
        if type(fresh_ledger) is not OwnershipLedger or fresh_ledger._sim() is not fresh or fresh_ledger._seal != self.source_seal or (fresh_ledger._device != scope._ledger._device):
            raise SourcePlanIncomplete('hybrid witness fresh source ledger differs')
        source = fresh_ledger._plan_source
        if type(source) is not type(self) or type(provider) is not type(self) or provider is self or (provider is source) or (source.source_seal != self.source_seal) or (source.owner_ref() is not fresh) or (source._state_ref() is not fresh._state) or (provider.owner_ref() is not sim) or (provider._state_ref() is not sim._state) or (provider.source_seal != self.source_seal) or (provider._pieces is not source._pieces) or (provider._constructor_source_context is not source._constructor_source_context) or (provider._original013_binding_witness_state is not source._original013_binding_witness_state):
            raise SourcePlanIncomplete('hybrid witness needs the exact detached freshly copied/rebased provider')
        self._check_original013_binding_witnesses(sim)
        source._check_original013_binding_witnesses(fresh)
        old_bundle = self._original013_binding_witness_state[1]
        fresh_bundle = source._original013_binding_witness_state[1]
        context = dict(provider._constructor_source_context or ())
        expected = provider._full_restore_expected_write_role_source_terms(context)['expected_write_role_rows']
        if tuple((r['role'] for r in expected)) != _original013_binding_witness_roles(context):
            raise SourcePlanIncomplete('hybrid witness expected role grammar changed')
        old_roles = {dict(w.declaration)['role']: w for w in old_bundle.witnesses}
        fresh_roles = {dict(w.declaration)['role']: w for w in fresh_bundle.witnesses}
        if set(old_roles) != set(_original013_binding_witness_roles(context)) or set(fresh_roles) != set(_original013_binding_witness_roles(context)):
            raise SourcePlanIncomplete('hybrid witness old/fresh source roles missing or repeated')
        merged = []
        for row in expected:
            path = row['source_owner_path']
            if type(path) is not tuple or not path:
                raise SourcePlanIncomplete('hybrid witness source path grammar differs')
            chosen = old_roles[row['role']] if path[0] in _ORIGINAL013_BINDING_ADOPTION_KEEP_ROOTS else fresh_roles[row['role']]
            if chosen.declaration != tuple(((key, row[key]) for key in _ORIGINAL013_BINDING_WITNESS_DECLARATION_KEYS)):
                raise SourcePlanIncomplete('hybrid witness selected producing declaration differs from new source')
            merged.append(chosen)
        bundle = Original013SourceBindingBundle(source_seal=self.source_seal, transition_kind='model_adoption_verified_bindings', provider_ref=weakref.ref(provider), simulation_ref=weakref.ref(sim), state_ref=weakref.ref(sim._state), producing_operation_ref=weakref.ref(scope), producing_serial=scope._serial, binding_model_fingerprint=context['state_model_fingerprint'], binding_profile_fingerprint=context['state_profile_fingerprint'], witnesses=tuple(merged))
        provider._original013_binding_witness_state = ('adoption_staged', bundle)
        return dict(source_complete=False, hybrid_staged=True, mutation_authority_issued=False, whole_entry_eligible=False)

    def _commit_original013_adoption_binding_witnesses(self, scope, sim):
        """Validate the actual hybrid bindings before the original provider swap."""
        import weakref
        from mujoco_metal.operation_ownership import Operation, PreparedAdoption
        state = self._original013_binding_witness_state
        receipt = scope._prepared_adoption if type(scope) is Operation else None
        if type(scope) is not Operation or not scope._active or scope.name != 'replace_model' or (scope._root is not scope) or (scope.parent is not None) or scope._unknown_prefix or (scope._plan is None) or (scope._plan.source_seal != self.source_seal) or (scope._ledger._sim() is not sim) or (scope._ledger._plan_source is not scope._adoption_old_provider) or (scope._ledger._plan_source is self) or (type(receipt) is not PreparedAdoption) or (receipt.provider is not self) or (receipt.owner_ref() is not sim) or (receipt.source_seal != self.source_seal):
            raise SourcePlanIncomplete('hybrid witness commit has no exact active prepared adoption receipt')
        if type(state) is not tuple or len(state) != 2 or state[0] != 'adoption_staged' or (type(state[1]) is not Original013SourceBindingBundle) or (state[1].transition_kind != 'model_adoption_verified_bindings') or (type(state[1].producing_operation_ref) is not weakref.ReferenceType) or (state[1].producing_operation_ref() is not scope) or (state[1].producing_serial != scope._serial):
            raise SourcePlanIncomplete('hybrid witness commit has no matching staged producer')
        self._check_original013_binding_witnesses(sim, _staged=True)
        self._original013_binding_witness_state = ('published', state[1])
        return dict(source_complete=False, hybrid_candidate_published=True, original_provider_swap_performed=False, mutation_authority_issued=False, whole_entry_eligible=False)

    def _abort_original013_adoption_binding_witnesses(self, scope):
        """Invalidate only this detached candidate; never retire physical custody."""
        import weakref
        from mujoco_metal.operation_ownership import Operation
        state = self._original013_binding_witness_state
        if type(scope) is not Operation or not scope._active or scope.name != 'replace_model' or (scope._root is not scope) or (scope._ledger._plan_source is self) or (self.owner_ref() is not scope._ledger._sim()) or (type(state) is not tuple) or (len(state) != 2) or (state[0] not in ('adoption_staged', 'published')) or (type(state[1]) is not Original013SourceBindingBundle) or (state[1].transition_kind != 'model_adoption_verified_bindings') or (type(state[1].provider_ref) is not weakref.ReferenceType) or (state[1].provider_ref() is not self) or (type(state[1].producing_operation_ref) is not weakref.ReferenceType) or (state[1].producing_operation_ref() is not scope) or (state[1].producing_serial != scope._serial):
            raise SourcePlanIncomplete('hybrid witness abort is not the exact detached source candidate')
        self._original013_binding_witness_state = ('invalid', None)
        return dict(source_complete=False, detached_candidate_invalidated=True, installed_provider_changed=False, post_provider_commit_rollback_complete=False, mutation_authority_issued=False, whole_entry_eligible=False)

    def _publish_original013_lifecycle_binding_witnesses(self, scope, sim):
        """Join actual reset/restore births to the existing typed write roles.

        Unchanged owners keep their real producing witnesses. New owners must
        be the actual declared outputs of this admitted lifecycle operation;
        equal shape/data or a current observation never supplies an origin.
        This metadata transition allocates no native payload or authority.
        """
        import weakref
        from .operation_ownership import Operation, TorchBackingAdapter
        publication = self._original013_restore_publication
        state = self._original013_binding_witness_state
        if (type(scope) is not Operation or scope.name not in ('reset','restore') or
                not scope._active or scope.parent is not None or scope._root is not scope or
                scope._ledger._plan_source is not self or scope._ledger._sim() is not sim or
                scope._unknown_prefix or scope._child_incomplete or scope._children != scope._finished_children or
                type(publication) is not Original013RestorePublication or publication.operation_ref() is not scope or
                publication.operation_serial != scope._serial or type(state) is not tuple or
                len(state) != 2 or state[0] != 'published' or type(state[1]) is not Original013SourceBindingBundle):
            raise SourcePlanIncomplete('typed lifecycle bindings need the exact actual published source births')
        scope._assert_current_authority()
        context = dict(self._constructor_source_context)
        expected = self._full_restore_expected_write_role_source_terms(context)['expected_write_role_rows']
        before = state[1]
        if (before.source_seal != self.source_seal or before.provider_ref() is not self or
                before.simulation_ref() is not sim or before.state_ref() is not sim._state or
                (before.binding_model_fingerprint,before.binding_profile_fingerprint) !=
                (context['state_model_fingerprint'],context['state_profile_fingerprint']) or
                len(before.witnesses) != len(expected)):
            raise SourcePlanIncomplete('typed lifecycle prior publishing source/epoch changed')
        def resolve(path):
            value = sim
            for key in path:
                value=value[key] if type(value) in (dict,tuple,list) else object.__getattribute__(value,'__dict__')[key]
            return value
        witnesses=[]
        for old,row in zip(before.witnesses,expected):
            declaration=tuple((key,row[key]) for key in _ORIGINAL013_BINDING_WITNESS_DECLARATION_KEYS)
            if type(old) is not Original013SourceBindingWitness or old.declaration != declaration:
                raise SourcePlanIncomplete('typed lifecycle prior role/declaration changed')
            value=resolve(row['source_owner_path'])
            identity=TorchBackingAdapter.observe(value,placeholder=True)
            view=None if row['source_view_path'] is None else resolve(row['source_view_path'])
            if (old.published_owner_ref() is value and
                    (old.backing_token,old.full_backing_bytes,old.device)==identity and
                    ((view is None and old.published_view_ref is None) or
                     (view is not None and old.published_view_ref is not None and old.published_view_ref() is view))):
                witnesses.append(old)
                continue
            births=[born for born in publication.births
                    if born.path==row['source_owner_path'] and born.constructor_role==row['source_constructor_role']]
            if len(births)!=1:
                raise SourcePlanIncomplete('changed typed lifecycle owner has no exact actual allocation declaration')
            born=births[0];index=born.slot
            reference=scope._created_object_refs.get(index)
            if (type(born) is not Original013RestoreBirthRecord or born.value_ref() is not value or
                    (born.backing_token,born.backing_bytes,born.device)!=identity or
                    type(index) is not int or not 0 <= index < len(scope._plan.creations) or
                    index not in scope._used or type(reference) is not weakref.ReferenceType or reference() is not value or
                    scope._created_slots.get(index)!=identity or
                    scope._plan.creations[index][0]!=born.restore_role):
                raise SourcePlanIncomplete('typed lifecycle owner is not this operation actual emitted source object')
            witnesses.append(Original013SourceBindingWitness(
                source_seal=self.source_seal,producing_operation_ref=weakref.ref(scope),producing_serial=scope._serial,
                origin_provider_ref=weakref.ref(self),origin_simulation_ref=weakref.ref(sim),
                origin_model_fingerprint=context['state_model_fingerprint'],origin_profile_fingerprint=context['state_profile_fingerprint'],
                declaration=declaration,published_owner_ref=weakref.ref(value),
                published_view_ref=None if view is None else weakref.ref(view),
                backing_token=identity[0],full_backing_bytes=identity[1],device=identity[2]))
        bundle=Original013SourceBindingBundle(source_seal=self.source_seal,transition_kind='lifecycle_verified_bindings',
            provider_ref=weakref.ref(self),simulation_ref=weakref.ref(sim),state_ref=weakref.ref(sim._state),
            producing_operation_ref=weakref.ref(scope),producing_serial=scope._serial,
            binding_model_fingerprint=context['state_model_fingerprint'],binding_profile_fingerprint=context['state_profile_fingerprint'],
            witnesses=tuple(witnesses))
        self._original013_binding_witness_state=('lifecycle_staged',bundle)
        try:
            self._check_original013_binding_witnesses(sim,_staged=True)
        except BaseException:
            self._original013_binding_witness_state=state
            raise
        self._original013_binding_witness_state=('published',bundle)

    def _stage_original013_constructor_binding_witnesses(self, scope, sim):
        """Stage finite weak source bindings at a verified producing edge.

        Unjoined candidate: no memory custody transfer or mutation authority.
        Later hybrid adoption, prepare/rollback and complete metadata/backend
        lifetime proof must precede integration. No Tensor data is read.
        """
        import weakref
        import torch
        from mujoco_metal.operation_ownership import Operation, TorchBackingAdapter
        if type(scope) is not Operation or not scope._active or scope.name != 'construct' or (scope._root is not scope) or (scope.parent is not None) or (scope._plan is None) or (scope._plan.source_seal != self.source_seal) or (scope._ledger._plan_source is not self) or (scope._ledger._sim() is not sim) or scope._unknown_prefix or (scope._phases != {'construct_before_first_device'}) or (dict(scope._plan.transfers) != {'constructor_resident': 'resident'}) or (scope._transferred != {'constructor_resident'}):
            raise SourcePlanIncomplete('binding witness needs actual healthy verified constructor publication')
        state = self._original013_binding_witness_state
        if self.owner_ref() is not sim or self._state_ref() is not sim._state or self._constructor_consumed is not True or (type(state) is not tuple) or (len(state) != 2) or (type(state[0]) is not str) or (state[0] != 'empty') or (state[1] is not None):
            raise SourcePlanIncomplete('binding witness owner/source changed or already staged')
        context = dict(self._constructor_source_context or ())
        expected = self._full_restore_expected_write_role_source_terms(context)['expected_write_role_rows']
        if type(expected) is not tuple or tuple((r['role'] for r in expected)) != _original013_binding_witness_roles(context):
            raise SourcePlanIncomplete('binding witness exceeds exact source role grammar')

        def resolve(path):
            value = sim
            for key in path:
                value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
            return value
        witnesses = []
        provider_ref, simulation_ref, state_ref, scope_ref = (weakref.ref(self), weakref.ref(sim), weakref.ref(sim._state), weakref.ref(scope))
        value = view = token = None
        try:
            for row in expected:
                value = resolve(row['source_owner_path'])
                if type(value) is not torch.Tensor:
                    raise SourcePlanIncomplete('published binding owner is not the original plain Tensor')
                scope.verify_created(row['source_constructor_role'], value)
                token, size, device = TorchBackingAdapter.observe(value, placeholder=True)
                indices = [i for i, (role, _) in enumerate(scope._plan.creations) if role == row['source_constructor_role'] and i in scope._used]
                if len(indices) != 1 or scope._created_slots.get(indices[0]) != (token, size, device):
                    raise SourcePlanIncomplete('published binding lost actual source birth identity')
                stride = []
                running = 1
                for n in reversed(row['source_owner_shape']):
                    stride.append(running)
                    running *= max(n, 1)
                if tuple(value.shape) != row['source_owner_shape'] or str(value.dtype) != 'torch.' + row['source_owner_dtype'] or not _original013_binding_owner_strides_match(value, row) or (value.storage_offset() != 0) or (size != row['source_owner_logical_bytes']) or (device != 'mps:0') or value.is_conj() or value.is_neg():
                    raise SourcePlanIncomplete('published binding differs from independent source owner layout')
                view = None
                if row['source_view_path'] is not None:
                    view = resolve(row['source_view_path'])
                    if type(view) is not torch.Tensor or tuple(view.shape) != row['expected_write_shape'] or tuple(view.stride()) != row['expected_write_strides'] or (str(view.dtype) != 'torch.' + row['source_owner_dtype']) or (view.storage_offset() != row['expected_write_storage_offset']) or (TorchBackingAdapter.observe(view, placeholder=True) != (token, size, device)) or view.is_conj() or view.is_neg():
                        raise SourcePlanIncomplete('published source view/owner correspondence differs')
                declaration = tuple(((key, row[key]) for key in _ORIGINAL013_BINDING_WITNESS_DECLARATION_KEYS))
                witnesses.append(Original013SourceBindingWitness(source_seal=self.source_seal, producing_operation_ref=scope_ref, producing_serial=scope._serial, origin_provider_ref=provider_ref, origin_simulation_ref=simulation_ref, origin_model_fingerprint=context['state_model_fingerprint'], origin_profile_fingerprint=context['state_profile_fingerprint'], declaration=declaration, published_owner_ref=weakref.ref(value), published_view_ref=None if view is None else weakref.ref(view), backing_token=token, full_backing_bytes=size, device=device))
            bundle = Original013SourceBindingBundle(source_seal=self.source_seal, transition_kind='constructor_verified_publication', provider_ref=provider_ref, simulation_ref=simulation_ref, state_ref=state_ref, producing_operation_ref=scope_ref, producing_serial=scope._serial, binding_model_fingerprint=context['state_model_fingerprint'], binding_profile_fingerprint=context['state_profile_fingerprint'], witnesses=tuple(witnesses))
            self._original013_binding_witness_state = ('staged', bundle)
            return dict(source_complete=False, staged=True, mutation_authority_issued=False, whole_entry_eligible=False)
        finally:
            value = view = token = scope_ref = provider_ref = simulation_ref = state_ref = scope = sim = None

    def _check_original013_binding_witnesses(self, sim, *, _staged=False):
        """Check captured publishing identities; never certify new observations."""
        import weakref
        import torch
        from mujoco_metal.operation_ownership import TorchBackingAdapter
        state = self._original013_binding_witness_state
        allowed_phases = ('staged', 'adoption_staged', 'lifecycle_staged') if _staged is True else ('published',)
        if type(_staged) is not bool or type(state) is not tuple or len(state) != 2 or (type(state[0]) is not str) or (state[0] not in allowed_phases) or (type(state[1]) is not Original013SourceBindingBundle):
            raise SourcePlanIncomplete('source binding witness is not in the required staged/published phase')
        bundle = state[1]
        if _staged is True and state[0] != {'constructor_verified_publication': 'staged', 'model_adoption_verified_bindings': 'adoption_staged', 'lifecycle_verified_bindings': 'lifecycle_staged'}.get(bundle.transition_kind):
            raise SourcePlanIncomplete('binding witness staged phase/transition kind differs')
        if bundle.source_seal != self.source_seal or bundle.transition_kind not in ('constructor_verified_publication', 'model_adoption_verified_bindings', 'lifecycle_verified_bindings') or any((type(r) is not weakref.ReferenceType for r in (bundle.provider_ref, bundle.simulation_ref, bundle.state_ref, bundle.producing_operation_ref))) or (type(bundle.producing_serial) is not int) or (bundle.producing_serial <= 0) or (bundle.provider_ref() is not self) or (bundle.simulation_ref() is not sim) or (bundle.state_ref() is not sim._state) or (self.owner_ref() is not sim) or (self._state_ref() is not sim._state):
            raise SourcePlanIncomplete('source binding provider/owner changed; explicit transition receipt required')
        context = dict(self._constructor_source_context or ())
        if bundle.binding_model_fingerprint != context['state_model_fingerprint'] or bundle.binding_profile_fingerprint != context['state_profile_fingerprint'] or sim._state._model_fingerprint != bundle.binding_model_fingerprint or (sim._state._profile_fingerprint != bundle.binding_profile_fingerprint):
            raise SourcePlanIncomplete('binding model/profile epoch changed; explicit source transition required')
        expected = self._full_restore_expected_write_role_source_terms(context)['expected_write_role_rows']
        if type(expected) is not tuple or tuple((r['role'] for r in expected)) != _original013_binding_witness_roles(context) or type(bundle.witnesses) is not tuple or (len(bundle.witnesses) != len(_original013_binding_witness_roles(context))):
            raise SourcePlanIncomplete('source binding witness role grammar changed')

        def resolve(path):
            value = sim
            for key in path:
                value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
            return value
        value = view = None
        try:
            for witness, row in zip(bundle.witnesses, expected):
                if type(witness) is not Original013SourceBindingWitness or witness.declaration != tuple(((key, row[key]) for key in _ORIGINAL013_BINDING_WITNESS_DECLARATION_KEYS)):
                    raise SourcePlanIncomplete('source binding declaration changed')
                if witness.source_seal != bundle.source_seal or any((type(r) is not weakref.ReferenceType for r in (witness.producing_operation_ref, witness.origin_provider_ref, witness.origin_simulation_ref))) or type(witness.producing_serial) is not int or (witness.producing_serial <= 0) or (type(witness.origin_model_fingerprint) is not str) or (not witness.origin_model_fingerprint) or (type(witness.origin_profile_fingerprint) is not str) or (not witness.origin_profile_fingerprint):
                    raise SourcePlanIncomplete('binding witness producing origin schema differs')
                if bundle.transition_kind == 'constructor_verified_publication' and (witness.producing_operation_ref is not bundle.producing_operation_ref or witness.producing_serial != bundle.producing_serial or witness.origin_provider_ref is not bundle.provider_ref or (witness.origin_simulation_ref is not bundle.simulation_ref) or (witness.origin_model_fingerprint != bundle.binding_model_fingerprint) or (witness.origin_profile_fingerprint != bundle.binding_profile_fingerprint)):
                    raise SourcePlanIncomplete('constructor binding witness producing origin differs')
                value = resolve(row['source_owner_path'])
                if type(witness.published_owner_ref) is not weakref.ReferenceType or witness.published_owner_ref() is not value or type(value) is not torch.Tensor:
                    raise SourcePlanIncomplete('source binding current object differs from verified publication')
                stride = []
                running = 1
                for n in reversed(row['source_owner_shape']):
                    stride.append(running)
                    running *= max(n, 1)
                if tuple(value.shape) != row['source_owner_shape'] or str(value.dtype) != 'torch.' + row['source_owner_dtype'] or not _original013_binding_owner_strides_match(value, row) or (value.storage_offset() != 0) or (TorchBackingAdapter.observe(value, placeholder=True) != (witness.backing_token, witness.full_backing_bytes, witness.device)) or (witness.full_backing_bytes != row['source_owner_logical_bytes']) or (witness.device != 'mps:0') or value.is_conj() or value.is_neg():
                    raise SourcePlanIncomplete('source binding current full backing/layout changed')
                if row['source_view_path'] is not None:
                    view = resolve(row['source_view_path'])
                    if type(witness.published_view_ref) is not weakref.ReferenceType or witness.published_view_ref() is not view or type(view) is not torch.Tensor or (tuple(view.shape) != row['expected_write_shape']) or (tuple(view.stride()) != row['expected_write_strides']) or (str(view.dtype) != 'torch.' + row['source_owner_dtype']) or (view.storage_offset() != row['expected_write_storage_offset']) or (TorchBackingAdapter.observe(view, placeholder=True) != (witness.backing_token, witness.full_backing_bytes, witness.device)) or view.is_conj() or view.is_neg():
                        raise SourcePlanIncomplete('source binding current view/alias changed')
                elif witness.published_view_ref is not None:
                    raise SourcePlanIncomplete('source binding has an undeclared view identity')
            return dict(source_complete=False, publishing_object_and_backing_match=True, source_role_count_upper=len(_original013_binding_witness_roles(context)), mutation_authority_issued=False, borrowed_input_alias_closure_complete=False, hybrid_prepare_rollback_transition_complete=False, HOST_metadata_helper_error_lifetime_complete=False, whole_entry_eligible=False)
        finally:
            value = view = sim = None

    def _commit_original013_constructor_binding_witnesses(self, scope, sim):
        """Publish an exact staged candidate after source verification, not admission."""
        import weakref
        from mujoco_metal.operation_ownership import Operation
        state = self._original013_binding_witness_state
        if type(scope) is not Operation or not scope._active or scope.name != 'construct' or (scope._root is not scope) or scope._unknown_prefix or (scope._plan is None) or (scope._plan.source_seal != self.source_seal) or (scope._ledger._plan_source is not self) or (scope._ledger._sim() is not sim) or (scope._transferred != {'constructor_resident'}) or (type(state) is not tuple) or (len(state) != 2) or (type(state[0]) is not str) or (state[0] != 'staged') or (type(state[1]) is not Original013SourceBindingBundle) or (type(state[1].producing_operation_ref) is not weakref.ReferenceType) or (state[1].producing_operation_ref() is not scope) or (state[1].producing_serial != scope._serial):
            raise SourcePlanIncomplete('binding witness commit has no exact active staged producer')
        self._check_original013_binding_witnesses(sim, _staged=True)
        self._original013_binding_witness_state = ('published', state[1])
        return dict(source_complete=False, published=True, mutation_authority_issued=False, whole_entry_eligible=False)

    def _full_restore_expected_write_role_source_terms(self, context):
        """Compile expected source destinations, without issuing write authority.

        Unactivated full-restore component. Layouts come only from original
        constructor source terms; no retained graph, Tensor metadata or data is
        inspected. Actual producer binding, writable alias/region, selected
        restore/shared query and queue/error proof remain mandatory.
        """
        import math
        if type(context) is not dict or self._constructor_source_context is None or context != dict(self._constructor_source_context) or (context.get('source_seal') != self.source_seal):
            raise SourcePlanIncomplete('restore expected write roles require unchanged constructor source context')
        if context.get('profile') != 'integrated_euler_v1' or context.get('device') != 'mps':
            raise SourcePlanIncomplete('restore expected write role profile/device not composed')
        if type(self._pieces) is not tuple or any((type(row) is not tuple or len(row) != 2 for row in self._pieces)):
            raise SourcePlanIncomplete('restore expected write source pieces missing')
        pieces = dict(self._pieces)
        coupled_selected = _original013_constructor_coupled_selected(context)
        required = {'state': StateConstructorTerms, 'direct': ConstructorDirectTerms,
                    'nested': ConstructorSmoothPassiveTerms}
        if coupled_selected:
            required['coupled'] = ConstructorCoupledTerms
        if (len(pieces) != len(self._pieces) or not set(required) <= set(pieces) or
                ('coupled' in pieces) is not coupled_selected):
            raise SourcePlanIncomplete('restore expected write source groups missing or repeated')
        for group, kind in required.items():
            if type(pieces[group]) is not kind or type(pieces[group].residents) is not tuple:
                raise SourcePlanIncomplete('restore expected write original source term class differs')
        counts = dict(context['model_counts'])
        lowering = dict(context['lowering_counts'])
        b = dict(context['selection_metadata'])['batch']
        nq, nv, nr = (counts['nq'], counts['nv'], lowering['nr'])
        if (type(b) is not int or b < 1 or
                any(type(n) is not int or n < 0 for n in (nq,nv,nr)) or
                (coupled_selected and (dict(pieces['coupled'].source_metadata)['constructor_batch'] != b or
                                      any(n <= 0 for n in (nq,nv,nr)))) or
                (not coupled_selected and (nq,nv,nr) != (0,0,0))):
            raise SourcePlanIncomplete('restore expected write source dimensions not composed')
        residents = {}
        for group in required:
            for term in pieces[group].residents:
                if type(term) is not (StateConstructorTerm if group == 'state' else ConstructorDirectTerm):
                    raise SourcePlanIncomplete('restore expected write original resident term class differs')
                key = (group, term.path)
                if key in residents:
                    raise SourcePlanIncomplete('restore expected write source path repeated')
                residents[key] = term
        widths = {'float32': 4, 'int32': 4, 'int64': 8, 'uint8': 1, 'bool': 1}

        def source(group, path, expected_shape=None, expected_dtype=None):
            term = residents.get((group, path))
            if term is None or type(term.shape) is not tuple or any((type(n) is not int or n < 0 for n in term.shape)) or (term.dtype not in widths):
                raise SourcePlanIncomplete('restore expected writable source term missing: ' + repr((group, path)))
            if expected_shape is not None and term.shape != expected_shape or (expected_dtype is not None and term.dtype != expected_dtype):
                raise SourcePlanIncomplete('restore expected writable source term layout differs: ' + repr((group, path)))
            if type(term.elements) is not int or type(term.payload_bytes) is not int or term.elements != math.prod(term.shape) or (term.payload_bytes != term.elements * widths[term.dtype]):
                raise SourcePlanIncomplete('restore expected source term payload differs')
            return term

        def root_path(group, path):
            return ('_state',) + path if group == 'state' else path
        rows = []

        def region(label, group, path, shape, dtype, offset, strides, origin, *, view_path=None):
            term = source(group, path)
            if type(shape) is not tuple or type(strides) is not tuple or len(shape) != len(strides) or (type(offset) is not int) or (offset < 0) or (dtype != term.dtype) or any((type(n) is not int or n < 0 for n in shape)) or any((type(n) is not int or n < 0 for n in strides)):
                raise SourcePlanIncomplete('restore expected writable region metadata differs')
            end = offset + sum(((n - 1) * s for n, s in zip(shape, strides))) if math.prod(shape) else offset
            if math.prod(shape) and end >= term.elements or max(term.elements, offset, end, math.prod(shape)) > (1 << 31) - 1:
                raise SourcePlanIncomplete('restore expected writable source region exceeds owner/int32 domain')
            rows.append(dict(role=label, source_group=group, source_owner_path=root_path(group, path), source_constructor_role=term.role, source_owner_shape=term.shape, source_owner_dtype=term.dtype, source_owner_logical_bytes=term.payload_bytes, source_view_path=None if view_path is None else root_path(group, view_path), expected_write_shape=shape, expected_write_strides=strides, expected_write_storage_offset=offset, expected_write_logical_bytes=math.prod(shape) * widths[dtype], source_origin=origin, actual_producer_binding_verified=False, actual_view_alias_verified=False, mutation_authority_issued=False))

        def full(label, group, path, origin, expected_shape=None, expected_dtype=None):
            term = source(group, path, expected_shape, expected_dtype)
            stride = []
            running = 1
            for n in reversed(term.shape):
                stride.append(running)
                running *= max(n, 1)
            region(label, group, path, term.shape, term.dtype, 0, tuple(reversed(stride)), origin)
        full('restore.retained.words', 'state', ('_precision', 'words'), 'DeviceState.restore/RetainedState.synchronize', (b, 2 * nq + 2 * nv), 'float32')
        for field in _ORIGINAL013_RESTORE_WRITE_SHADOW_FIELDS:
            shape = (b, nq if field == 'qpos_shadow' else nv)
            full('restore.retained.' + field, 'state', ('_precision', field), 'RetainedState.synchronize/bind', shape, 'float32')
        dims = source('state', ('_precision', 'dims'), (_ORIGINAL013_RESTORE_WRITE_DIMS_ARITY,), 'int32')
        region('restore.retained.dims_replacement', 'state', ('_precision', 'dims'), (1,), 'int32', _ORIGINAL013_RESTORE_WRITE_DIMS_INDEX, (1,), 'RetainedState.synchronize: self.dims[index] = replacement')
        for name, path in _ORIGINAL013_RESTORE_WRITE_NATIVE_PAIRS:
            full('restore.native.' + name, 'state', (path,), 'MetalSimulation.restore native_checked copy branch')
        for name, path in _ORIGINAL013_RESTORE_WRITE_HELD_PAIRS:
            full('restore.held.' + name, 'direct', (path,), 'MetalSimulation.restore held_checked copy branch')
        fk = ('_smooth', '_fk', '_workspace', 'outputs', 'cache_valid')
        views = [v for v in pieces['nested'].views if v.path == fk]
        if len(views) != 1:
            raise SourcePlanIncomplete('restore FK validity source view missing or repeated')
        view = views[0]
        if not isinstance(view, ConstructorBackingView) or view.shape != (b,) or view.dtype != 'float32':
            raise SourcePlanIncomplete('restore FK validity source view layout differs')
        owner = source('nested', view.owner_path)
        if view.backing_bytes != owner.payload_bytes:
            raise SourcePlanIncomplete('restore FK validity source backing declaration differs')
        region('restore.callback.FK_cache_valid', 'nested', view.owner_path, view.shape, view.dtype, view.storage_offset, (1,), 'MetalKinematics.invalidate_cache: valid.zero_()', view_path=fk)
        if coupled_selected:
            debug_path = ('_coupled_constraints', '_workspace', 'workspace_debug')
            stride = dict(pieces['coupled'].source_metadata)['debug_stride']
            if type(stride) is not int or stride <= 0:
                raise SourcePlanIncomplete('restore warm HIGH source stride missing')
            source('coupled', debug_path, (b * stride,), 'float32')
            region('restore.warm_HIGH', 'coupled', debug_path, (b, nr), 'float32', nr * nr + 3 * nr, (stride, 1), 'MetalCoupledConstraints.set_warmstart: original callback and outer restore HIGH slice')
        return dict(source_complete=False, expected_write_role_rows=tuple(rows), retention_only_full_rebound_paths=tuple((('_state', name) for name in _ORIGINAL013_RESTORE_WRITE_REBOUND_FIELDS)), retained_forward_input_names=_ORIGINAL013_FORWARD_RECORD_INPUT_NAMES, layout_source='independent original constructor terms, not observed Tensor metadata', actual_producer_binding_verified=False, actual_view_alias_verified=False, mutation_authority_issued=False, whole_transitive_write_set_complete=False, selected_restore_shared_query_complete=False, source_value_rules_complete=False, whole_entry_eligible=False, remaining=('actual current object/producer and view source binding before original selector/factories', 'exact overlap/disjoint/dtype/empty full-backing aliases, borrowed and caller-held stale exports', 'all remaining original HOST/binding/diagnostic/energy/optional and selected restore/shared query write paths', 'version/coherence/duplicate copy and original exception behavior', 'helper/allocator/MPS address/backend/pending/error/queue complete live union'))

    def _full_restore_forward_record_header_source_terms(self, sim, state, context):
        """Source header/key/layout component for retained forward records.

        Stale captured versions/generations remain owned. This never calls
        reuse validation, registers a backing, creates data or skips physical
        Tensor leaves. Native births/aliases/borrow/export closure is OPEN.
        """
        import numbers
        import torch
        from mujoco_metal.forward_stages import ForwardStage, ForwardStageRecord
        from mujoco_metal.operation_ownership import TorchBackingAdapter
        fields = _ORIGINAL013_FORWARD_RECORD_FIELDS
        names = _ORIGINAL013_FORWARD_RECORD_INPUT_NAMES
        bindings = dict(_ORIGINAL013_FORWARD_RECORD_BINDINGS)
        stage_names = tuple((name for name, value in _ORIGINAL013_FORWARD_RECORD_STAGES if value))
        stages = tuple((getattr(ForwardStage, name) for name in stage_names))
        path = ('_forward_stages', '_record')
        dictionaries = [(path + ('input_tensors',), names), (path + ('input_versions',), names), (path + ('state_bindings',), names)]
        families = {stage: [] for stage in stages}
        for name, origin, keys, mode in _ORIGINAL013_FORWARD_RECORD_PAYLOAD_FAMILIES:
            families[getattr(ForwardStage, name)].append((origin, keys, mode))
        for stage, rows in families.items():
            keys = tuple(sorted({key for origin, keys, mode in rows for key in keys} | {'row_valid'}))
            dictionaries.append((path + ('values', stage), keys))
        record = object.__getattribute__(sim._forward_stages, '__dict__').get('_record')
        result = dict(source_complete=False, record_present=record is not None, source_dictionary_rules=tuple(dictionaries), source_enum_dictionary_rules=((path + ('values',), ForwardStage, stages),), native_begin_birth_admission_complete=False, stage_payload_tensor_layout_alias_complete=False, external_input_borrow_export_complete=False, own_helper_error_allocator_complete=False, whole_entry_eligible=False)
        if record is None:
            return result
        if type(record) is not ForwardStageRecord or record.owner is not sim:
            raise SourcePlanIncomplete('forward record source owner/type differs')
        attrs = object.__getattribute__(record, '__dict__')
        self._restore_source_mapping_header(attrs, fields)
        if len(attrs) != len(fields):
            raise SourcePlanIncomplete('forward record source fields differ')
        for name in ('generation', 'epoch', 'token'):
            value = attrs[name]
            if type(value) is not int or value < (1 if name == 'token' else 0):
                raise SourcePlanIncomplete('forward record source counter type/domain differs')
        stage = attrs['stage']
        if type(stage) is not ForwardStage:
            raise SourcePlanIncomplete('forward record source stage type differs')
        values = attrs['values']
        if type(values) is not dict or len(values) > len(stages):
            raise SourcePlanIncomplete('forward record source stage dictionary arity differs')
        for key in values:
            if type(key) is not ForwardStage or key not in stages:
                raise SourcePlanIncomplete('forward record unknown stage key')
        for key in stages:
            if (key in values) != (key <= stage):
                raise SourcePlanIncomplete('forward record source stage prefix differs')
        row_valid = attrs['row_valid']
        for key in stages:
            if key not in values:
                continue
            payload = values[key]
            rows = families[key]
            upper = tuple(sorted({name for origin, keys, mode in rows for name in keys} | {'row_valid'}))
            self._restore_source_mapping_header(payload, upper)
            if type(payload) is not dict:
                raise SourcePlanIncomplete('forward payload source mapping differs')
            actual = set(payload)
            matched = False
            for origin, keys, mode in rows:
                allowed = set(keys) | ({'row_valid'} if row_valid is not None else set())
                if actual == allowed if mode == 'exact' else actual <= allowed:
                    matched = True
                    break
            if not matched:
                raise SourcePlanIncomplete('forward payload root keys have no original producer family')
            if ('row_valid' in payload) != (row_valid is not None) or (row_valid is not None and payload['row_valid'] is not row_valid):
                raise SourcePlanIncomplete('forward payload original row-valid alias differs')
        inputs, versions, stored_bindings = (attrs['input_tensors'], attrs['input_versions'], attrs['state_bindings'])
        for mapping in (inputs, versions, stored_bindings):
            self._restore_source_mapping_header(mapping, names)
            if type(mapping) is not dict:
                raise SourcePlanIncomplete('forward captured-input source mapping differs')
        expected = {'qpos'}
        for name, field in (('mocap_pos', 'mocap_pos'), ('mocap_quat', 'mocap_quat')):
            if attrs[field] is not None:
                expected.add(name)
        velocity = values.get(ForwardStage.VEL)
        qvel = velocity.get('qvel') if velocity is not None else None
        if qvel is not None:
            expected.add('qvel')
        if set(inputs) != expected or set(versions) != expected or (not set(stored_bindings) <= expected):
            raise SourcePlanIncomplete('forward captured source input keys differ')
        for name, field in (('qpos', 'qpos'), ('mocap_pos', 'mocap_pos'), ('mocap_quat', 'mocap_quat')):
            if name in inputs and inputs[name] is not attrs[field]:
                raise SourcePlanIncomplete('forward source input/record alias differs')
        if qvel is not None and inputs['qvel'] is not qvel:
            raise SourcePlanIncomplete('forward source VEL input alias differs')
        for name, version in versions.items():
            if version is not None and (not isinstance(version, numbers.Integral) or version < 0):
                raise SourcePlanIncomplete('forward stored source version domain differs')
        for name, attr in stored_bindings.items():
            if type(attr) is not str or len(attr) != len(bindings[name]) or attr != bindings[name]:
                raise SourcePlanIncomplete('forward captured source binding label differs')
        counts = dict(context['model_counts'])
        b = state.batch_size
        nm = int(sim._mjmodel.nmocap)
        shapes = {'qpos': (b, counts['nq']), 'qvel': (b, counts['nv']), 'mocap_pos': (b, nm, 3), 'mocap_quat': (b, nm, 4)}
        ledger = object.__getattribute__(sim, '__dict__').get('_original013_ownership')
        rows = []
        missing_custody = []

        def tensor(value, role, shape, dtype):
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != getattr(torch, dtype) or (TorchBackingAdapter.canonical_device(value.device) != 'mps:0') or (TorchBackingAdapter.canonical_device(state._device) != 'mps:0') or (not value.is_contiguous()):
                raise SourcePlanIncomplete('forward record source Tensor layout differs')
            token, observed_full, domain = TorchBackingAdapter.observe(value, placeholder=True)
            backing = None if ledger is None else ledger._backings.get(token)
            owned = backing is not None and backing['bytes'] == observed_full and (backing['device'] == domain) and bool(backing['resident'] or backing['created'] or backing['export'] or backing['pending'] or backing['borrows'])
            elements = 1
            for extent in shape:
                elements *= extent
            rows.append((role, shape, dtype, elements * (1 if dtype == 'bool' else 4), observed_full, domain, owned))
            if not owned:
                missing_custody.append(role)
        for name, value in inputs.items():
            tensor(value, 'forward.record.input.' + name, shapes[name], 'float32')
        if (attrs['row_epochs'] is None) != (row_valid is None):
            raise SourcePlanIncomplete('forward record original paired row metadata differs')
        if row_valid is not None:
            tensor(attrs['row_epochs'], 'forward.record.row_epochs', (b,), 'int32')
            tensor(row_valid, 'forward.record.row_valid', (b,), 'bool')
        result.update(header_and_input_structure_source_checked=True, source_input_and_row_tensor_rows=tuple(rows), missing_existing_backing_custody_roles=tuple(missing_custody), observed_full_bytes_validate_existing_ledger_only=True, stale_generations_and_versions_retained=True, no_reuse_validator_called=True, no_backing_registered=True, all_physical_stage_leaves_still_require_typed_sources=True)
        return result

    def _full_restore_preselector_value_source_terms(self, sim, state, context, known_tensors, source_schema, array_sources, program_prefix):
        """Source-bound value traversal before original selector allocation.
    
            Uncomposed containers stop without traversing their contents. This is
            not a HOST allocator/helper/error/queue admission or a native Plan.
            """
        visit = None
        try:
            import types
            import enum
            import numpy as np
            import torch
            import mujoco
            from .ownership_control_resource import original013_receipt_control_source_terms
            control_receipt_terms = original013_receipt_control_source_terms(self.source_seal)
            programs = program_prefix['source_program_objects']
            from .query_cache_sources import validate_geometry_distance_cache
            query_cache_source = validate_geometry_distance_cache(
                sim, simulation_tensors=(row[0] for row in known_tensors.values()))
            profile_metadata = self._full_restore_profile_metadata_source_terms(sim, state, context)
            profile_metadata_objects = profile_metadata['existing_metadata_objects']
            # The original lifecycle selector visits the bundled HOST model as
            # one program, retaining its readonly arrays/immutable instance tuple.
            # Validate every original field before treating that tuple as metadata;
            # it carries no Tensor/default/plugin state or snapshot callback.
            bundled = sim._bundled_plugin_model
            _original013_stateless_sdf_plugin_source(sim._mjmodel, bundled)
            immutable_sdf_metadata = None if bundled is None else bundled.instances
            forward_record = self._full_restore_forward_record_header_source_terms(sim, state, context)
            forward_containers=[]
            live_record=sim._forward_stages._record
            if live_record is not None:
                from .forward_context_sources import validate_forward_record
                validate_forward_record(self,sim,live_record,prior=self._original013_forward_publication,source_containers=forward_containers)
            forward_container_sources={id(value):(value,keys,label)for value,keys,label in forward_containers}

            enum_dictionary = {path: (kind, keys) for path, kind, keys in forward_record['source_enum_dictionary_rules']}
            program_paths = {path for path, unit, name, nullable in _ORIGINAL013_RESTORE_PROGRAM_SITES}
            dictionary = {}
            sequence = {}

            def add_dictionary(path, keys):
                dictionary.setdefault(path, set()).update(keys)
            for path, unit, name, nullable in _ORIGINAL013_RESTORE_PROGRAM_SITES:
                for u, c, relative, keys in _ORIGINAL013_RESTORE_VALUE_DICTIONARIES:
                    if (u, c) == (unit, name):
                        add_dictionary(path + relative, keys)
                for u, c, relative, arities in _ORIGINAL013_RESTORE_VALUE_SEQUENCES:
                    if (u, c) == (unit, name):
                        sequence[path + relative] = arities
            for path, keys in forward_record['source_dictionary_rules']:
                add_dictionary(path, keys)

            def source_path(path):
                for index in range(1, len(path)):
                    if path[:index] not in program_paths and type(path[index]) is str:
                        add_dictionary(path[:index], (path[index],))
            for group, terms in self._pieces:
                base = ('_state',) if group == 'state' else ()
                for term in terms.residents:
                    source_path(base + term.path)
                for view in getattr(terms, 'views', ()):
                    source_path(base + view.path)
                pairs = terms.aliases if group == 'core' else getattr(terms, 'exact_aliases', ())
                for path, owner in pairs:
                    source_path(base + path)
            for root in ('_smooth', '_passive'):
                outputs = object.__getattribute__(sim, root)._fk._workspace['outputs']
                expected_tree_count = int(sim._mjmodel.ntree)
                if type(outputs.get('ntree')) is not int or outputs['ntree'] != expected_tree_count:
                    raise SourcePlanIncomplete('restore original FK ntree metadata differs')
                add_dictionary((root, '_fk', '_workspace', 'outputs'), ('ntree',))
            position_shapes = {view.path[2]: view.shape for group, terms in self._pieces for view in getattr(terms, 'views', ()) if group == 'nested' and len(view.path) == 3 and (view.path[:2] == ('_smooth', '_position_views'))}
            if not position_shapes or sim._smooth._position_shapes != position_shapes:
                raise SourcePlanIncomplete('restore position shape metadata differs from constructor source views')
            add_dictionary(('_smooth', '_position_shapes'), tuple(position_shapes))
            for name, shape in position_shapes.items():
                sequence['_smooth', '_position_shapes', name] = (('tuple', len(shape)),)
            sequence['_integrator', '_velocity_modes'] = (('tuple', 4),)
            token = sim._coupled_constraints._candidate_generation_token
            if token is not None:
                if type(token) is not tuple or len(token) != 3 or token[0] is not sim._coupled_constraints or (type(token[1]) is not int) or (token[1] != sim._coupled_constraints._candidate_generation_epoch) or (type(token[2]) is not object):
                    raise SourcePlanIncomplete('restore original candidate-generation token source differs')
            sequence['_coupled_constraints', '_candidate_generation_token'] = (('tuple', 3),)
            current_keys = tuple((row[0] for row in source_schema))
            add_dictionary(('_last_coupled',), current_keys)
            add_dictionary(('_accepted_step',), ('system', 'accepted_mask', 'status', 'acceleration', 'input_time', 'generation', 'input_generation'))
            add_dictionary(('_accepted_step', 'system'), current_keys)
            add_dictionary(('_last_native_actuator_outputs',), ())
            nt = int(sim._mjmodel.ntree)
            sequence['_islands', 'partition', 'tree_dofs'] = (('list', nt),)
            sequence['_islands', 'partition', 'tree_bodies'] = (('list', nt),)
            sequence['_islands', 'partition', 'tree_dof_length'] = (('list', nt),)
            for index in range(nt):
                nd = int(sim._mjmodel.tree_dofnum[index])
                nb = int(sim._mjmodel.tree_bodynum[index])
                if not 0 <= nd <= int(sim._mjmodel.nv) or not 0 <= nb <= int(sim._mjmodel.nbody):
                    raise SourcePlanIncomplete('restore source compiled tree cardinality differs')
                sequence['_islands', 'partition', 'tree_dofs', index] = (('list', nd),)
                sequence['_islands', 'partition', 'tree_bodies', index] = (('list', nb),)
            common = self._plane_common_lifecycle_HOST_source_terms(sim, state, context)
            if common is not None:
                add_dictionary(('_coupled_constraints', '_common_ccd_layout'), common[1])
                add_dictionary(('_coupled_constraints', '_common_ccd_layout', 'words_per_query'), common[2])
            # 17:2x repair (armed-run-found defect, host-localized): the real
            # full-reset preselector visits every owner attribute, and the
            # armed diagnostic binding created by
            # MetalCoupledConstraints._final_refresh_trace_arm_at_prepare
            # had no value/container grammar (OFF builds lack the field
            # entirely, so every previous OFF family passed). The binding is
            # re-derived INDEPENDENTLY here from the frozen contract module,
            # the live lowered descriptor and the batch source; any unknown
            # key, tampered value or container-shape drift REFUSES through
            # this fail-closed equality before the dictionary rules below are
            # registered. The rules come from the re-derived expectation, not
            # from the stored dict, and visit() then re-checks key
            # membership/arity over the now-equal value. The ownership branch
            # (root/role/standalone) is derived from the constructor source
            # plan's own compiled coupled terms - see 17:16 review block
            # below - never from this mutable record.
            cc_attrs = object.__getattribute__(sim._coupled_constraints, '__dict__')
            frt_fields = tuple(name for name in ('_final_refresh_trace_extended',
                                                  '_final_refresh_trace_armed',
                                                  '_final_refresh_trace_generation',
                                                  '_final_refresh_trace_route',
                                                  '_final_refresh_trace_binding')
                               if name in cc_attrs)
            if frt_fields:
                from .final_refresh_trace_contract import (
                    FINAL_REFRESH_TRACE_TARGET_CASE,
                    FINAL_REFRESH_TRACE_BINDING_SELECTOR_SOURCE,
                    FINAL_REFRESH_TRACE_BINDING_OWNER_NOTE,
                    FINAL_REFRESH_TRACE_ROLE_PREFIX, FINAL_REFRESH_TRACE_ROLE_SUFFIX,
                    DTR_TARGET_ISLAND, DTR_TARGET_STAGE, DTR_TARGET_DOF,
                    final_refresh_trace_descriptor_signature,
                    final_refresh_trace_descriptor_refusals,
                    final_refresh_trace_plan_contract,
                    final_refresh_trace_suffix_words)
                cc = sim._coupled_constraints
                b_cc = cc.batch_size

                def frt_equal(value, expected_value):
                    if type(expected_value) is dict:
                        return (type(value) is dict and set(value) == set(expected_value)
                                and all(frt_equal(value[key], expected_value[key])
                                        for key in expected_value))
                    return type(value) is type(expected_value) and value == expected_value
                if (type(cc_attrs.get('_final_refresh_trace_extended')) is not bool
                        or cc_attrs['_final_refresh_trace_extended'] is not True
                        or type(cc_attrs.get('_final_refresh_trace_armed')) is not bool
                        or type(cc_attrs.get('_final_refresh_trace_generation')) is not int
                        or type(cc_attrs.get('_final_refresh_trace_route')) is not int
                        or type(frt_binding := cc_attrs.get('_final_refresh_trace_binding')) is not dict):
                    raise SourcePlanIncomplete('final refresh trace armed-owner field grammar is incomplete')
                if (type(b_cc) is not int or b_cc < 1 or type(state.batch_size) is not int
                        or state.batch_size != b_cc
                        or dict(context['selection_metadata'])['batch'] != b_cc
                        or b_cc > cc.limits.max_batch):
                    raise SourcePlanIncomplete('final refresh trace armed batch differs from the lifecycle batch source')
                frt_problems = list(final_refresh_trace_descriptor_refusals(cc.descriptor, b_cc))
                # 17:16 review: the expected ownership branch comes from the
                # VERIFIED constructor source plan's coupled resident terms,
                # never from the mutable binding being checked. This provider
                # IS the ledger's bound plan source (ledger._plan_source is
                # self), its diagnostic_contract row was compiled at
                # construction, and bind_constructor_coupled_creations
                # already compared contract.role against the ACTUAL compiled
                # resident birth role. A self-consistent rewrite of
                # owner_root/layout_contract/roles/standalone_diagnostic in
                # the stored dict therefore cannot select its own branch.
                coupled_terms = [terms for group, terms in self._pieces if group == 'coupled']
                if len(coupled_terms) != 1:
                    raise SourcePlanIncomplete('final refresh trace coupled source terms missing')
                plan_contract = coupled_terms[0].diagnostic_contract
                if plan_contract is None:
                    raise SourcePlanIncomplete('diagnostic owner fields exist but the constructor source plan carried no diagnostic layout contract; the integrated lifecycle never admits a standalone branch on stored metadata')
                if type(plan_contract) is not dict:
                    raise SourcePlanIncomplete('constructor plan diagnostic contract grammar differs')
                plan_role = plan_contract.get('role')
                if type(plan_role) is not str or not plan_role.startswith(FINAL_REFRESH_TRACE_ROLE_PREFIX) \
                        or not plan_role.endswith('.' + FINAL_REFRESH_TRACE_ROLE_SUFFIX):
                    raise SourcePlanIncomplete('constructor plan diagnostic contract role grammar differs')
                frt_root = plan_role[len(FINAL_REFRESH_TRACE_ROLE_PREFIX):
                                     -len('.' + FINAL_REFRESH_TRACE_ROLE_SUFFIX)]
                frt_contract = final_refresh_trace_plan_contract(b_cc, frt_root)
                if not frt_equal(frt_contract, plan_contract):
                    frt_problems.append('constructor plan diagnostic contract differs from its own re-derivation at the lifecycle batch/derived owner root')
                frt_expected = {
                    'target_case': FINAL_REFRESH_TRACE_TARGET_CASE['case'],
                    'descriptor_signature': final_refresh_trace_descriptor_signature(cc.descriptor, b_cc),
                    'descriptor_signature_matches_frozen_target': True,
                    'bound_dense_selector_dims20': cc_attrs['_final_refresh_trace_route'],
                    'selector_source': FINAL_REFRESH_TRACE_BINDING_SELECTOR_SOURCE,
                    'expected_capture': {
                        'world': FINAL_REFRESH_TRACE_TARGET_CASE['required_world'],
                        'stage': DTR_TARGET_STAGE, 'island': DTR_TARGET_ISLAND,
                        'dof': DTR_TARGET_DOF,
                        'accepted_iteration': FINAL_REFRESH_TRACE_TARGET_CASE['required_accepted_iteration']},
                    'layout_contract': frt_contract,
                    'plan_contract_role': plan_role,
                    'actual_creation_role': plan_role,
                    'owner_root': frt_root,
                    'standalone_diagnostic': False,
                    'diagnostic_accounting_words': final_refresh_trace_suffix_words(b_cc),
                    'diagnostic_accounting_bytes': frt_contract['diagnostic_bytes'],
                    'owner_note': FINAL_REFRESH_TRACE_BINDING_OWNER_NOTE}
                if frt_problems or not frt_equal(frt_binding, frt_expected):
                    raise SourcePlanIncomplete(
                        'final refresh trace binding differs from the independently re-derived source binding: '
                        + '; '.join(frt_problems[:8] or ['value/container mismatch'])[:400])
                add_dictionary(('_coupled_constraints', '_final_refresh_trace_binding'),
                               tuple(sorted(frt_expected)))
                add_dictionary(('_coupled_constraints', '_final_refresh_trace_binding',
                                'descriptor_signature'),
                               tuple(sorted(frt_expected['descriptor_signature'])))
                add_dictionary(('_coupled_constraints', '_final_refresh_trace_binding',
                                'expected_capture'),
                               tuple(sorted(frt_expected['expected_capture'])))
                add_dictionary(('_coupled_constraints', '_final_refresh_trace_binding',
                                'layout_contract'), tuple(sorted(frt_contract)))
            # 030425Z item 2 (armed-admission parity with the 17:2x DTR
            # repair): the CP4 writer trace (CWT1) owner fields ALWAYS exist
            # - the constructor sets _cwt_armed/_cwt_binding/
            # _cwt_instance_index on every build - and an armed binding
            # created by MetalCoupledConstraints.cp4_writer_trace_arm is a
            # populated nested dict the real full-reset preselector visits.
            # The default-off scalar shape is grammar-checked on every pass;
            # an armed (or consumed-but-retained) binding is re-derived
            # INDEPENDENTLY here from the frozen CWT module constants, the
            # live lowered descriptor npairs and the batch source (three-way
            # batch agreement). The lifecycle environment hook arms ONLY with
            # the frozen pinned target on instance 0, so a binding carrying
            # any other target or instance has no source here and refuses.
            # Dictionary rules come from the re-derived expectation, never
            # from the stored dict; any unknown key, tampered value,
            # bool-for-int, float impersonation or container-shape drift
            # REFUSES through this fail-closed equality BEFORE visit() sees
            # the value. Mirrors the DTR armed-binding grammar above.
            cwt_cc = sim._coupled_constraints
            cwt_fields = tuple(name for name in ('_cwt_armed', '_cwt_binding',
                                                  '_cwt_instance_index')
                               if name in cc_attrs)
            if cwt_fields and len(cwt_fields) != 3:
                raise SourcePlanIncomplete('CP4 writer trace owner field set is partial (fail closed)')
            if len(cwt_fields) == 3 and (
                    type(cc_attrs['_cwt_armed']) is not bool
                    or type(cc_attrs['_cwt_instance_index']) is not int
                    or type(cc_attrs['_cwt_binding']) not in (type(None), dict)):
                raise SourcePlanIncomplete('CP4 writer trace owner field grammar is incomplete')
            if len(cwt_fields) == 3 and cc_attrs['_cwt_armed'] and cc_attrs['_cwt_binding'] is None:
                raise SourcePlanIncomplete('CP4 writer trace armed owner carries no binding (fail closed)')
            if cc_attrs['_cwt_binding'] is not None:
                from .coupled_constraints import (
                    CWT_MAGIC, CWT_CFG_WORDS, CWT_REC_WORDS, CWT_SUFFIX_WORDS,
                    CWT_SUFFIX_BYTES, CWT_PAIR_CONST_WORDS, CWT_UNWRITTEN,
                    CWT_END, CWT_PINNED_TARGET, CWT_CFG_WINDOW_WORD,
                    CWT_REC_WINDOW_CAPTURE_WORD, CWT_WINDOW_OPEN,
                    CWT_WINDOW_CLOSED, CWT_ABI_NOTE, CWT_WINDOW_CLOSE_OWNER,
                    CWT_KERNEL_NAME, CWT_BUFFER_SLOT, CP4_WRITER_TRACE_ENV)
                b_cwt = cwt_cc.batch_size
                if (type(b_cwt) is not int or b_cwt < 1
                        or type(state.batch_size) is not int
                        or state.batch_size != b_cwt
                        or dict(context['selection_metadata'])['batch'] != b_cwt):
                    raise SourcePlanIncomplete('CP4 writer trace armed batch differs from the lifecycle batch source')
                if cc_attrs['_cwt_instance_index'] != 0:
                    raise SourcePlanIncomplete('CP4 writer trace binding exists on a non-first owner (fail closed)')
                cwt_base = CWT_PAIR_CONST_WORDS * max(int(cwt_cc.descriptor.npairs), 1)
                cwt_words = cwt_base + CWT_SUFFIX_WORDS
                cwt_expected = {
                    'schema': 'cwt1',
                    'transport': {'pair_const_lo_words': cwt_words,
                                  'pair_const_lo_bytes': 4 * cwt_words,
                                  'suffix_base_words': cwt_base,
                                  'suffix_words': CWT_SUFFIX_WORDS,
                                  'suffix_bytes': CWT_SUFFIX_BYTES,
                                  'kernel': CWT_KERNEL_NAME,
                                  'buffer_slot': CWT_BUFFER_SLOT,
                                  'abi_note': CWT_ABI_NOTE},
                    'cfg_words': CWT_CFG_WORDS, 'record_words': CWT_REC_WORDS,
                    'magic': hex(CWT_MAGIC), 'end_sentinel': hex(CWT_END),
                    'unwritten': hex(CWT_UNWRITTEN),
                    'target': dict(CWT_PINNED_TARGET),
                    'pinned_default': dict(CWT_PINNED_TARGET),
                    'env_gate': CP4_WRITER_TRACE_ENV,
                    'instance': 0,
                    'dispatch_window': {
                        'cfg_word': CWT_CFG_WINDOW_WORD,
                        'open_value': CWT_WINDOW_OPEN,
                        'closed_value': CWT_WINDOW_CLOSED,
                        'capture_word': CWT_REC_WINDOW_CAPTURE_WORD,
                        'close_owner': CWT_WINDOW_CLOSE_OWNER}}

                def cwt_equal(cwt_value, cwt_expected_value):
                    if type(cwt_expected_value) is dict:
                        return (type(cwt_value) is dict
                                and set(cwt_value) == set(cwt_expected_value)
                                and all(cwt_equal(cwt_value[key], cwt_expected_value[key])
                                        for key in cwt_expected_value))
                    return type(cwt_value) is type(cwt_expected_value) and cwt_value == cwt_expected_value
                if not cwt_equal(cc_attrs['_cwt_binding'], cwt_expected):
                    raise SourcePlanIncomplete(
                        'CP4 writer trace binding differs from the independently re-derived source binding: value/container mismatch')
                add_dictionary(('_coupled_constraints', '_cwt_binding'),
                               tuple(sorted(cwt_expected)))
                add_dictionary(('_coupled_constraints', '_cwt_binding', 'transport'),
                               tuple(sorted(cwt_expected['transport'])))
                add_dictionary(('_coupled_constraints', '_cwt_binding', 'target'),
                               tuple(sorted(cwt_expected['target'])))
                add_dictionary(('_coupled_constraints', '_cwt_binding', 'pinned_default'),
                               tuple(sorted(cwt_expected['pinned_default'])))
                add_dictionary(('_coupled_constraints', '_cwt_binding', 'dispatch_window'),
                               tuple(sorted(cwt_expected['dispatch_window'])))
            arrays, declared_arrays = array_sources
            missing = []
            opaque = []

            def visit(value, path):
                kind = type(value)
                if path == ('_geometry_distance_query',) and query_cache_source is not None:
                    if value is not query_cache_source['cache_reference']:
                        raise SourcePlanIncomplete('retained query cache source identity changed')
                    return
                if immutable_sdf_metadata is not None and value is immutable_sdf_metadata:
                    return
                metadata = profile_metadata_objects.get(id(value))
                if metadata is not None and metadata is value:
                    return
                if isinstance(value, torch.Tensor):
                    source = known_tensors.get(id(value))
                    if source is None or source[0] is not value:
                        raise SourcePlanIncomplete('restore preselector Tensor lacks typed source: ' + repr(path))
                    return
                if kind is frozenset and path == ('_history_program', '_kinds'):
                    if int(sim._mjmodel.nhistory) != 0 or len(value) != 0:
                        raise SourcePlanIncomplete('restore original zero-history kind set differs')
                    return
                if kind is np.ndarray:
                    if value.flags.writeable:
                        source = arrays.get(id(value))
                        if source is None or source[0] is not value:
                            raise SourcePlanIncomplete('restore preselector mutable array lacks typed source: ' + repr(path))
                    return
                source = programs.get(id(value))
                if source is not None and source[0] is value:
                    return
                if kind in (type(None), bool, int, float, complex, str, bytes, object, types.FunctionType, types.MethodType, types.ModuleType, type, enum.EnumType, torch.device, torch.dtype):
                    return
                if isinstance(value, np.generic):
                    return
                if kind is dict:
                    enumeration = enum_dictionary.get(path)
                    forward_source=forward_container_sources.get(id(value))
                    if forward_source is not None:
                        if forward_source[0]is not value:raise SourcePlanIncomplete('forward source container identity collision')
                        keys=forward_source[1]
                        enumeration=None
                    else:keys = dictionary.get(path) if enumeration is None else enumeration[1]
                    if keys is None:
                        missing.append(path)
                        return
                    if len(value) > len(keys):
                        raise SourcePlanIncomplete('restore preselector dictionary exceeds source arity: ' + repr(path))
                    max_key = max((len(key) for key in keys), default=0) if enumeration is None else 0
                    for key, item in value.items():
                        if enumeration is not None:
                            if type(key) is not enumeration[0] or key not in keys:
                                raise SourcePlanIncomplete('restore preselector unknown source enum dictionary key: ' + repr(path))
                        elif type(key) is not str or len(key) > max_key or key not in keys:
                            raise SourcePlanIncomplete('restore preselector unknown source dictionary key: ' + repr(path))
                        visit(item, path + (key,))
                    return
                if kind in (tuple, list):
                    arities = sequence.get(path)
                    if arities is None:
                        missing.append(path)
                        return
                    tag = 'tuple' if kind is tuple else 'list'
                    if (tag, len(value)) not in arities:
                        raise SourcePlanIncomplete('restore preselector sequence source cardinality differs: ' + repr(path))
                    for index, item in enumerate(value):
                        visit(item, path + (index,))
                    return
                if kind is mujoco.MjModel or kind.__module__.startswith('torch.'):
                    opaque.append(path)
                    return
                missing.append(path)
            # Match the strict program-prefix validator's constructor-count
            # exclusions. An absent source compaction has no output to visit.
            # Every present site's original type/field/alias checks precede
            # this reverse identity lookup; no nullable rule is broadened.
            lowering = dict(context['lowering_counts'])
            absent_compaction_roots = tuple(
                ('_coupled_constraints', field)
                for field, count in (('_pair_compaction', 'npairs'),
                                     ('_slot_compaction', 'ncontacts_max'))
                if lowering[count] == 0)
            for program, unit, name, allowed in programs.values():
                path = next((path for path, u, c, nullable in _ORIGINAL013_RESTORE_PROGRAM_SITES
                             if path[:2] not in absent_compaction_roots and
                             (u, c) == (unit, name) and
                             self._restore_source_program_at(sim, path, nullable) is program))
                for field, value in object.__getattribute__(program, '__dict__').items():
                    if program is sim and field == '_original013_ownership':
                        continue
                    visit(value, path + (field,))
            return dict(source_complete=False, source_query_cache_terms=None if query_cache_source is None else {key: value for key, value in query_cache_source.items() if key != 'cache_reference'}, source_control_receipt_terms=control_receipt_terms, source_forward_record_terms=forward_record, source_profile_metadata_terms=profile_metadata, source_value_rules_complete=False, source_container_structure_rules_complete=not missing, field_scalar_type_extent_alias_rules_complete=False, uncomposed_source_paths=tuple(missing), opaque_existing_leaf_paths=tuple(opaque), source_dictionary_entry_upper=sum((len(keys) for keys in dictionary.values())), source_sequence_item_upper=sum((max((n for tag, n in arities)) for arities in sequence.values())), actual_graph_counts_as_bounds=False, metadata_contents_read=False, original_selector_not_called=True, HOST_allocator_helper_error_complete=False, whole_entry_eligible=False)
        finally:
            visit = None

    @staticmethod
    def _restore_source_mapping_header(value, keys):
        if value is None:
            return
        if type(value) is not dict or len(value) > len(keys):
            raise SourcePlanIncomplete('restore preselector mapping exceeds independent source arity')
        maximum = max((len(key) for key in keys), default=0)
        for key in value:
            if type(key) is not str or len(key) > maximum or key not in keys:
                raise SourcePlanIncomplete('restore preselector mapping key differs from source')

    @staticmethod
    def _restore_source_program_at(sim, path, nullable=False):
        value = sim
        for name in path:
            if value is None and nullable:
                return None
            attrs = object.__getattribute__(value, '__dict__')
            if name not in attrs:
                if nullable:
                    return None
                raise SourcePlanIncomplete('restore source program path missing')
            value = attrs[name]
        return value

    def _lifecycle_source_terms(self, operation, checked, sim, state, *, inputs):
        from mujoco_metal.sensor_lifecycle import _original013_lifecycle_storage_plan
        from mujoco_metal.operation_ownership import TorchBackingAdapter
        source_program_prefix = None
        if operation in ('restore', 'reset'):
            self._check_original013_binding_witnesses(sim)
            source_program_prefix = self._full_restore_program_attribute_source_terms(sim)
            original_plugins = object.__getattribute__(sim, '__dict__').get('_native_plugins')
            if type(original_plugins) is not tuple or len(original_plugins) != 0:
                raise SourcePlanIncomplete('restore preselector plugin value grammar uncomposed')
            current = object.__getattribute__(sim, '__dict__').get('_last_coupled')
            self._restore_source_mapping_header(current, _ORIGINAL013_RESTORE_CURRENT_KEY_UPPER)
            previous = object.__getattribute__(sim, '__dict__').get('_accepted_step')
            if previous is not None:
                self._restore_source_mapping_header(previous, _ORIGINAL013_RESTORE_ACCEPTED_KEY_UPPER)
                system = previous.get('system')
                self._restore_source_mapping_header(system, _ORIGINAL013_RESTORE_CURRENT_KEY_UPPER)
        plugins = tuple(getattr(sim, '_native_plugins', ()))
        if plugins:
            raise SourcePlanIncomplete('original lifecycle plugin callback/source/payload bound before device_snapshot_bytes remains OPEN')
        births = ()
        energy_terms = None
        if operation == 'restore':
            staging = checked['checked_staging']
            if type(staging) is not dict or type(staging.get('new_energy_storage')) is not bool:
                raise SourcePlanIncomplete('original checked restore energy-prefix selection required')
            if staging['new_energy_storage']:
                energy_terms = compile_original013_energy_storage_terms(sim._mjmodel, profile=state.profile.name, batch_size=state.batch_size, device=state._device.type)
                births = original013_restore_energy_births(energy_terms)
        import math
        context = dict(self._constructor_source_context or ())
        counts, lowering = (dict(context['model_counts']), dict(context['lowering_counts']))
        b, nv, nr, nc = (int(state.batch_size), counts['nv'], lowering['nr'], lowering['ncontacts_max'])
        ledger = vars(sim).get('_original013_ownership')
        if operation not in ('restore', 'reset') or b < 1 or b != dict(context['selection_metadata'])['batch'] or (b != sim._coupled_constraints.batch_size) or (b > sim._coupled_constraints.limits.max_batch) or (context.get('profile') != 'integrated_euler_v1') or (context.get('device') != 'mps') or (ledger is None) or (ledger._plan_source is not self) or (ledger._sim() is not sim):
            raise SourcePlanIncomplete('whole lifecycle typed source selection/owner not composed')
        known, source_schema = self._declare_original013_current_source_inputs(sim, state, ledger=ledger, model=sim._mjmodel, cc=sim._coupled_constraints, counts=counts, lowering=lowering, b=b, nv=nv, nr=nr, nc=nc)
        source_arrays = None
        source_values = None
        if operation in ('restore', 'reset'):
            source_arrays = self._declare_full_restore_HOST_array_sources(sim, state, context)
            source_values = self._full_restore_preselector_value_source_terms(sim, state, context, known, source_schema, source_arrays, source_program_prefix)
            if not source_values['source_container_structure_rules_complete']:
                raise SourcePlanIncomplete('restore preselector source value/container grammar remains incomplete; original metadata selector not called: ' + repr(source_values['uncomposed_source_paths']))
        storage_plan = _original013_lifecycle_storage_plan(sim)
        frame = freeze_original013_lifecycle_capture(sim, plugins, storage_plan, ())
        _, stats = storage_plan
        slots, layouts, operands, declarations = ([], [], [], [])
        device_clone_payload = 0
        clone_copy_operand_upper_bytes = 0
        other_device_clone_payload = []
        domain = TorchBackingAdapter.canonical_device(state._device)
        widths = {'float32': 4, 'int32': 4, 'int64': 8, 'bool': 1, 'uint8': 1}
        for tensor in stats['tensor_objects']:
            source = known.get(id(tensor))
            if source is None or source[0] is not tensor:
                raise SourcePlanIncomplete('lifecycle selected Tensor lacks an independent source declaration')
            _, shape, dtype, label, gather = source
            elements = math.prod(shape)
            if elements > (1 << 31) - 1 or dtype not in widths:
                raise SourcePlanIncomplete('lifecycle source clone address/dtype not composed')
            actual_domain = TorchBackingAdapter.canonical_device(tensor.device)
            if actual_domain != domain:
                raise SourcePlanIncomplete('lifecycle mixed-device source declarations remain OPEN')
            payload = elements * widths[dtype]
            slots.append(('rollback_tensor', payload))
            layouts.append((shape, dtype, domain))
            declarations.append((label, shape, dtype, domain, payload, gather))
            operands.append((shape, tuple(tensor.stride()), int(tensor.storage_offset()), widths[dtype], int(tensor.untyped_storage().nbytes()), domain))
            device_clone_payload += payload
            clone_copy_operand_upper_bytes += gather
        if type(stats['mps_clone_bytes']) is not int or stats['mps_clone_bytes'] != device_clone_payload:
            raise SourcePlanIncomplete('lifecycle selector statistics differ from independent source clones')
        prefix_slots, prefix_layouts = ([], [])
        if energy_terms is not None:
            for term in energy_terms.residents + energy_terms.pending_temporaries:
                prefix_slots.append((term.role, term.payload_bytes))
                prefix_layouts.append((term.shape, term.dtype, TorchBackingAdapter.canonical_device(energy_terms.device)))
        prefix_operations = []
        if operation == 'restore':
            staging = checked['checked_staging']
            batch = int(state.batch_size)
            width = int(sim._mjmodel.nsensordata)
            torch = state._torch

            def checked_host(site, metadata, shape, dtype):
                expected_bytes = 4
                for extent in shape:
                    expected_bytes *= extent
                if type(metadata) is not tuple or len(metadata) != 3 or metadata != (shape, dtype, expected_bytes):
                    raise SourcePlanIncomplete('original checked restore HOST staging differs: ' + site)

            def prefix(role, shape, dtype, source_operation):
                count = 1
                for extent in shape:
                    count *= extent
                size = count * (8 if dtype == 'int64' else 4)
                prefix_slots.append((role, size))
                prefix_layouts.append((shape, dtype, domain))
                prefix_operations.append((role, source_operation, shape, dtype, domain))
            energy = staging.get('energy')
            if energy is not None:
                checked_host('energy', energy, (batch, 2), 'float32')
                prefix('restore.staging.energy', (batch, 2), 'float32', 'original_as_tensor_HOST')
            if staging['new_energy_storage'] and energy is None:
                raise SourcePlanIncomplete('original new energy storage requires checked energy payload')
            checked_host('flags', staging.get('flags'), (batch, 2), 'int32')
            prefix('restore.staging.flags', (batch, 2), 'int32', 'original_as_tensor_HOST')
            selection = staging.get('selection')
            selected = None
            if selection is not None:
                if type(selection) is not tuple or len(selection) != 3 or type(selection[0]) is not tuple or (len(selection[0]) != 1) or (type(selection[0][0]) is not int) or (not 0 < selection[0][0] <= batch) or (selection[1] != 'int64') or (selection[2] != 8 * selection[0][0]):
                    raise SourcePlanIncomplete('original checked restore selection metadata differs')
                selected = selection[0][0]
                prefix('restore.sensor_diagnostics.index', (selected,), 'int64', 'original_as_tensor_HOST')
            diagnostics = staging.get('diagnostics')
            if type(diagnostics) is not tuple or len(diagnostics) != 2:
                raise SourcePlanIncomplete('original checked diagnostic source pair required')
            for attr, payload, shape, dtype in (('_raw_sensordata', diagnostics[0], (batch, width), 'float32'), ('_sensor_plugin_status', diagnostics[1], (batch,), 'int32')):
                current = getattr(sim, attr, None)
                if payload is not None:
                    checked_host(attr, payload, shape, dtype)
                if payload is None and selected is None:
                    continue
                if payload is None and current is None:
                    continue
                if current is not None:
                    if not isinstance(current, torch.Tensor) or tuple(current.shape) != shape or str(current.dtype) != 'torch.' + dtype or (TorchBackingAdapter.canonical_device(current.device) != domain):
                        raise SourcePlanIncomplete('original diagnostic staging source owner/layout differs: ' + attr)
                prefix('restore.sensor_diagnostics.' + attr + '.staged', shape, dtype, 'original_zeros' if current is None else 'original_clone')
                prefix('restore.sensor_diagnostics.' + attr + '.source', shape, dtype, 'original_zeros' if payload is None else 'original_as_tensor_HOST')
                if selected is not None:
                    selected_shape = (selected,) + shape[1:]
                    prefix('restore.sensor_diagnostics.' + attr + '.selected', selected_shape, dtype, 'original_index_select')
        state_restore_slots, state_restore_layouts = ([], [])
        if operation == 'restore':
            state_pieces = [terms for name, terms in self._pieces if name == 'state']
            if len(state_pieces) != 1 or not isinstance(state_pieces[0], StateConstructorTerms):
                raise SourcePlanIncomplete('original constructor state source blueprint missing')
            blueprint = {term.path: term for term in state_pieces[0].residents}
            if len(blueprint) != len(state_pieces[0].residents):
                raise SourcePlanIncomplete('original state source blueprint has duplicate owners')
            for role, kind, path, dtype, mode, guards in _ORIGINAL013_STATE_RESTORE_SOURCE_SITES:
                if mode == 'full' and selected is not None or (mode == 'selected' and selected is None):
                    continue
                if any((guard not in blueprint for guard in guards)):
                    continue
                if path == ('@selection',):
                    if selected is None or dtype != 'int64':
                        raise SourcePlanIncomplete('original selected state restore index source differs')
                    shape = (selected,)
                else:
                    if path not in blueprint or blueprint[path].dtype != dtype:
                        raise SourcePlanIncomplete('original state restore source field/dtype differs: ' + role)
                    shape = blueprint[path].shape
                    if kind == 'selected':
                        if selected is None or not shape or shape[0] != batch:
                            raise SourcePlanIncomplete('original state restore selected source shape differs')
                        shape = (selected,) + shape[1:]
                count = 1
                for extent in shape:
                    count *= extent
                state_restore_slots.append((role, count * (8 if dtype == 'int64' else 4)))
                state_restore_layouts.append((shape, dtype, domain))
        body_terms = None if operation != 'restore' else self._full_restore_body_source_terms(inputs, checked, sim, state, context)
        HOST_array_terms = None if operation not in ('restore', 'reset') else self._full_restore_HOST_array_source_terms(sim, state, context, storage_plan, _source_arrays=source_arrays)
        program_attribute_terms = None if operation not in ('restore', 'reset') else self._full_restore_program_attribute_source_terms(sim, storage_plan)
        return {'source_complete': False, 'source_preselector_value_terms': source_values, 'source_program_attribute_terms': program_attribute_terms, 'source_body_terms': body_terms, 'source_HOST_array_terms': HOST_array_terms, 'candidate_root_before_image': frame, 'source_rollback_declarations': tuple(declarations), 'source_rollback_slots': tuple(slots), 'source_rollback_layouts': tuple(layouts), 'MPS_clone_copy_operand_upper_bytes': clone_copy_operand_upper_bytes, 'HOST_rollback_sources_complete': False, 'observed_rollback_slots': tuple(slots), 'observed_rollback_layouts': tuple(layouts), 'original_clone_operands': tuple(operands), 'device_clone_logical_payload': device_clone_payload, 'other_device_clone_logical_payloads': tuple(other_device_clone_payload), 'HOST_array_clone_logical_payload': None if HOST_array_terms is None else HOST_array_terms['source_array_clone_payload_bytes'], 'source_original_prefix_slots': tuple(prefix_slots), 'source_original_prefix_layouts': tuple(prefix_layouts), 'source_restore_staging_operations': tuple(prefix_operations), 'source_state_restore_slots': tuple(state_restore_slots), 'source_state_restore_layouts': tuple(state_restore_layouts), 'source_pending_energy_births': births, 'remaining': ('typed source expectations independent of current observations', 'all original staged/reset/restore body operations and shared callers', 'clone preserve-format/gather and per-view backend/address proof', 'HOST metadata/helper/callback and mixed-device source charging', 'full old/new/live/stale/export/pending/error/completion custody')}

    def mark_constructor_admitted(self, scope, sim, state, *, metadata, staging):
        """Consume this exact source constructor only AFTER actual admission.

    DeviceState calls this while it is still the RHS of sim._state assignment;
    the exact supplied state, not a not-yet-published attribute, owns the edge.
    This neither builds a plan nor admits storage or completes queued work.
    """
        from mujoco_metal.operation_ownership import Operation
        if not isinstance(scope, Operation) or scope.name != 'construct' or (not scope._active) or (scope.parent is not None) or (scope._root is not scope) or (scope._plan is None) or (scope._plan.operation != 'construct') or (scope._plan.source_seal != self.source_seal) or (scope._phases != {'construct_before_first_device'}):
            raise SourcePlanIncomplete('constructor transition lacks exact admitted root/source phase')
        ledger = scope._ledger
        if ledger._sim() is not sim or ledger._plan_source is not self or self.owner_ref() is not sim or (self._state_ref() is not state) or (self._metadata is not metadata) or (self._staging is not staging) or self._constructor_consumed or (self._pieces is None):
            raise SourcePlanIncomplete('constructor transition owner/staging/source changed or already consumed')
        pending = ledger._pending.get(scope._serial)
        if pending is None or pending['remaining'] != scope._plan.additional_bytes or pending['tokens'] or pending['borrows'] or scope._used or scope._created_slots:
            raise SourcePlanIncomplete('constructor transition has no untouched admitted prefix')
        import torch
        import torch.utils.deterministic
        if self._constructor_empty_fill_mode is None or self._constructor_empty_fill_mode != (bool(torch.are_deterministic_algorithms_enabled()), bool(torch.utils.deterministic.fill_uninitialized_memory)):
            scope._root._unknown_prefix = True
            raise SourcePlanIncomplete('constructor source mode changed before first device allocation')
        context = dict(self._constructor_source_context or ())
        if context.get('source_seal') != self.source_seal or context.get('state_model_fingerprint') != state._model_fingerprint or context.get('state_profile_fingerprint') != state._profile_fingerprint or (context.get('descriptor_fingerprint') != state.profile.descriptor_fingerprint) or (context.get('profile') != state.profile.name) or (context.get('device') != state._device.type):
            scope._root._unknown_prefix = True
            raise SourcePlanIncomplete('constructor source identity labels changed before first device allocation')
        self._constructor_consumed = True

    def publish_constructor_owners(self, scope, sim):
        if self.owner_ref() is not sim or self._state_ref() is not sim._state or (not self._constructor_consumed) or (self._pieces is None) or (scope._plan is None) or (scope._plan.source_seal != self.source_seal):
            raise SourcePlanIncomplete('constructor publication has no exact admitted owner/source')
        import torch
        import torch.utils.deterministic
        if self._constructor_empty_fill_mode is None or self._constructor_empty_fill_mode != (bool(torch.are_deterministic_algorithms_enabled()), bool(torch.utils.deterministic.fill_uninitialized_memory)):
            scope._root._unknown_prefix = True
            raise SourcePlanIncomplete('constructor source mode changed before owner publication')
        context = dict(self._constructor_source_context or ())
        if context.get('source_seal') != self.source_seal or context.get('state_model_fingerprint') != sim._state._model_fingerprint or context.get('state_profile_fingerprint') != sim._state._profile_fingerprint or (context.get('descriptor_fingerprint') != sim._state.profile.descriptor_fingerprint) or (context.get('profile') != sim._state.profile.name) or (context.get('device') != sim._state._device.type):
            scope._root._unknown_prefix = True
            raise SourcePlanIncomplete('constructor source identity labels changed before owner publication')
        verifiers = {'state': bind_constructor_state_creations, 'direct': bind_constructor_direct_creations, 'core': bind_constructor_core_program_creations, 'nested': bind_constructor_smooth_passive_creations, 'coupled': bind_constructor_coupled_creations, 'energy': bind_constructor_energy_creations, 'component': bind_constructor_component_creations, 'implicit': bind_constructor_implicit_creations, 'secondary': bind_constructor_secondary_creations, 'sensors': bind_constructor_sensor_creations, 'flex': bind_constructor_flex_creations}
        for name, terms in self._pieces:
            verifiers[name](scope, sim, terms)
        selected = publish_constructor_owners(scope, sim)
        self._metadata = self._staging = None
        self._stage_original013_constructor_birth_catalog(scope, sim, selected)
        self._stage_original013_constructor_binding_witnesses(scope, sim)
        self._commit_original013_constructor_binding_witnesses(scope, sim)
        self._commit_original013_constructor_birth_catalog(scope, sim)

    def abort_constructor_publication(self, scope, sim):
        """Invalidate only this constructor's metadata after a caught error.

        The construction caller supplies the actual exception boundary. The
        operation's nominal-success flag is not completion or error evidence.
        No queue custody, ledger entry or native value is retired here.
        """
        if self._original013_constructor_birth_catalog_state == ('invalid', None):
            if self.owner_ref() is not sim or (scope is not None and scope._ledger._plan_source is not self):
                raise SourcePlanIncomplete('repeated constructor abort has another source owner')
            return
        if self._original013_constructor_birth_catalog_state == ('empty', None):
            return
        self._abort_original013_constructor_birth_catalog(scope, sim)
        self._original013_binding_witness_state = ('invalid', None)

    def validate_lifecycle_capture(self, scope, sim, plugins, storage_plan, plugin_bindings, *, pending_energy=None):
        from mujoco_metal.operation_ownership import Operation
        if not isinstance(scope, Operation) or not scope._active or scope._ledger._plan_source is not self or (scope._ledger._sim() is not sim) or (scope._plan is None) or (scope._plan.source_seal != self.source_seal) or (scope._plan.operation != scope.name) or (scope.name not in ('reset', 'restore')):
            raise SourcePlanIncomplete('lifecycle source selection has no exact admitted operation')
        if self.owner_ref() is not sim or self._state_ref() is not sim._state or (not self._constructor_consumed) or (self._metadata is not None) or (self._staging is not None):
            raise SourcePlanIncomplete('lifecycle source owner/publication changed')
        if scope.name == 'restore' and scope._phases != {'restore_entry', 'restore_checked'}:
            raise SourcePlanIncomplete('restore lifecycle capture precedes exact checked source handoff')
        expected = scope._plan.lifecycle_capture
        if expected is None:
            raise SourcePlanIncomplete('complete pre-mutation lifecycle source selection missing')
        validate_original013_lifecycle_births(scope, sim, pending_energy=pending_energy)
        actual = freeze_original013_lifecycle_capture(sim, plugins, storage_plan, plugin_bindings)
        if not match_original013_lifecycle_capture(expected, actual):
            raise SourcePlanIncomplete('actual lifecycle owner/alias/metadata/plugin selection changed')

    def prepare_model_adoption(self, scope, sim, fresh):
        """Prepare existing old+fresh ownership handoff; never admit new work.

    The complete replacement plan must already reserve FULL_NEW alongside
    every old live/error/export/pending owner. Fresh construction must have
    passed its own complete source plan/publication. This method copies no
    Tensor values and changes no model/state/provider until runtime commit.
    """
        import weakref
        from mujoco_metal.operation_ownership import OwnershipLedger, PreparedAdoption
        if self.owner_ref() is not sim or self._state_ref() is not sim._state or (not self._constructor_consumed) or (scope.name != 'replace_model') or (not scope._active) or (scope._plan is None) or (scope._plan.source_seal != self.source_seal) or (scope._ledger._sim() is not sim) or (scope._ledger._plan_source is not self) or (fresh is sim) or (type(fresh) is not type(sim)):
            raise SourcePlanIncomplete('model adoption has no exact complete source owner')
        fresh_ledger = vars(fresh).get('_original013_ownership')
        if not isinstance(fresh_ledger, OwnershipLedger) or fresh_ledger._sim() is not fresh or fresh_ledger._seal != self.source_seal or (fresh_ledger._device != scope._ledger._device):
            raise SourcePlanIncomplete('fresh constructor source/device owner mismatch')
        source = fresh_ledger._plan_source
        if type(source) is not type(self) or source.source_seal != self.source_seal or source.owner_ref() is not fresh or (source._state_ref() is not fresh._state) or (not source._constructor_consumed) or (source._metadata is not None) or (source._staging is not None):
            raise SourcePlanIncomplete('fresh constructor source publication incomplete')
        if (type(scope._replacement_source) is not weakref.ReferenceType or
                scope._replacement_source() is not source):
            raise SourcePlanIncomplete('fresh adoption source differs from actual before-first-device reservation')
        selected = select_constructor_owners(fresh)
        if selected.unresolved_python_owners:
            raise SourcePlanIncomplete('fresh model has unresolved Python owners')
        self._model_adoption_cross_owner_source_terms(scope, sim, fresh)
        self._check_original013_constructor_birth_catalog(sim)
        source._check_original013_constructor_birth_catalog(fresh)
        seen = {}
        mappings = []
        for group, terms in source._pieces:
            for term in terms.residents:
                tensor = fresh._state if group == 'state' else fresh
                for key in term.path:
                    tensor = tensor[key] if type(tensor) in (dict, tuple, list) else object.__getattribute__(tensor, '__dict__')[key]
                token, size, device = scope._ledger._observe(tensor)
                if (tuple(tensor.shape) != term.shape or str(tensor.dtype) != 'torch.' + term.dtype or
                        size != term.payload_bytes or device != 'mps:0' or
                        tensor.storage_offset() != 0 or not tensor.is_contiguous()):
                    raise SourcePlanIncomplete('fresh replacement resident differs from independent constructor source')
                identity = (size, device)
                if token in seen and seen[token] != identity:
                    raise SourcePlanIncomplete('fresh backing extent/device changed')
                seen[token] = identity
                mappings.append(('replacement_fresh_resident.' + term.role, tensor))
        if {scope._ledger._observe(tensor)[0] for tensor in selected.tensors} != set(seen):
            raise SourcePlanIncomplete('fresh published owner selection differs from declared resident backing union')
        provider = object.__new__(type(self))
        provider.__dict__.update(source.__dict__)
        provider.owner_ref = weakref.ref(sim)
        provider._state_ref = weakref.ref(sim._state)
        self._prepare_original013_preserved_passive_cache(scope, sim, provider)
        self._stage_model_adoption_catalog(scope, sim, fresh, provider)
        self._stage_original013_adoption_binding_witnesses(scope, sim, fresh, provider)
        return PreparedAdoption(self.source_seal, provider, weakref.ref(sim), tuple(mappings), selected.tensors)

def make_original013_constructor_source(source_seal):
    """Existing bootstrap callback, deliberately not registered/activated."""

    def factory(sim, metadata, state, staging):
        provider = Original013ConstructorSource(sim, metadata, state, staging, source_seal)
        return (source_seal, provider)
    return factory

@dataclass(frozen=True)
class ConstructorEnergyTerms:
    profile: str
    device: str
    residents: tuple
    pending_temporaries: tuple
    source_metadata: tuple
    unresolved: tuple

def compile_constructor_energy_terms(model, *, recipe, device='mps'):
    """Actual original energy helper backing roles; not an operation peak."""
    import math
    import numpy as np
    from mujoco_metal.energy import energy_storage_enabled
    if not isinstance(recipe, ConstructorProgramRecipe) or device not in ('mps', 'cpu'):
        raise TypeError('actual original constructor recipe/device required')
    selected = any((root == 'energy_storage' for root, unit, kind in recipe.helpers))
    if selected != energy_storage_enabled(model):
        raise SourcePlanIncomplete('original energy helper selection differs')
    if not selected:
        return ConstructorEnergyTerms(recipe.profile, device, (), (), (('enabled', False),), ())
    return compile_original013_energy_storage_terms(model, profile=recipe.profile, batch_size=dict(recipe.selection_metadata)['batch'], device=device)

def compile_original013_energy_storage_terms(model, *, profile, batch_size, device='mps'):
    """Exact original materialized helper layout, independent of constructor selection.

    Original restore may build this storage for manual energy even when the
    model option/sensors are disabled. This changes no model flag or producer.
    The layout is not the complete restore/constructor bound or admission.
    """
    import math
    import numpy as np
    if type(profile) is not str or not profile or device not in ('mps', 'cpu'):
        raise SourcePlanIncomplete('actual energy source profile/device required')
    b = _count('batch', batch_size, 1)
    nq, nb, nj, nt = (int(getattr(model, n)) for n in ('nq', 'nbody', 'njnt', 'ntendon'))
    edge_pairs = []
    flex_dim = np.asarray(model.flex_dim)
    flex_rigid = np.asarray(model.flex_rigid)
    edge_adr = np.asarray(model.flex_edgeadr)
    edge_num = np.asarray(model.flex_edgenum)
    edge_rigid = np.asarray(model.flexedge_rigid)
    rest = np.asarray(model.flexedge_length0, dtype=np.float32)
    edge_stiffness = np.asarray(model.flex_edgestiffness, dtype=np.float32)
    for fid in range(int(model.nflex)):
        if bool(flex_rigid[fid]) or int(flex_dim[fid]) > 1:
            continue
        for edge in range(int(edge_adr[fid]), int(edge_adr[fid]) + int(edge_num[fid])):
            if not bool(edge_rigid[edge]) and float(edge_stiffness[fid]) != 0.0:
                edge_pairs.append((edge, float(rest[edge]), float(edge_stiffness[fid])))
    edges = len(edge_pairs)
    resident, pending = ([], [])

    def add(field, shape, dtype='float32', temporary=False):
        if any((type(n) is not int or n < 0 for n in shape)):
            raise SourcePlanIncomplete('invalid energy source shape')
        n = math.prod(shape)
        if n > (1 << 31) - 1:
            raise SourcePlanIncomplete('energy source allocation exceeds int32 elements: ' + field)
        term = ConstructorDirectTerm('constructor.energy.' + field, () if temporary else (field,), tuple(shape), dtype, n, 4, 4 * n)
        (pending if temporary else resident).append(term)
    add('_energy', (b, 2))
    add('_energy_stage', (b, 2))
    add('_energy_computed', (b, 2), 'int32')
    add('_energy_body_mass', (max(nb - 1, 1),))
    if nb > 1:
        add('pending.body_mass_upload', (nb - 1,), temporary=True)
    add('_energy_gravity', (3,))
    add('_energy_qpos_spring', (max(nq, 1),))
    if nq:
        add('pending.qpos_spring_upload', (nq,), temporary=True)
    add('_energy_joint_int', (3 * max(nj, 1),), 'int32')
    add('_energy_joint_float', (3 * max(nj, 1),))
    add('_energy_tendon_int', (4 * max(nt, 1),), 'int32')
    add('_energy_tendon_float', (5 * max(nt, 1),))
    add('_energy_flex_int', (max(edges, 1),), 'int32')
    add('_energy_flex_float', (2 * max(edges, 1),))
    add('_energy_position_dims', (12 + b,), 'int32')
    roles = [t.role for t in resident + pending]
    if len(roles) != len(set(roles)):
        raise SourcePlanIncomplete('duplicate energy creation source role')
    host_numpy = [('energy_jint', 12 * max(nj, 1)), ('energy_jfloat', 12 * max(nj, 1)), ('energy_tint', 16 * max(nt, 1)), ('energy_tfloat', 20 * max(nt, 1)), ('flex_int', 4 * max(edges, 1)), ('flex_float', 8 * max(edges, 1))]
    for name, operand in (('body_mass', np.asarray(model.body_mass)[1:]), ('gravity', np.asarray(model.opt.gravity)), ('qpos_spring', np.asarray(model.qpos_spring))):
        if name != 'gravity' and operand.size == 0:
            continue
        host_numpy.append((name + '.original_copy', 4 * operand.size))
        if operand.dtype != np.dtype('float32'):
            host_numpy.append((name + '.pending_cast', 4 * operand.size))
    for name, operand in (('flexedge_length0', np.asarray(model.flexedge_length0)), ('flex_edgestiffness', np.asarray(model.flex_edgestiffness))):
        if operand.dtype != np.dtype('float32'):
            host_numpy.append((name + '.cast', 4 * operand.size))
    host_source_metadata = (('host_numpy_payloads', tuple(host_numpy)), ('host_list_tensor_payloads', (('_energy_position_dims', 4 * (12 + b)),)))
    return ConstructorEnergyTerms(profile, device, tuple(resident), tuple(pending), (('enabled', True), ('flex_rows', edges)) + host_source_metadata, ('energy HOST packing/casts/list-source lifetimes and per-operand backend/encoded argument custody', 'source-ordered anonymous uploads/copy/error and original completion ownership', 'all original lazy energy/shared callers and complete operation plans/native acceptance'))

def bind_constructor_energy_creations(scope, sim, terms):
    """Verify actual original constructor energy backing identities."""
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorEnergyTerms)):
        raise SourcePlanIncomplete('energy mapping has no exact constructor owner')
    for term in terms.residents:
        value = object.__getattribute__(sim, '__dict__')[term.path[0]]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
            raise SourcePlanIncomplete('energy source backing mismatch: ' + term.role)
        scope.verify_created(term.role, value)

@dataclass(frozen=True)
class ConstructorComponentTerms:
    profile: str
    device: str
    residents: tuple
    pending_temporaries: tuple
    views: tuple
    solver_layout_words: int
    coupled_operator: tuple | None
    unresolved: tuple
    host_payloads: tuple = ()

def _constructor_component_layout(descriptor):
    import numpy as np
    from mujoco_metal import metal_kinematics as fk
    from mujoco_metal.model import actuator_joint_inheritance, actuator_tendon_inheritance
    from mujoco_metal.mass_layout import compile_tree_mass_layout
    nv = int(descriptor.nv)
    host = fk._prepare_host_arrays(descriptor)
    host_payloads = [('component.host.initial.' + name, int(value.nbytes), 'HOST_numpy_logical_alias_unresolved') for name, value in host.items() if isinstance(value, np.ndarray)]
    joint_inheritance = actuator_joint_inheritance(descriptor, tendon_ok=True)
    arm_fold = joint_inheritance[0]
    tendon_inheritance = actuator_tendon_inheritance(descriptor)
    tendon_arm = tendon_inheritance[0]
    for label, outputs in (('joint_inheritance', joint_inheritance), ('tendon_inheritance', tendon_inheritance)):
        host_payloads.extend((('component.host.' + label + '.' + str(index), int(value.nbytes), 'HOST_numpy_logical_alias_unresolved') for index, value in enumerate(outputs) if isinstance(value, np.ndarray)))
    effective = np.asarray(descriptor.tendon_armature, dtype=np.float64) + tendon_arm
    if np.any(~np.isfinite(effective)):
        raise ValueError('effective tendon armature must be finite')
    raw = np.asarray(descriptor.dof_M0, dtype=np.float64).reshape(-1)
    host['dof_M0_low'] = (raw - host['dof_M0'][:raw.size]).astype(np.float32) if raw.size else np.zeros(1, np.float32)
    original_armature = host['dof_armature']
    host['dof_armature'] = np.asarray(np.asarray(host['dof_armature'], dtype=np.float64) + arm_fold, dtype=np.float32)
    host_payloads.extend((('component.host.effective_tendon_armature', int(effective.nbytes), 'HOST_numpy_logical_alias_unresolved'), ('component.host.dof_M0_low', int(host['dof_M0_low'].nbytes), 'HOST_numpy_logical_alias_unresolved'), ('component.host.dof_armature', int(host['dof_armature'].nbytes), 'HOST_numpy_logical_alias_unresolved')))
    if raw.size:
        host_payloads.append(('component.host.pending.dof_M0_subtract', 8 * int(raw.size), 'HOST_numpy_source_temporary'))
    if np.asarray(original_armature).dtype != np.dtype('float64'):
        host_payloads.append(('component.host.pending.armature_float64_cast', 8 * int(np.asarray(original_armature).size), 'HOST_numpy_source_temporary'))
    host_payloads.append(('component.host.pending.armature_add', 8 * int(host['dof_armature'].size), 'HOST_numpy_source_temporary'))
    layout = compile_tree_mass_layout(host['body_treeid'], host['dof_bodyid'][:nv], tendon_treeid=np.asarray(descriptor.tendon_treeid, dtype=np.int32), tendon_treenum=np.asarray(descriptor.tendon_treenum, dtype=np.int32), tendon_armature=effective, tendon_j_rowadr=np.asarray(descriptor.tendon_j_rowadr, dtype=np.int32), tendon_j_rownnz=np.asarray(descriptor.tendon_j_rownnz, dtype=np.int32), tendon_j_colind=np.asarray(descriptor.tendon_j_colind, dtype=np.int32), mass_rowadr=np.asarray(descriptor.mass_rowadr, dtype=np.int32), mass_rownnz=np.asarray(descriptor.mass_rownnz, dtype=np.int32), mass_colind=np.asarray(descriptor.mass_colind, dtype=np.int32))
    host_payloads.extend((('component.host.layout.' + name, int(value.nbytes), 'HOST_numpy_logical_alias_unresolved') for name, value in layout.items() if isinstance(value, np.ndarray)))
    return (layout, tuple(host_payloads))

def compile_constructor_component_terms(model, descriptor, *, recipe, device='mps'):
    """Actual component solver constructor source roles; no native execution."""
    import math
    import numpy as np
    from mujoco_metal.component_solve import _component_layout_array, component_solver_workspace_sizes
    from mujoco_metal.coupled_constraints import _validate_component_layout, _validate_component_layout_for_model
    from mujoco_metal.metal_kinematics import _validate_workspace_index_capacity
    if not isinstance(recipe, ConstructorProgramRecipe) or device not in ('cpu', 'mps'):
        raise TypeError('original component recipe/device required')
    flags = dict(recipe.selection_metadata)
    if not flags['component_mass']:
        return ConstructorComponentTerms(recipe.profile, device, (), (), (), 0, None, ())
    if device != 'mps':
        raise SourcePlanIncomplete('original component constructor creates MPS storage; actual source device required')
    b = _count('batch', flags['batch'], 1)
    nv = int(descriptor.nv)
    if nv != int(model.nv) or int(descriptor.nbody) != int(model.nbody):
        raise SourcePlanIncomplete('component original model/descriptor mismatch')
    nr = flags['coupled_rows'] if flags['coupled_constraints'] else 0
    r = max(nr + 1, 1)
    layout, host_payloads = _constructor_component_layout(descriptor)
    nc, nnz, packed = _component_layout_array(layout, nv)
    host_payloads += (('component.host.packed_layout', int(packed.nbytes), 'HOST_numpy_logical_alias_unresolved'),)
    coupled_plan = _validate_component_layout_for_model(_validate_component_layout(layout, nv), model)
    sizes = component_solver_workspace_sizes(batch=b, nv=nv, ncomponent=nc, nnz=nnz, rhs_capacity=r, layout_size=packed.size)
    _validate_workspace_index_capacity(b, sizes, {'nv': nv, 'nbody': int(descriptor.nbody), 'ncomponent': nc, 'nnz': nnz, 'rhs_capacity': r})
    for name, elements in sizes.items():
        if elements > np.iinfo(np.int32).max:
            raise SourcePlanIncomplete('component source int32 address exceeded: ' + name)
    v = max(nv, 1)
    resident, pending, views = ([], [], [])
    root = ('_component_solver',)

    def add(field, shape, dtype='float32', temporary=False):
        if any((type(n) is not int or n < 0 for n in shape)):
            raise SourcePlanIncomplete('invalid component source shape')
        count = math.prod(shape)
        if count > (1 << 31) - 1:
            raise SourcePlanIncomplete('component source backing exceeds int32')
        role = ('constructor.component.pending.' if temporary else 'constructor.component._component_solver.') + field
        path = () if temporary else root + tuple(field.split('.'))
        term = ConstructorDirectTerm(role, path, tuple(shape), dtype, count, 4, 4 * count)
        (pending if temporary else resident).append(term)
    add('_merge_dims', (2,), 'int32')
    add('_component_layout', (int(packed.size),), 'int32')
    add('_dims', (6,), 'int32')
    add('_single_dims', (6,), 'int32')
    add('_row_dims', (3,), 'int32')
    add('_row_index', (1,), 'int32')
    add('_workspace.output_pair', (2, b, r, v), 'float32')
    add('_workspace.single_output_pair', (2, b, v), 'float32')
    add('_all_counts', (b, 3), 'int32')
    add('_euler_damping_mask', (v,), 'int32')
    add('_euler_dt', (1,), 'float32')
    add('_allow_indefinite', (1,), 'int32')
    add('_phase', (1,), 'int32')
    add('_workspace.diagonal_add', (b, v), 'float32')
    add('_workspace.retained_diagonal_add', (b, v), 'float32')
    add('_workspace.factor_dof_mask', (b, v), 'int32')
    add('_workspace.retained_matrix_low', (b, max(nnz, 1)), 'float32')
    add('_workspace.retained_matrix', (b, max(nnz, 1)), 'float32')
    add('_workspace.all_world_mask', (b,), 'int32')
    add('_workspace.dof_mask', (b, v), 'int32')
    add('_workspace.factor', (max(b * nnz, 1),), 'float32')
    add('_workspace.matvec_output', (b, v), 'float32')
    add('_workspace.status', (b, max(nc, 1)), 'int32')
    add('_workspace.factor_status', (b, max(nc, 1)), 'int32')
    add('_workspace.zero_blocks', (max(b * nnz, 1),), 'float32')
    add('_workspace.zero_rhs_low', (b, v), 'float32')
    add('_all_dof_ids', (b, v), 'int32')
    if b > 1:
        add('default_ids_base', (v,), 'int32', True)
    owner = root + ('_workspace', 'output_pair')
    for index, field in enumerate(('output', 'output_low')):
        views.append(ConstructorBackingView(root + ('_workspace', field), owner, (b, r, v), 'float32', index * b * r * v, 8 * b * r * v))
    owner = root + ('_workspace', 'single_output_pair')
    for index, field in enumerate(('single_output', 'single_output_low')):
        views.append(ConstructorBackingView(root + ('_workspace', field), owner, (b, v), 'float32', index * b * v, 8 * b * v))
    roles = [t.role for t in resident + pending]
    if len(roles) != len(set(roles)):
        raise SourcePlanIncomplete('duplicate component creation source role')
    return ConstructorComponentTerms(recipe.profile, device, tuple(resident), tuple(pending), tuple(views), int(packed.size), (int(coupled_plan.ncomponent), int(coupled_plan.nnz), int(coupled_plan.packed.size)), ('component HOST packing/snapshots/damping metadata/source casts and backend scalar/encoded argument/address composition', 'original source-ordered arange/contiguous and upload/error-prefix completion custody', 'complete implicit/other selected programs/shared/legacy/operation/adoption factories and native acceptance'), host_payloads=host_payloads)

def bind_constructor_component_creations(scope, sim, terms):
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorComponentTerms)):
        raise SourcePlanIncomplete('component source mapping has no exact constructor owner')

    def resolve(path):
        value = sim
        for key in path:
            value = value[key] if type(value) is dict else object.__getattribute__(value, '__dict__')[key]
        return value
    for term in terms.residents:
        value = resolve(term.path)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
            raise SourcePlanIncomplete('component source backing mismatch: ' + term.role)
        scope.verify_created(term.role, value)
    for view in terms.views:
        value, owner = (resolve(view.path), resolve(view.owner_path))
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != view.shape or str(value.dtype) != 'torch.' + view.dtype or (value.device.type != terms.device) or (value.storage_offset() != view.storage_offset) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != view.backing_bytes) or (value.untyped_storage()._cdata != owner.untyped_storage()._cdata):
            raise SourcePlanIncomplete('component original pair view identity mismatch')

@dataclass(frozen=True)
class ConstructorImplicitTerms:
    profile: str
    device: str
    residents: tuple
    pending_temporaries: tuple
    exact_aliases: tuple
    selected_work: tuple
    unresolved: tuple
    host_payloads: tuple = ()

def compile_constructor_implicit_terms(model, descriptor, *, recipe, capacity_facts, velocity_derivative_layout, device='mps'):
    """Exact original implicit constructor owner group, not an operation plan."""
    import math
    import numpy as np
    from mujoco_metal.implicit_effective import effective_gmres_workspace_sizes
    if not isinstance(recipe, ConstructorProgramRecipe) or not isinstance(capacity_facts, ConstructorCapacityFacts):
        raise TypeError('actual original implicit recipe/capacity facts required')
    flags = dict(recipe.selection_metadata)
    if not flags['sparse_implicit']:
        return ConstructorImplicitTerms(recipe.profile, device, (), (), (), (), ())
    if device != 'mps':
        raise SourcePlanIncomplete('original implicit constructors own MPS storage')
    n = int(descriptor.nv)
    if n != int(model.nv) or capacity_facts.profile != recipe.profile:
        raise SourcePlanIncomplete('implicit original model/profile differs')
    layout = velocity_derivative_layout
    if layout is None or int(layout.diagonal_slots.size) != n:
        raise SourcePlanIncomplete('original selected velocity derivative layout required')
    edge_rows, edge_cols = (layout.edge_rows, layout.edge_cols)
    rows = np.asarray(edge_rows)
    cols = np.asarray(edge_cols)
    host_payloads = [('implicit.edge_rows_operand', int(rows.nbytes), 'HOST_numpy_logical_alias_unresolved'), ('implicit.edge_cols_operand', int(cols.nbytes), 'HOST_numpy_logical_alias_unresolved')]
    if rows.ndim != 1 or cols.shape != rows.shape or rows.dtype.kind not in 'iu' or (cols.dtype.kind not in 'iu'):
        raise ValueError('edge_rows/edge_cols must be matching integer vectors')
    if rows.size and (np.any(rows < 0) or np.any(rows >= n) or np.any(cols < 0) or np.any(cols >= n)):
        raise ValueError('COO support indices exceed component nv')
    if rows.size:
        order = np.lexsort((cols, rows))
        host_payloads.extend((('implicit.support.lexsort_order', int(order.nbytes), 'HOST_numpy_logical_alias_unresolved'), ('implicit.support.original_arange', int(rows.size) * int(np.dtype(np.intp).itemsize), 'HOST_numpy_source_temporary')))
        for name in ('rows_negative', 'rows_capacity', 'cols_negative', 'cols_capacity'):
            host_payloads.append(('implicit.support.' + name, int(rows.size), 'HOST_numpy_source_temporary'))
        for name in ('duplicate_rows', 'duplicate_cols', 'duplicate_and'):
            host_payloads.append(('implicit.support.' + name, int(rows.size) - 1, 'HOST_numpy_source_temporary'))
        if not np.array_equal(order, np.arange(rows.size)):
            raise ValueError('COO support must be sorted by row then column')
        if np.any((rows[1:] == rows[:-1]) & (cols[1:] == cols[:-1])):
            raise ValueError('COO support must not contain duplicate entries')
    B = _count('batch', flags['batch'], 1)
    E = max(int(rows.size), 1)
    work = dict(capacity_facts.selected_work)
    if work['edge_count'] != int(rows.size):
        raise SourcePlanIncomplete('original selected implicit edge count differs')
    m = _count('gmres_dimension', work['gmres_dimension'], 1)
    iterations = _count('gmres_iterations', work['gmres_iterations'], 1)
    effective_gmres_workspace_sizes(batch=B, nv=n, edge_count=int(rows.size), krylov_dimension=m, max_iterations=iterations)
    host_payloads.extend((('implicit._effective_implicit._dims', 20, 'HOST_list_tensor_logical'), ('implicit._effective_implicit._params', 12, 'HOST_list_tensor_logical'), ('implicit._velocity_derivative_values._dims', 12, 'HOST_list_tensor_logical'), ('implicit._velocity_derivative_values._column_dims', 16, 'HOST_list_tensor_logical')))
    residents = []

    def add(root, field, shape, dtype):
        if any((type(v) is not int or v < 0 for v in shape)):
            raise SourcePlanIncomplete('invalid implicit source shape')
        count = math.prod(shape)
        if count > (1 << 31) - 1:
            raise SourcePlanIncomplete('implicit source backing exceeds int32')
        path = (root,) + tuple(field.split('.'))
        residents.append(ConstructorDirectTerm('constructor.implicit.' + '.'.join(path), path, tuple(shape), dtype, count, 4, 4 * count))
    add('_effective_implicit', '_dims', (5,), 'int32')
    add('_effective_implicit', '_params', (3,), 'float32')
    add('_effective_implicit', '_edge_rows', (E,), 'int32')
    add('_effective_implicit', '_edge_cols', (E,), 'int32')
    add('_effective_implicit', '_workspace.edge_values', (B, E), 'float32')
    add('_effective_implicit', '_workspace.active_dof', (B, max(n, 1)), 'int32')
    add('_effective_implicit', '_workspace.basis', (B, m + 1, max(n, 1)), 'float32')
    add('_effective_implicit', '_workspace.hessenberg', (B, m + 1, m), 'float32')
    add('_effective_implicit', '_workspace.coefficients', (B, m), 'float32')
    add('_effective_implicit', '_workspace.work', (B, max(n, 1)), 'float32')
    add('_effective_implicit', '_workspace.work_low', (B, max(n, 1)), 'float32')
    add('_effective_implicit', '_workspace.coo_product', (B, max(n, 1)), 'float32')
    add('_effective_implicit', '_workspace.coo_product_low', (B, max(n, 1)), 'float32')
    add('_effective_implicit', '_workspace.solution', (B, max(n, 1)), 'float32')
    add('_effective_implicit', '_workspace.residual_vector', (B, max(n, 1)), 'float32')
    add('_effective_implicit', '_workspace.residual_rhs', (B, m + 1), 'float32')
    add('_effective_implicit', '_workspace.givens_cos', (B, m), 'float32')
    add('_effective_implicit', '_workspace.givens_sin', (B, m), 'float32')
    add('_effective_implicit', '_workspace.rhs_norms', (B,), 'float32')
    add('_effective_implicit', '_workspace.status', (B,), 'int32')
    add('_effective_implicit', '_workspace.done', (B,), 'int32')
    add('_effective_implicit', '_workspace.iterations', (B,), 'int32')
    add('_effective_implicit', '_workspace.cycle_iterations', (B,), 'int32')
    add('_effective_implicit', '_workspace.cycle_stop', (B,), 'int32')
    add('_effective_implicit', '_workspace.residual', (B,), 'float32')
    add('_velocity_derivative_values', '_diagonal_slots', (max(n, 1),), 'int32')
    add('_velocity_derivative_values', '_dims', (3,), 'int32')
    add('_velocity_derivative_values', '_column_dims', (4,), 'int32')
    add('_velocity_derivative_values', '_symmetric_lower_source_slots', (E,), 'int32')
    add('_velocity_derivative_values', '_symmetric_values', (B, E), 'float32')
    aliases = ((('_velocity_derivative_values', '_values'), ('_effective_implicit', '_workspace', 'edge_values')), (('_velocity_derivative_values', '_edge_rows'), ('_effective_implicit', '_edge_rows')), (('_velocity_derivative_values', '_edge_cols'), ('_effective_implicit', '_edge_cols')), (('_effective_implicit', '_solver'), ('_component_solver',)))
    roles = [t.role for t in residents]
    if len(roles) != len(set(roles)):
        raise SourcePlanIncomplete('duplicate implicit source creation role')
    return ConstructorImplicitTerms(recipe.profile, device, tuple(residents), (), aliases, (('edge_count', int(rows.size)), ('gmres_dimension', m), ('gmres_iterations', iterations)), ('implicit HOST support/symmetry packing/casts/list metadata/backend scalar/encoded argument/address composition', 'full source-ordered upload/error/queue completion custody', 'standalone writer fallback/shared/legacy/other program and operation/adoption source plans/native acceptance'), host_payloads=tuple(host_payloads))

def bind_constructor_implicit_creations(scope, sim, terms):
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorImplicitTerms)):
        raise SourcePlanIncomplete('implicit publication has no exact constructor owner')

    def resolve(path):
        value = sim
        for key in path:
            value = value[key] if type(value) is dict else object.__getattribute__(value, '__dict__')[key]
        return value
    for term in terms.residents:
        value = resolve(term.path)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
            raise SourcePlanIncomplete('implicit source backing mismatch: ' + term.role)
        scope.verify_created(term.role, value)
    for path, owner in terms.exact_aliases:
        if resolve(path) is not resolve(owner):
            raise SourcePlanIncomplete('implicit original borrowed owner alias mismatch')

@dataclass(frozen=True)
class ConstructorSecondaryTerms:
    profile: str
    device: str
    residents: tuple
    pending_temporaries: tuple
    exact_aliases: tuple
    unresolved: tuple

def compile_constructor_secondary_terms(model, *, recipe, velocity_derivative_layout=None, device='mps', coupled_descriptor, bundled_plugin_model=None, plugin_registrations=()):
    """Original selected transmission/tendon/fluid/sleep/midpoint backing sites.

    This group joins the existing provider. It is neither an operation bound
    nor an admission; HOST/backend/scalar/error terms remain explicit gaps.
    No numerical program, Tensor or device factory is instantiated here.
    """
    import math
    import numpy as np
    flags = dict(recipe.selection_metadata)
    B = _count('batch', flags['batch'], 1)
    if not isinstance(recipe, ConstructorProgramRecipe) or device != 'mps':
        raise SourcePlanIncomplete('original MPS recipe required for secondary constructors')
    selected = {root: kind for root, unit, kind in recipe.programs}
    if not any((root in selected for root in ('_transmissions', '_tendons', '_fluid', '_sensor_sleep_policy', '_midpoint', '_cable', '_touch_grid', '_constraint_impedance', '_sparse_flex_implicit', '_sleep_schedule', '_actuators', '_spatial_tendons'))):
        return ConstructorSecondaryTerms(recipe.profile, device, (), (), (), ())
    terms = []
    pending = []
    aliases = []

    def add(root, field, shape, dtype='float32', *, temporary=False):
        if any((type(v) is not int or v < 0 for v in shape)):
            raise SourcePlanIncomplete('invalid original secondary shape')
        n = math.prod(shape)
        if n > (1 << 31) - 1:
            raise SourcePlanIncomplete('secondary backing exceeds int32 addressing')
        width = 1 if dtype in ('uint8', 'bool') else 4
        path = (root,) + tuple(field.split('.'))
        (pending if temporary else terms).append(ConstructorDirectTerm('constructor.secondary.' + '.'.join(path), path, tuple(shape), dtype, n, width, n * width))

    def upload(root, field, value, dtype='float32'):
        a = np.asarray(value)
        add(root, field, a.shape if a.size else (1,), dtype)
    if '_transmissions' in selected:
        from mujoco_metal.transmissions import TransmissionModel, transmission_workspace_sizes, _validate_transmission_batch
        meta = TransmissionModel(model, allow_inherited=True)
        transmission_workspace_sizes(meta, B)
        _validate_transmission_batch(meta, B)
        root = '_transmissions'
        for field, name, flat, dtype in (('_length_map', 'length_map', True, 'float32'), ('_moment_map', 'moment_map', True, 'float32'), ('_jnt_actgravcomp', 'jnt_actgravcomp', False, 'int32'), ('_jnt_dofadr', 'jnt_dofadr', False, 'int32'), ('_jnt_type', 'jnt_type', False, 'int32'), ('_gaintype', 'gaintype', False, 'int32'), ('_gainprm', 'gainprm', True, 'float32'), ('_bias_enabled', 'bias_enabled', False, 'int32'), ('_biasprm', 'biasprm', True, 'float32'), ('_ctrl_limited', 'ctrl_limited', False, 'int32'), ('_ctrl_range', 'ctrl_range', True, 'float32'), ('_force_limited', 'force_limited', False, 'int32'), ('_force_range', 'force_range', True, 'float32'), ('_group', 'group', False, 'int32'), ('_actuator_treeids', 'actuator_treeids', True, 'int32'), ('_actuator_treenum', 'actuator_treenum', False, 'int32')):
            a = np.asarray(getattr(meta, name))
            upload(root, field, a.reshape(-1) if flat else a, dtype)
        for field, shape in (('_gravcomp_dims', (1,)), ('_dims', (8 + B,)), ('_cached_dims', (8 + B,)), ('_position_dims', (4 + B,)), ('_dummy_int', (1,)), ('_sleep_filter', (1,))):
            add(root, field, shape, 'int32')
        add(root, '_dummy', (1,))
        add(root, '_position_length', (B, max(meta.nu, 1)))
    if '_tendons' in selected:
        from mujoco_metal.tendons import FixedTendonModel
        from mujoco_metal.metal_kinematics import _validate_workspace_index_capacity
        meta = FixedTendonModel(model, spatial_ok=True)
        root = '_tendons'
        if max(meta.nq, meta.nv, meta.ntendon, B) > (1 << 31) - 1 or B * max(meta.nq, meta.nv, meta.ntendon, 1) > (1 << 32) - 1 or B * meta.nv * meta.nv > (1 << 32) - 1 or (B * max(meta.ntendon, 1) > (1 << 31) - 1):
            raise ValueError('original tendon workspace indexing exceeded')
        for field, name, flat in (('_length_map', 'length_map', True), ('_moment_map', 'moment_map', True), ('_stiffness', 'stiffness', False), ('_stiffnesspoly', 'stiffnesspoly', True), ('_damping', 'damping', False), ('_dampingpoly', 'dampingpoly', True), ('_spring_range', 'spring_range', True), ('_armature', 'armature', False), ('_ancestor_mask', 'ancestor_mask', True)):
            a = np.asarray(getattr(meta, name))
            upload(root, field, a.reshape(-1) if flat else a)
        add(root, '_dims', (8 + B,), 'int32')
        add(root, '_velocity_dims', (8 + B,), 'int32')
        if velocity_derivative_layout is not None:
            if int(velocity_derivative_layout.diagonal_slots.size) != meta.nv:
                raise ValueError('original tendon derivative layout differs')
            _validate_workspace_index_capacity(B, {'fixed_tendon.coo_dims': 5, 'fixed_tendon.coo_edges': max(int(velocity_derivative_layout.edge_count), 1)}, {'nv': meta.nv, 'edges': int(velocity_derivative_layout.edge_count)})
            add(root, '_coo_damping_dims', (5,), 'int32')
        add(root, '_last_length', (B, max(meta.ntendon, 1)))
        add(root, '_qfrc', (B, meta.nv))
        add(root, '_damping_matrix', (B, meta.nv, meta.nv))
        add(root, '_armature_matrix', (1,) if flags['component_mass'] else (B, meta.nv, meta.nv))
        add(root, '_dummy', (1,))
    if '_fluid' in selected:
        from mujoco_metal.fluid import InertiaBoxFluidModel
        meta = InertiaBoxFluidModel(model)
        root = '_fluid'
        if B > (1 << 31) - 1 or meta.ngeom > (1 << 31) - 1 or max(B * meta.nbody * 36, B * meta.njnt * 3, B * meta.nv, B * max(meta.ngeom, 1) * 12) > (1 << 32) - 1:
            raise ValueError('original fluid workspace indexing exceeded')
        for name in ('body_parentid', 'body_rootid', 'body_jntadr', 'body_jntnum', 'jnt_type', 'jnt_dofadr'):
            upload(root, '_' + name, getattr(model, name), 'int32')
        for field, value in (('_mass', meta.mass), ('_inertia', np.asarray(meta.inertia).reshape(-1)), ('_geom_size', np.asarray(meta.geom_size).reshape(-1)), ('_geom_fluid', np.asarray(meta.geom_fluid).reshape(-1))):
            upload(root, field, value)
        add(root, '_fluid', (5,))
        add(root, '_dims', (6 + B,), 'int32')
        add(root, '_body_skip', (meta.nbody,), 'int32')
        upload(root, '_geom_bodyid', meta.geom_bodyid, 'int32')
        upload(root, '_geom_type', meta.geom_type, 'int32')
        for field in ('_output', '_derivative_base', '_derivative_velocity', '_derivative_column'):
            add(root, field, (B, meta.nv))
        add(root, '_dummy', (1,))
    if '_sensor_sleep_policy' in selected:
        from mujoco_metal.sensor_sleep import sensor_sleep_workspace_sizes, lower_sensor_sleep_policy
        sensor_sleep_workspace_sizes(model, B)
        arrays = lower_sensor_sleep_policy(model)
        root = '_sensor_sleep_policy'
        S = int(model.nsensor)
        expected = ((S, 2, 2), (S, 2), (S,), (S, 2))
        if tuple((np.asarray(a).shape for a in arrays)) != expected:
            raise ValueError('original sensor sleep lowering shapes differ')
        for field, shape in zip(('treeids', 'counts', 'always', 'sensor_refs'), expected):
            add(root, field, shape, 'int32')
        add(root, 'out', (B, S), 'int32')
        add(root, 'dims', (3,), 'int32')
    if '_midpoint' in selected:
        from mujoco_metal.implicit_midpoint import lower_free_body_midpoints
        d = lower_free_body_midpoints(model)
        root = '_midpoint'
        if B > (1 << 31) - 1 or B * max(d.nv, d.nbody * 4, 1) > (1 << 31) - 1:
            raise ValueError('original midpoint shader capacity exceeded')
        for name, dtype in (('dofadr', 'int32'), ('bodyid', 'int32'), ('mass', 'float32'), ('inertia', 'float32'), ('ipos', 'float32'), ('iquat', 'float32'), ('aligned', 'uint8')):
            upload(root, '_arrays.' + name, getattr(d, name), dtype)
        add(root, '_gravity', np.asarray(d.gravity).shape)
        add(root, '_dims', (5,), 'int32')
        add(root, '_timestep', (1,))
        for field in ('qvel_next', 'position_velocity', 'qacc'):
            add(root, '_outputs.' + field, (B, d.nv))
        add(root, '_outputs.status', (B,), 'int32')
        add(root, '_empty', (1,))
        add(root, '_eligibility', (B, max(d.nfree, 1)), 'int32')
    if '_cable' in selected:
        from mujoco_metal.bundled_cable import lower_cable
        arrays = lower_cable(model, bundled_plugin_model)
        root = '_cable'
        if not int(arrays['body_ids'].size):
            raise ValueError('original cable constructor requires plugin instance')
        for field, key, dtype in (('_body_ids', 'body_ids', 'int32'), ('_previous', 'previous', 'int32'), ('_following', 'following', 'int32'), ('_qadr', 'qadr', 'int32'), ('_stiffness', 'stiffness', 'float32'), ('_omega0', 'omega0', 'float32'), ('_local_quat', 'local_quat', 'float32'), ('_body_parent', 'body_parent', 'int32'), ('_dof_body', 'dof_body', 'int32')):
            add(root, field, tuple(np.asarray(arrays[key]).shape), dtype)
        add(root, '_dims', (5 + B,), 'int32')
        add(root, '_flags', (1,), 'int32')
        add(root, '_dummy', (1,))
    if '_touch_grid' in selected:
        from mujoco_metal.bundled_touch_grid import lower_touch_grid_sensors
        sensors = lower_touch_grid_sensors(model, bundled_plugin_model)
        root = '_touch_grid'
        C = max(int(coupled_descriptor.ncontacts_max), 1) if flags['coupled_constraints'] else 1
        pairs = int(coupled_descriptor.npairs) if flags['coupled_constraints'] else 0
        if pairs < 0 or B * max(max((s.dimension for s in sensors), default=1), 1) * C > (1 << 31) - 1:
            raise ValueError('original touch grid capacity exceeded')
        S = len(sensors)
        edge_stride = max((max(s.size_x, s.size_y) + 1 for s in sensors), default=1)
        for field, shape, dtype in (('_body_weld', (int(model.nbody),), 'int32'), ('_geom_body', (int(model.ngeom),), 'int32'), ('_sensor_meta', (S, 8), 'int32'), ('_sensor_params', (S, 3), 'float32'), ('_dims', (10,), 'int32'), ('_edges_x', (max(S, 1), edge_stride), 'float32'), ('_edges_y', (max(S, 1), edge_stride), 'float32'), ('_sensor_index', (S,), 'int32'), ('_all_worlds', (B,), 'bool'), ('_status', (B,), 'int32'), ('_contact_active', (B, C), 'int32'), ('_contact_mask_source', (B, C), 'float32'), ('_contact_frame', (B, C, 12), 'float32'), ('_contact_force', (B, C, 11), 'float32'), ('_contact_condim', (C, 3), 'int32'), ('_contact_mu', (C, 5), 'float32'), ('_slot_pair', (C,), 'int32'), ('_empty_contact.contact_mask', (B, C), 'float32'), ('_empty_contact.pair_geoms', (2 * max(pairs, 1),), 'int32')):
            add(root, field, shape, dtype)
        for key, owner in (('frame', '_contact_frame'), ('force', '_contact_force'), ('contact_condim', '_contact_condim'), ('mu', '_contact_mu'), ('slot_pair', '_slot_pair')):
            aliases.append(((root, '_empty_contact', key), (root, owner)))
    if '_constraint_impedance' in selected:
        from mujoco_metal.constraint_impedance import compile_contact_cone_groups, constraint_impedance_workspace_sizes
        groups, friction = compile_contact_cone_groups(coupled_descriptor)
        R = int(coupled_descriptor.nr)
        N = int(model.nv)
        G = int(groups.shape[0])
        root = '_constraint_impedance'
        if groups.shape != (G, 3) or friction.shape != (G, 5):
            raise ValueError('original impedance cone lowering shape differs')
        storage = 'block_sparse' if flags['component_mass'] else 'dense'
        constraint_impedance_workspace_sizes(B, R, N, G, mass_storage=storage)
        for field, shape, dtype in (('_row_dims', (6,), 'int32'), ('_cone_dims', (4,), 'int32'), ('_pack_dims', (5,), 'int32'), ('_cone_groups', (G, 3), 'int32'), ('_cone_friction', (G, 5), 'float32'), ('_workspace.diagonal', (B, R), 'float32'), ('_workspace.active_rows', (B, R), 'int32'), ('_workspace.world_status', (B,), 'int32'), ('_workspace.row_impedance', (B, R), 'float32'), ('_workspace.R', (B, R), 'float32'), ('_workspace.diagA', (B, R), 'float32'), ('_workspace.cone_mu', (B, G), 'float32')):
            add(root, field, shape, dtype)
        add(root, '_workspace.component_rhs' if flags['component_mass'] else '_workspace.dense_rhs', (B, R + 1, N) if flags['component_mass'] else (B, N, R))
    if '_sparse_flex_implicit' in selected:
        from mujoco_metal.sparse_flex_implicit import sparse_flex_correction_workspace_sizes
        from mujoco_metal.metal_kinematics import _validate_workspace_index_capacity
        N = int(model.nv)
        if velocity_derivative_layout is None or int(velocity_derivative_layout.diagonal_slots.size) != N:
            raise ValueError('original sparse flex derivative layout required')
        E = int(velocity_derivative_layout.edge_count)
        sizes = sparse_flex_correction_workspace_sizes(B, N, E)
        _validate_workspace_index_capacity(B, sizes, {'nv': N, 'edge_count': E})
        root = '_sparse_flex_implicit'
        for name in ('rhs', 'qacc', 'residual', 'direction', 'product', 'tmp', 'preconditioned'):
            add(root, '_vectors.' + name, (B, N))
        for name in ('rz', 'next_rz', 'pap', 'rhs_norm', 'residual_norm', 'alpha', 'beta'):
            add(root, '_scalars.' + name, (B,))
        add(root, '_status', (B,), 'int32')
        add(root, '_iterations', (B,), 'int32')
        add(root, '_active', (B,), 'bool')
        for field in ('_full_derivative_values', '_preconditioner_derivative_values'):
            add(root, field, (B, max(E, 1)))
    if '_sleep_schedule' in selected:
        from mujoco_metal.sleep_schedule import sleep_scheduler_workspace_sizes, initial_sleep_state, validate_sleep_equalities
        from mujoco_metal.islands import build_island_partition
        from mujoco_metal.active_contact_links import equality_tree_links
        root = '_sleep_schedule'
        NT = int(model.ntree)
        NB = int(model.nbody)
        NV = int(model.nv)
        EQ = int(model.neq)
        if flags['coupled_constraints']:
            eqtrees, _ = equality_tree_links(model)
            flex = getattr(coupled_descriptor, 'flex_contact_descriptor', None)
            LC = max(int(coupled_descriptor.npairs) + int(eqtrees.shape[0]) + (int(flex.link_capacity) if flex is not None else 0), 1)
        else:
            LC = 1
        sizes = sleep_scheduler_workspace_sizes(model, B, LC)
        partition = build_island_partition(model)
        eq = validate_sleep_equalities(model, True)
        if int(partition.ntree) != NT or np.asarray(model.eq_active0).shape != (EQ,):
            raise ValueError('original sleep partition/equality shape differs')
        for key, shape in (('eq_kinds', (EQ,)), ('pair_trees', (EQ, 2)), ('flex_offsets', (EQ + 1,)), ('flex_tree_ids', (sizes['sleep.eq_flex_tree_ids'],))):
            if np.asarray(eq[key]).shape != shape:
                raise ValueError('original equality plan shape differs')
        add(root, '_initial_tree_state', tuple(np.asarray(initial_sleep_state(model)).shape), 'int32')
        for field, shape in (('tree_state', (B, max(NT, 1))), ('tree_awake', (B, max(NT, 1))), ('_zero_pose_mismatch', (B, max(NT, 1))), ('tree_dofadr', (NT,)), ('tree_dofnum', (NT,)), ('tree_bodyadr', (NT,)), ('tree_bodynum', (NT,)), ('tree_policy', (NT,)), ('links', (B, LC, 2)), ('constraints_active', (B,)), ('links_overflow', (B,)), ('status', (B,)), ('eq_active_default', (B, EQ)), ('eq_active', (B, EQ)), ('eq_kinds', (EQ,)), ('eq_pair_trees', (EQ, 2)), ('eq_flex_offsets', (EQ + 1,)), ('eq_flex_tree_ids', (sizes['sleep.eq_flex_tree_ids'],)), ('body_treeid', (NB,)), ('body_parentid', (NB,)), ('dof_treeid', (NV,)), ('body_awake_ids', (B, max(NB, 1))), ('parent_awake_ids', (B, max(NB, 1))), ('body_awake_mask', (B, max(NB, 1))), ('dof_awake_ids', (B, max(NV, 1))), ('awake_counts', (B, 3)), ('awake_list_dims', (4,)), ('active_worlds_default', (B,)), ('_active_worlds_converted', (B,)), ('_zero_acceleration_dims', (3,)), ('int_dims', (11,)), ('_reset_rows_dims', (6,)), ('_mode_wake', (1,)), ('_mode_advance', (1,))):
            add(root, field, shape, 'int32')
        add(root, 'dof_length', (NV,))
        add(root, '_zero_qfrc', (B, max(NV, 1)))
        add(root, '_zero_xfrc', (B, NB, 6))
        add(root, 'sleep_tolerance', (1,))
        add(root, 'pending.tree_compare', (B, max(NT, 1)), 'bool', temporary=True)
        add(root, 'pending.tree_compare_i32', (B, max(NT, 1)), 'int32', temporary=True)
    if '_actuators' in selected:
        from mujoco_metal.stateful_actuation import ActuatorModel
        bindings = tuple(((r.name, r.actuator_user_bindings) for r in plugin_registrations if r.actuator_user_bindings))
        meta = ActuatorModel(model, allow_inherited=True, bundled_plugins=bundled_plugin_model, actuator_user_bindings=bindings)
        root = '_actuators'
        N, U, A, NB = (meta.nv, meta.nu, meta.na, meta.nbody)
        E = int(velocity_derivative_layout.edge_count) if velocity_derivative_layout is not None else 0
        if velocity_derivative_layout is not None and int(velocity_derivative_layout.diagonal_slots.size) != N:
            raise ValueError('original actuator velocity layout differs')
        DW = max(E, 1) if velocity_derivative_layout is not None else max(N, 1) ** 2
        if max(B * max(N, 1) * max(U, 1), B * DW, B * max(A, 1), B * max(NB, 1) * 6, U * 10, U * meta.nq) > (1 << 31) - 1:
            raise ValueError('original actuator workspace exceeds int32')
        for field, name, flat, dtype in (('_trntype', 'trntype', False, 'int32'), ('_trnid', 'trnid', True, 'int32'), ('_gear', 'gear', True, 'float32'), ('_crank', 'cranklength', True, 'float32'), ('_flmap', 'fixed_length_map', True, 'float32'), ('_fmmap', 'fixed_moment_map', True, 'float32'), ('_jnt_type', 'jnt_type', False, 'int32'), ('_jnt_qposadr', 'jnt_qposadr', False, 'int32'), ('_jnt_dofadr', 'jnt_dofadr', False, 'int32'), ('_body_parentid', 'body_parentid', False, 'int32'), ('_body_jntadr', 'body_jntadr', False, 'int32'), ('_body_jntnum', 'body_jntnum', False, 'int32'), ('_body_weldid', 'body_weldid', False, 'int32'), ('_body_dofadr', 'body_dofadr', False, 'int32'), ('_body_dofnum', 'body_dofnum', False, 'int32'), ('_dof_parentid', 'dof_parentid', False, 'int32'), ('_site_bodyid', 'site_bodyid', False, 'int32'), ('_dyntype', 'dyntype', False, 'int32'), ('_dynprm', 'dynprm', True, 'float32'), ('_gaintype', 'gaintype', False, 'int32'), ('_gainprm', 'gainprm', True, 'float32'), ('_biastype', 'biastype', False, 'int32'), ('_biasprm', 'biasprm', True, 'float32'), ('_actadr', 'actadr', False, 'int32'), ('_actnum', 'actnum', False, 'int32'), ('_actearly', 'actearly', False, 'int32'), ('_ctrllimited', 'ctrllimited', False, 'int32'), ('_ctrlrange', 'ctrlrange', True, 'float32'), ('_forcelimited', 'forcelimited', False, 'int32'), ('_forcerange', 'forcerange', True, 'float32'), ('_tendon_limited', 'tendon_actfrclimited', False, 'int32'), ('_jnt_limited', 'jnt_actfrclimited', False, 'int32'), ('_jnt_gravcomp', 'jnt_actgravcomp', False, 'int32'), ('_group', 'group', False, 'int32'), ('_lengthrange', 'lengthrange', True, 'float32'), ('_acc0', 'acc0', True, 'float32'), ('_actlimited', 'actlimited', False, 'int32')):
            a = np.asarray(getattr(meta, name))
            upload(root, field, a.reshape(-1) if flat else a, dtype)
        for field, name, count in (('_tendon_range', 'tendon_actfrcrange', meta.ntendon), ('_jnt_range', 'jnt_actfrcrange', meta.njnt), ('_actrange', 'actrange', U)):
            add(root, field, (2 * count if count else 2,))
        for field, shape in (('_kin_dims', (8 + B,)), ('_cached_velocity_dims', (3 + B,)), ('_dyn_dims', (9,)), ('_dot_dims', (5 + B,)), ('_force_dims', (7 + B,)), ('_qfrc_dims', (4 + B,)), ('_plugin_qfrc_dims', (3 + B,)), ('_derivative_dims', (8 + B,)), ('_derivative_pattern', (max(N * N, 1) if velocity_derivative_layout is None else 1,)), ('_derivative_edge_rows', (max(E, 1),)), ('_derivative_edge_cols', (max(E, 1),)), ('_adv_dims', (4,))):
            add(root, field, shape, 'int32')
        add(root, '_dt', (1,))
        add(root, '_dummy', (1,))
        for key, count in (('length', B * max(U, 1)), ('velocity', B * max(U, 1)), ('moment', B * max(U, 1) * max(N, 1)), ('act_dot', B * max(A, 1)), ('force', B * max(U, 1)), ('ctrl_used', B * max(U, 1)), ('qfrc', B * max(N, 1)), ('act_next', B * max(A, 1)), ('velocity_derivative', B * DW)):
            add(root, '_ws.' + key, (count,))
        for key in ('user_gain', 'user_bias'):
            if meta.has_user_callbacks:
                add(root, '_ws.' + key, (B * max(U, 1),))
            else:
                aliases.append(((root, '_ws', key), (root, '_dummy')))
        if bool(np.any(meta.plugin_actuator_mask)):
            from mujoco_metal.bundled_pid import lower_pid_actuators
            params, pidflags, mask = lower_pid_actuators(model, bundled_plugin_model)
            if max(B * max(U, 1), U * 5, U * 2, max(A, 1)) > (1 << 31) - 1:
                raise ValueError('original PID capacity exceeded')
            for field, a, dtype in (('_params', params, 'float32'), ('_flags', pidflags, 'int32'), ('_mask', mask, 'int32')):
                add(root, '_bundled_pid.' + field, tuple(np.asarray(a).shape), dtype)
            add(root, '_bundled_pid._dims', (5,), 'int32')
            add(root, '_bundled_pid._dt', (1,))
            add(root, '_bundled_pid._force', (B, max(U, 1)))
            add(root, '_bundled_pid._dummy', (1,))
            for name in ('actadr', 'actnum', 'dyntype', 'actearly', 'actlimited', 'actrange', 'ctrllimited', 'ctrlrange', 'dynprm'):
                aliases.append(((root, '_bundled_pid', '_' + name), (root, '_' + name)))
    if '_spatial_tendons' in selected:
        import mujoco
        from mujoco_metal.spatial_tendons import SpatialTendonModel, ngeom0
        from mujoco_metal.metal_kinematics import _validate_workspace_index_capacity
        meta = SpatialTendonModel(model)
        root = '_spatial_tendons'
        NV = meta.nv
        NT = meta.ntendon
        NB = int(model.nbody)
        NJ = int(model.njnt)
        if velocity_derivative_layout is not None:
            if int(velocity_derivative_layout.diagonal_slots.size) != NV:
                raise ValueError('original spatial tendon layout differs')
            _validate_workspace_index_capacity(B, {'spatial_tendon.coo_damping_dims': 5, 'spatial_tendon.coo_edges': max(int(velocity_derivative_layout.edge_count), 1)}, {'nv': NV, 'edges': int(velocity_derivative_layout.edge_count)})
            add(root, '_coo_damping_dims', (5,), 'int32')
        for field, data, dtype in (('_types', meta.flat_types, 'int32'), ('_objids', meta.flat_objids, 'int32'), ('_prms', meta.flat_prms, 'float32'), ('_offset', meta.flat_offset if NT else [0], 'int32'), ('_count', meta.flat_count if NT else [0], 'int32')):
            upload(root, field, np.asarray(data), dtype)
        for field, name, flat, dtype, fallback in (('_geom_type', 'geom_type', False, 'int32', 1), ('_geom_bodyid', 'geom_bodyid', False, 'int32', 1), ('_geom_size', 'geom_size', True, 'float32', 3), ('_site_bodyid', 'site_bodyid', False, 'int32', 1), ('_body_rootid', 'body_rootid', False, 'int32', 1), ('_body_weldid', 'body_weldid', False, 'int32', 1), ('_body_dofadr', 'body_dofadr', False, 'int32', 1), ('_body_dofnum', 'body_dofnum', False, 'int32', 1), ('_dof_parentid', 'dof_parentid', False, 'int32', 1), ('_dof_bodyid', 'dof_bodyid', False, 'int32', 1), ('_jnt_type', 'jnt_type', False, 'int32', 1), ('_jnt_dofadr', 'jnt_dofadr', False, 'int32', 1), ('_body_parentid', 'body_parentid', False, 'int32', 1), ('_body_jntadr', 'body_jntadr', False, 'int32', 1), ('_body_jntnum', 'body_jntnum', False, 'int32', 1)):
            a = np.asarray(getattr(model, name))
            a = a.reshape(-1) if flat else a
            if not a.size:
                a = np.zeros(fallback)
            upload(root, field, a, dtype)
        add(root, '_dof_is_quat', (max(NV, 1),), 'int32')
        add(root, '_dims', (11 + B,), 'int32')
        rows = []
        for actuator in range(int(model.nu)):
            tendon = int(model.actuator_trnid[actuator, 0])
            if int(model.actuator_trntype[actuator]) == int(mujoco.mjtTrn.mjTRN_TENDON) and 0 <= tendon < NT and (meta.paths[tendon] is not None):
                rows.append((actuator, tendon))
        add(root, '_actuator_state_map', (2 * max(len(rows), 1),), 'int32')
        add(root, '_actuator_state_gear', (max(len(rows), 1),))
        add(root, '_actuator_state_dims', (5 + B,), 'int32')
        for field, name, flat in (('_stiffness', 'stiffness', False), ('_stiffnesspoly', 'stiffnesspoly', True), ('_damping', 'damping', False), ('_dampingpoly', 'dampingpoly', True), ('_spring_range', 'spring_range', True), ('_armature', 'armature', False)):
            a = np.asarray(getattr(meta, name))
            upload(root, field, a.reshape(-1) if flat else a)
        add(root, '_ancestor', (max(NV, 1) ** 2,))
        for key, n in (('length', B * max(NT, 1)), ('velocity', B * max(NT, 1)), ('jacobian', B * max(NT, 1) * max(NV, 1)), ('dots', B * max(NT, 1)), ('qfrc', B * max(NV, 1)), ('damping', B * max(NV, 1) ** 2), ('armature', 1 if flags['component_mass'] else B * max(NV, 1) ** 2)):
            add(root, '_ws.' + key, (n,))
        if any((path is not None and all((kind in (2, 3) for kind in path['types'])) for path in meta.paths)):
            add(root, '_source_pose', (B, 2, 3 * meta.nsite + 7 * NB + 6 * NJ))
            add(root, '_source_path', (max(2 * len(meta.flat_prms), 1),))
        add(root, '_dummy', (1,))
    if len({t.role for t in terms}) != len(terms):
        raise SourcePlanIncomplete('duplicate secondary constructor role')
    return ConstructorSecondaryTerms(recipe.profile, device, tuple(terms), tuple(pending), tuple(aliases), ('source-visible HOST upload/copied metadata, scalar/header/encoded argument/backend terms and original ordered error-prefix completion still OPEN', 'remaining selected program/helper families and all original operation/shared/lifecycle plans still OPEN'))

def bind_constructor_secondary_creations(scope, sim, terms):
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorSecondaryTerms)):
        raise SourcePlanIncomplete('secondary publication has no exact constructor owner')
    for term in terms.residents:
        value = sim
        for key in term.path:
            value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
            raise SourcePlanIncomplete('secondary backing differs: ' + term.role)
        scope.verify_created(term.role, value)

    def resolve(path):
        value = sim
        for key in path:
            value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
        return value
    for path, owner in terms.exact_aliases:
        if resolve(path) is not resolve(owner):
            raise SourcePlanIncomplete('secondary exact alias differs')

@dataclass(frozen=True)
class ConstructorSensorTerms:
    profile: str
    device: str
    residents: tuple
    pending_temporaries: tuple
    views: tuple
    exact_aliases: tuple
    unresolved: tuple

def compile_constructor_sensor_terms(model, *, recipe, limits, device='mps'):
    """Bind original sensor metadata/state/RNE constructor sites, not a peak.

    Geometry/ray/tactile child source bodies stay explicit obligations. Their
    existing preflight is retained and never substitutes for operation plans.
    """
    import copy
    import math
    import mujoco
    import numpy as np
    from mujoco_metal.sensors import lower_sensors, sensor_workspace_sizes
    from mujoco_metal.sensor_capacity import preflight_sensor_workspace
    if not isinstance(recipe, ConstructorProgramRecipe) or device != 'mps':
        raise SourcePlanIncomplete('actual sensor constructor source recipe required')
    B = _count('batch', dict(recipe.selection_metadata)['batch'], 1)
    if not any((kind == 'SensorProgram' for _, _, kind in recipe.programs)):
        return ConstructorSensorTerms(recipe.profile, device, (), (), (), (), ())
    residents = []
    pending = []
    views = []
    aliases = []
    gaps = []

    def add(root, field, shape, dtype='float32', temporary=False):
        if any((type(x) is not int or x < 0 for x in shape)):
            raise SourcePlanIncomplete('invalid sensor constructor source shape')
        elements = math.prod(shape)
        width = 1 if dtype == 'bool' else 4
        if elements > (1 << 31) - 1:
            raise SourcePlanIncomplete('sensor source backing exceeds int32')
        path = (root,) + tuple(field.split('.'))
        term = ConstructorDirectTerm('constructor.sensors.' + '.'.join(path), path, tuple(shape), dtype, elements, width, elements * width)
        (pending if temporary else residents).append(term)
        return term

    def view(root, field, owner, shape, backing, offset=0):
        views.append(ConstructorBackingView((root, field), (root, owner), tuple(shape), 'float32', offset, backing))
    for root, unit, kind in recipe.programs:
        if kind != 'SensorProgram':
            continue
        selected = model
        if root == '_raw_sensor_program':
            selected = copy.copy(model)
            selected.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        d = lower_sensors(selected)
        sizes = sensor_workspace_sizes(d, B)
        owned = preflight_sensor_workspace(selected, B, limits)
        if B > (1 << 31) - 1 or B * max(d.nsensor, 1) > (1 << 31) - 1:
            raise ValueError('original sensor dispatch capacity exceeded')
        for name in ('sensor_type', 'sensor_datatype', 'sensor_needstage', 'sensor_objtype', 'sensor_objid', 'sensor_reftype', 'sensor_refid', 'sensor_dim', 'sensor_adr', 'sensor_cutoff', 'jnt_type', 'jnt_qposadr', 'jnt_dofadr', 'body_iquat', 'body_rootid', 'geom_bodyid', 'geom_pos', 'geom_quat', 'site_bodyid', 'site_pos', 'site_quat'):
            a = np.asarray(getattr(d, name))
            if a.dtype not in (np.dtype('int32'), np.dtype('float32')):
                raise SourcePlanIncomplete('sensor descriptor ABI not original int32/float32: ' + name)
            add(root, '_meta.' + name, tuple(a.shape), str(a.dtype))
        add(root, '_dims', (10,), 'int32')
        stage = 1 + B * max(d.nsensor, 1) + B
        add(root, '_stage_mask', (stage,), 'int32')
        views.append(ConstructorBackingView((root, '_world_mask'), (root, '_stage_mask'), (B,), 'int32', 1 + B * max(d.nsensor, 1), 4 * stage))
        add(root, '_output', (B, d.nsensordata))
        tactile = bool(np.any(np.asarray(d.sensor_type) == int(mujoco.mjtSensor.mjSENS_TACTILE)))
        if tactile:
            add(root, '_tactile_status', (int(owned['tactile.status']),), 'int32')
            add(root, '_tactile_previous', (B, d.nsensordata))
            add(root, '_tactile_failed', (4 * int(owned['tactile.failed']),), 'bool')
        NQ, NV, NJ, NB, NS, NT, NU = (int(getattr(d, n)) for n in ('nq', 'nv', 'njnt', 'nbody', 'nsensor', 'ntendon', 'nu'))
        SITE = int(d.nsite)
        NG = int(d.ngeom)
        EQ = int(selected.neq)
        for field, shape, dtype in (('_s_meta', (NS, 10), 'int32'), ('_s_jnt_meta', (max(NJ, 1), 4), 'int32'), ('_s_jnt_lim', (max(NJ, 1), 3), 'float32'), ('_s_ten_lim', (max(NT, 1), 9), 'float32'), ('_s_massub', (max(NB, 1), 5), 'float32'), ('_s_body_tree', (max(NB, 1), 2), 'int32'), ('_s_site_geom', (max(SITE, 1), 4), 'float32'), ('_s_econst', (11 + NQ + 3 * NJ + 34 * int(selected.ncam),), 'float32'), ('_s_ten_fix_lmap', (max(NT, 1), max(NQ, 1)), 'float32'), ('_s_ten_fix_mmap', (max(NT, 1), max(NV, 1)), 'float32'), ('_s_act_stat_lmap', (max(NU, 1), max(NQ, 1)), 'float32'), ('_s_act_stat_mmap', (max(NU, 1), max(NV, 1)), 'float32'), ('_s_subtree_runtime', (int(sizes['subtree_runtime']),), 'float32'), ('_s_dummy', (int(owned['dummy']),), 'float32')):
            add(root, field, shape, dtype)
        W = B * d.nsensordata
        pair = 2 * max(W, 1)
        add(root, '_s_state_out_pair', (pair,))
        view(root, '_s_state_out', '_s_state_out_pair', (B, d.nsensordata), 4 * pair)
        view(root, '_s_state_out_low', '_s_state_out_pair', (B, d.nsensordata), 4 * pair, max(W, 1))
        for field, shape, dtype in (('_rne_body_jnt', (max(NB, 1), 4), 'int32'), ('_rne_dof_jntid', (max(NV, 1),), 'int32'), ('_rne_jnt_type', (max(NJ, 1),), 'int32'), ('_rne_jnt_dofadr', (max(NJ, 1),), 'int32'), ('_rne_mass', (max(NB, 1),), 'float32'), ('_rne_body_tree', (max(NB, 1), 2), 'int32'), ('_rne_inertia', (max(NB, 1), 3), 'float32'), ('_rne_gravity', (3,), 'float32'), ('_rne_body_weld', (max(NB, 1),), 'int32'), ('_rne_geom_bodyid', (max(NG, 1),), 'int32'), ('_rne_site_bodyid', (max(SITE, 1),), 'int32'), ('_rne_eq_meta', (max(EQ, 1), 4), 'int32'), ('_rne_eq_data', (max(EQ, 1), 11), 'float32'), ('_rne_site_lpos', (max(SITE, 1), 3), 'float32'), ('_rne_act_trn', (max(NU, 1), 2), 'int32')):
            add(root, field, shape, dtype)
        cshape = (B, max(NB, 1), 6)
        cwords = B * max(NB, 1) * 6
        add(root, '_rne_cacc_pair', (2,) + cshape)
        view(root, '_rne_cacc', '_rne_cacc_pair', cshape, 8 * cwords)
        view(root, '_rne_cacc_low', '_rne_cacc_pair', cshape, 8 * cwords, cwords)
        for field, shape in (('_rne_cfrc', cshape), ('_rne_scom', (B, max(NB, 1), 3)), ('_rne_ext', cshape), ('_rne_com_scratch', (B, max(NB, 1), 12)), ('_rne_qacc_low_zero', (B, max(NV, 1)))):
            add(root, field, shape)
        distance = bool(np.any(np.isin(d.sensor_type, [int(getattr(mujoco.mjtSensor, 'mjSENS_' + n)) for n in ('GEOMDIST', 'GEOMNORMAL', 'GEOMFROMTO')])))
        add(root, '_sp_hull_info', (9,), 'int32', temporary=distance)
        if not distance:
            aliases.append(((root, '_sp_hull'), (root, '_s_dummy')))
        spatial = bool(np.any(np.isin(d.sensor_type, [int(getattr(mujoco.mjtSensor, 'mjSENS_' + n)) for n in ('TOUCH', 'CONTACT', 'TACTILE', 'RANGEFINDER', 'GEOMDIST', 'GEOMNORMAL', 'GEOMFROMTO')])))
        if spatial:
            from mujoco_metal.sensors import tactile_workspace_sizes
            from mujoco_metal.compiled_octree import compiled_octree_block
            for field, shape, dtype in (('_sp_geom_type', (max(NG, 1),), 'int32'), ('_sp_geom_size', (max(NG, 1), 3), 'float32'), ('_sp_geom_bodyid', (max(NG, 1),), 'int32'), ('_sp_geom_matid', (max(NG, 1),), 'int32'), ('_sp_geom_rgba', (max(NG, 1), 4), 'float32'), ('_sp_mat_rgba', (max(int(selected.nmat), 1), 4), 'float32'), ('_sp_body_geoms', (max(NB, 1), 2), 'int32'), ('_sp_geom_rbound', (max(NG, 1),), 'float32')):
                add(root, field, shape, dtype)
            tactile_sizes = tactile_workspace_sizes(selected)
            for field, key, dtype in (('_tactile_meta', 'meta', 'int32'), ('_tactile_frames', 'frames', 'float32'), ('_tactile_oct_info', 'oct_info', 'int32'), ('_tactile_oct', 'oct', 'float32'), ('_tactile_dims', 'dims', 'int32')):
                add(root, field, (int(tactile_sizes[key]),), dtype)
            meshes = set()
            for geom in range(NG):
                if int(selected.geom_type[geom]) in (int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_SDF)):
                    mesh = int(selected.geom_dataid[geom])
                    if mesh >= 0 and int(selected.mesh_octadr[mesh]) >= 0:
                        meshes.add(mesh)
            packed_words = 0
            for mesh in meshes:
                block = compiled_octree_block(selected, int(selected.mesh_octadr[mesh]), int(selected.mesh_octnum[mesh]))
                packed_words += int(block.size)
            if max(packed_words, 1) != int(tactile_sizes['oct']):
                raise SourcePlanIncomplete('original tactile packed octree extent differs')
            if tactile:
                aliases.extend((((root, '_tactile_resource_owner', 0), (root, '_tactile_oct_info')), ((root, '_tactile_resource_owner', 1), (root, '_tactile_oct'))))
            if distance:
                from mujoco_metal.geometry_queries import lower_geometry_queries
                from mujoco_metal.common_ccd_bridge import append_production_workspace
                query = lower_geometry_queries(selected, B, limits)
                scene = query['scene']
                Q = len(query['pairs'])
                hull, info, _ = append_production_workspace(selected, scene.mesh_hull, scene.mesh_hull_info, B, Q)
                if hull.nbytes + info.nbytes != query['common_bytes']:
                    raise SourcePlanIncomplete('original geometry query source common allocation differs')
                prefix = '_geometry_queries.'
                for field, array in (('hull', hull), ('info', info), ('pairs', query['pairs']), ('cutoff', query['cutoff']), ('spans', query['spans']), ('types', np.asarray(selected.geom_type, np.int32))):
                    a = np.asarray(array)
                    if a.dtype not in (np.dtype('int32'), np.dtype('float32')):
                        raise SourcePlanIncomplete('geometry query source dtype differs')
                    add(root, prefix + field, tuple(a.shape), str(a.dtype))
                add(root, prefix + 'dims', (6,), 'int32')
                add(root, prefix + 'results', (B, Q, 10))
                add(root, prefix + 'zeros', (B, max(NG, 1), 9))
                aliases.extend((((root, '_sp_hull'), (root, '_geometry_queries', 'hull')), ((root, '_sp_hull_info'), (root, '_geometry_queries', 'info'))))
                if query['callbacks']:
                    for field, shape, dtype in (('_terrain_dims', (12 + 51 * Q + B,), 'int32'), ('_terrain_geoms', (2 * Q,), 'int32'), ('_terrain_margins', (2 * Q,), 'float32'), ('_terrain_margin_source', (3 * Q,), 'float32'), ('_terrain_sizes', (3 * NG,), 'float32'), ('_terrain_bounds', (NG,), 'float32'), ('_terrain_map', (B * Q,), 'int32'), ('_terrain_status', (B,), 'int32'), ('_terrain_matrices', (3, B, NG, 9), 'float32')):
                        add(root, prefix + field, shape, dtype)
                if query['sdf']:
                    slots = B * Q * int(query['seed_tile'])
                    for field, n, dtype in (('contact_pair_count', B * Q, 'int32'), ('contact_pair_records', B * Q * 50 * 37, 'float32'), ('contact_pair_scratch', B * Q * 50 * 12, 'float32'), ('contact_sdf_seed_records', slots * 37, 'float32'), ('contact_sdf_seed_valid', slots, 'int32'), ('contact_sdf_seed_state', slots * 159, 'float32'), ('contact_sdf_seed_ctrl', slots, 'int32')):
                        add(root, prefix + '_sdf_workspace.' + field, (max(n, 1),), dtype)
                    add(root, prefix + '_sdf_stage_dims', (5,), 'int32')
                    add(root, prefix + '_sdf_resource_dims', (2,), 'int32')
                    for index, field in ((0, 'hull'), (1, 'info'), (2, '_sdf_resource_dims')):
                        aliases.append(((root, '_geometry_queries', '_sdf_resource_owner', index), (root, '_geometry_queries', field)))
            if np.any(np.asarray(selected.sensor_type) == int(mujoco.mjtSensor.mjSENS_RANGEFINDER)):
                from mujoco_metal.ray_queries import lower_ray_scene, lower_rangefinder_pixels
                ray = lower_ray_scene(selected)
                if ray.nbytes > 1 << 30 or B * max(ray.ngeom, 1) * 4 > (1 << 31) - 1:
                    raise ValueError('original ray scene memory/index limit exceeded')
                for name, array in vars(ray).items():
                    if isinstance(array, np.ndarray):
                        if array.dtype not in (np.dtype('int32'), np.dtype('float32')):
                            raise SourcePlanIncomplete('original ray source dtype not accounted: ' + name)
                        add(root, '_site_ray_program._constants.' + name, tuple(array.shape), str(array.dtype))
                pixels = lower_rangefinder_pixels(selected)
                for name, array in pixels.items():
                    a = np.asarray(array)
                    if a.dtype not in (np.dtype('int32'), np.dtype('float32')):
                        raise SourcePlanIncomplete('original pixel source dtype not accounted: ' + name)
                    add(root, '_site_ray_pixels.' + name, tuple(a.shape), str(a.dtype))
                add(root, '_site_ray_dims', (8,), 'int32')
            gaps.append(root + ': spatial/tactile/geometry/ray resident and creation-site source joined; complete backend/scalar/argument/address/Event/error/queue terms and runtime/native proof remain OPEN')
    gaps.extend(('complete sensor HOST copy/scalar/header/backend/encoded argument/address/ordered partial-error and queue-completion terms remain OPEN', 'full original constructor and operation/owned query/sensor lifecycle/adoption plans and actual native acceptance remain OPEN'))
    if len({t.role for t in residents + pending}) != len(residents) + len(pending):
        raise SourcePlanIncomplete('sensor constructor source roles collide')
    return ConstructorSensorTerms(recipe.profile, device, tuple(residents), tuple(pending), tuple(views), tuple(aliases), tuple(gaps))

def bind_constructor_sensor_creations(scope, sim, terms):
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorSensorTerms)):
        raise SourcePlanIncomplete('sensor publication lacks exact original owner')

    def resolve(path):
        value = sim
        for key in path:
            value = value[key] if type(value) in (dict, tuple, list) else object.__getattribute__(value, '__dict__')[key]
        return value
    for term in terms.residents:
        value = resolve(term.path)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
            raise SourcePlanIncomplete('sensor source backing differs: ' + term.role)
        scope.verify_created(term.role, value)
    for item in terms.views:
        value, owner = (resolve(item.path), resolve(item.owner_path))
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != item.shape or str(value.dtype) != 'torch.' + item.dtype or (value.device.type != terms.device) or (value.storage_offset() != item.storage_offset) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != item.backing_bytes) or (value.untyped_storage()._cdata != owner.untyped_storage()._cdata):
            raise SourcePlanIncomplete('sensor paired/view source identity differs')
    for path, owner in terms.exact_aliases:
        if resolve(path) is not resolve(owner):
            raise SourcePlanIncomplete('sensor exact source alias differs')

@dataclass(frozen=True)
class ConstructorFlexTerms:
    profile: str
    device: str
    residents: tuple
    pending_temporaries: tuple
    views: tuple
    exact_aliases: tuple
    unresolved: tuple

def compile_constructor_flex_terms(model, *, recipe, device='mps'):
    """Original flex topology/kinematic/recovery/context ownership component.

    Material/equality/interpolation element records and backend arithmetic
    remain explicit source obligations. No flex program or physics is run.
    """
    import math
    import numpy as np
    from mujoco_metal.flex import lower_flex_descriptor, _lower_flexedge_jacobian_csr, _interpolation_vertex_tables, _shell_node_tfi_tables
    if not isinstance(recipe, ConstructorProgramRecipe) or device != 'mps':
        raise SourcePlanIncomplete('actual original flex source recipe required')
    if not any((kind == 'MetalFlex' for root, unit, kind in recipe.programs)):
        return ConstructorFlexTerms(recipe.profile, device, (), (), (), (), ())
    d = lower_flex_descriptor(model)
    if d is None:
        raise ValueError('original selected flex descriptor missing')
    B = _count('batch', dict(recipe.selection_metadata)['batch'], 1)
    V = int(d.nflexvert)
    E = int(d.nflexedge)
    N = int(d.nv)
    NB = int(d.nbody)
    NJ = int(d.njnt)
    NN = len(d.nodebodyid)
    terms = []
    root = '_flex'
    shapes = {}

    def add(field, shape, dtype='float32', *, path=None, role=None):
        if any((type(x) is not int or x < 0 for x in shape)):
            raise SourcePlanIncomplete('invalid original flex source shape')
        count = math.prod(shape)
        width = 8 if dtype == 'int64' else 1 if dtype == 'bool' else 4
        if count > (1 << 31) - 1:
            raise SourcePlanIncomplete('original flex individual source field exceeds int32 elements')
        path = (root,) + tuple(field.split('.')) if path is None else path
        term = ConstructorDirectTerm('constructor.flex.' + (root + '.' + field if role is None else role), path, tuple(shape), dtype, count, width, width * count)
        terms.append(term)
        shapes[field] = tuple(shape)
    for field, name, dtype in (('_vert_local', 'vert', 'float32'), ('_vert0', 'vert0', 'float32'), ('_vertbodyid', 'vertbodyid', 'int64'), ('_vertbodyid32', 'vertbodyid', 'int32'), ('_edge', 'edge', 'int64'), ('_recovery_edge', 'edge', 'int32'), ('_edge_length0', 'edge_length0', 'float32'), ('_edge_invweight0', 'edge_invweight0', 'float32'), ('_edgestiffness', 'edgestiffness', 'float32'), ('_edgedamping', 'edgedamping', 'float32'), ('_edgeequality', 'edgeequality', 'int32'), ('_edge_rigid', 'edge_rigid', 'bool'), ('_radius', 'radius', 'float32'), ('_vertmetric', 'vertmetric', 'float32'), ('_node_local', 'node', 'float32'), ('_node0', 'node0', 'float32'), ('_nodebodyid', 'nodebodyid', 'int64'), ('_nodebodyid32', 'nodebodyid', 'int32')):
        add(field, tuple(np.asarray(getattr(d, name)).shape), dtype)
    for field, shape in (('_vert_local_low', (V, 3)), ('_vert_local_tail', (V, 3)), ('_edge_length0_low', (E,)), ('_edge_length0_tail', (E,)), ('_node_local_low', (NN, 3)), ('_node_local_tail', (NN, 3)), ('_node0_low', (NN, 3))):
        add(field, shape)
    for field, shape, dtype in (('_vert_centered', (V,), 'bool'), ('_vert_centered32', (V,), 'int32'), ('_node_centered', (NN,), 'bool'), ('_node_centered32', (NN,), 'int32'), ('_edge_flexid', (E,), 'int64'), ('_vert_flexid', (V,), 'int64')):
        add(field, shape, dtype)
    rowadr, rownnz, colind = _lower_flexedge_jacobian_csr(model)
    for field, shape in (('_edge_j_rowadr', tuple(rowadr.shape)), ('_edge_j_rownnz', tuple(rownnz.shape)), ('_edge_j_colind', (max(len(colind), 1),)), ('_edge_j_mask_dims', (4,)), ('_edge_operator_coo_dims', (4,))):
        add(field, shape, 'int32')
    add('_edge_spring_coeff', (E,))
    add('_edge_operator_coeff', (E,))
    for field in ('_edge_timeconst', '_edge_dampratio', '_edge_dmin', '_edge_dmax', '_edge_width', '_edge_mid', '_edge_power'):
        if E:
            add(field, (1, E))
    for field in ('_edge_b0', '_edge_k0', '_edge_diag'):
        add(field, (1, E))
    vi, vw, ve = _interpolation_vertex_tables(d)
    si, sw, se = _shell_node_tfi_tables(d)
    for field, array, dtype in (('_vertex_interp_nodes', vi, 'int32'), ('_vertex_interp_enabled', ve, 'int32'), ('_shell_tfi_nodes', si, 'int32'), ('_shell_tfi_enabled', se, 'int32')):
        add(field, tuple(np.asarray(array).shape), dtype)
    for field, array in (('_vertex_interp_weights', vw), ('_vertex_interp_weights_low', vw), ('_vertex_interp_weights_tail', vw), ('_shell_tfi_weights', sw), ('_shell_tfi_weights_low', sw), ('_shell_tfi_weights_tail', sw)):
        add(field, tuple(np.asarray(array).shape))
    for field, shape in (('_vertex_interp_dims', (4 + B,)), ('_paired_interp_dims', (4 + B,)), ('_paired_point_dims', (3 + B,)), ('_shell_tfi_dims', (3 + B,))):
        add(field, shape, 'int32')
    adjacency = 0
    for v in range(V):
        local = d.vertedge[int(d.vertedgeadr[v]):int(d.vertedgeadr[v] + d.vertedgenum[v])]
        for j, _ in enumerate(local):
            add('neighbor_dx.' + str(v) + '.' + str(j), (2,), path=(root, '_vertex_neighbors_host', v, j, 2), role=root + '.neighbor_dx.' + str(v) + '.' + str(j))
            adjacency += 1
    add('_vertex_equality_operands', (3 * adjacency + 5 * V, 3))
    add('_vertex_equality_topology', (4 + V + 2 * adjacency,), 'int32')
    for field, shape in (('_flexvert_eq_pos', (B, V, 2)), ('_flexvert_eq_J', (B, V, 2, max(N, 1))), ('_flexvert_eq_vel', (B, V, 2)), ('_flexvert_eq_imp', (B, V, 2)), ('_flexvert_eq_aref', (B, V, 2)), ('_flexvert_eq_R', (B, V, 2))):
        add(field, shape)
    for field, name in (('_recovery_body_parentid', 'body_parentid'), ('_recovery_body_jntadr', 'body_jntadr'), ('_recovery_body_jntnum', 'body_jntnum'), ('_recovery_jnt_type', 'jnt_type'), ('_recovery_jnt_dofadr', 'jnt_dofadr')):
        add(field, tuple(np.asarray(getattr(model, name)).shape), 'int32')
    for field, shape, dtype in (('_recovery_vert_bodyid', (V,), 'int32'), ('_recovery_vert_local', (V, 3), 'float32'), ('_recovery_vert_centered', (V,), 'int32'), ('_recovery_node_bodyid', (NN,), 'int32'), ('_recovery_node_local', (NN, 3), 'float32'), ('_recovery_node_centered', (NN,), 'int32'), ('_recovery_point_dims', (7 + B,), 'int32'), ('_recovery_edge_dims', (4 + B,), 'int32'), ('_recovery_edge_force_dims', (5,), 'int32'), ('_recovery_copy_dims', (2 + B,), 'int32'), ('_recovery_matvec_dims', (3 + B,), 'int32')):
        add(field, shape, dtype)
    for field, shape in (('_flexvert_xpos', (B, V, 3)), ('_flexvert_xpos_low', (B, V, 3)), ('_flexvert_xpos_tail', (B, V, 3)), ('_zero_body_pos_low', (B, NB, 3)), ('_zero_body_pos_tail', (B, NB, 3)), ('_flexvert_xvel', (B, V, 3)), ('_flexedge_length', (B, E)), ('_flexedge_velocity', (B, E)), ('_flexedge_dir', (B, E, 3)), ('_flexvert_J', (B, V, 3, max(N, 1))), ('_flexvert_spatial_J', (1,)), ('_flexedge_J', (B, E, max(N, 1))), ('_node_xpos', (B, NN, 3)), ('_node_xpos_low', (B, NN, 3)), ('_node_xpos_tail', (B, NN, 3)), ('_node_xvel', (B, NN, 3)), ('_node_J', (B, NN, 3, max(N, 1))), ('_qfrc_passive', (B, max(N, 1))), ('_damping_tangent', (B, max(N, 1), max(N, 1))), ('_stiffness_tangent', (B, max(N, 1), max(N, 1))), ('_recovery_qfrc_passive', (B, max(N, 1))), ('_recovery_damping_tangent', (B, max(N, 1), max(N, 1))), ('_recovery_stiffness_tangent', (B, max(N, 1), max(N, 1)))):
        add(field, shape)
    for name in ('interp_stiffness', 'interp_damped_stiffness', 'bend_stiffness', 'bend_damped_stiffness', 'edge_velocity_derivative'):
        add('_operator_workspace.' + name, (B, N, N))
    for name in ('interp_stiffness', 'interp_damped_stiffness', 'bend_stiffness', 'bend_damped_stiffness'):
        add('_material_matvec_workspace.' + name, (B, N))
    for field in ('_eq_pos', '_eq_imp', '_eq_aref', '_eq_R'):
        add(field, (B, E))
    add('_eq_raw_context', (B, E, 5))
    for name in ('_flexvert_xpos', '_flexvert_xpos_low', '_flexvert_xpos_tail', '_flexvert_J', '_node_xpos', '_node_xpos_low', '_node_xpos_tail', '_node_J', '_flexedge_length', '_flexedge_dir', '_flexedge_J', '_flexvert_eq_pos', '_flexvert_eq_J'):
        add('_position_context_buffers.' + name, shapes[name])
    for name, shape in (('body_pos', (B, NB, 3)), ('body_pos_low', (B, NB, 3)), ('body_pos_tail', (B, NB, 3)), ('body_quat', (B, NB, 4)), ('joint_anchor', (B, NJ, 3)), ('joint_axis', (B, NJ, 3))):
        add('_position_context_buffers.' + name, shape)
    material = _original013_flex_material_layout(model, d)
    S = material['stretch_count']
    C = material['bend_count']
    I = material['interp_count']
    F = len(material['shell_face_nodes'])
    K = material['shell_bend_count']
    for field, shape, dtype in (('_stretch_vertex', (S, 4), 'int32'), ('_stretch_edge', (S, 6), 'int32'), ('_stretch_metric', (S, 6, 6), 'float32'), ('_stretch_edge_count', (S,), 'int32'), ('_stretch_vertex_count', (S,), 'int32'), ('_stretch_damping', (S,), 'float32'), ('_material_dummy_i', (1,), 'int32'), ('_material_dummy_f', (1,), 'float32'), ('_bend_vertex', (C, 4), 'int32'), ('_bend_data', (C, 17), 'float32'), ('_bend_damping', (C,), 'float32'), ('_bend_dofadr', (C, 4), 'int32'), ('_bend_dofnum', (C, 4), 'int32'), ('_interp_nodes', (I, 27), 'int32'), ('_interp_matrix', (I, 81, 81), 'float32'), ('_interp_grad', (I, 27, 3), 'float32'), ('_interp_meta', (I, 5), 'int32'), ('_interp_damping', (I,), 'float32'), ('_shell_face_nodes', (F, 9), 'int32'), ('_shell_face_axes', (F, 3), 'int32'), ('_shell_face_order', (F,), 'int32'), ('_shell_bend_records', (K, 10), 'float32')):
        add(field, shape, dtype)
    for index, nodes in enumerate(material['interp_nodes']):
        add('_interp_nodes_long.' + str(index), (len(nodes),), 'int64', path=(root, '_interp_nodes_long', index))
    import mujoco
    for eqid in range(int(model.neq)):
        kind = int(model.eq_type[eqid])
        f = int(model.eq_obj1id[eqid])
        if kind == int(mujoco.mjtEq.mjEQ_FLEX):
            if not 0 <= f < d.nflex:
                raise ValueError('original compiled flex equality flex ID invalid')
            for key, shape in (('dmin', (1, E)), ('dmax', (1, E)), ('width', (1, E)), ('mid', (1, E)), ('power', (1, E)), ('solimp', (5,)), ('solref', (2,)), ('b0', (1, E)), ('k0', (1, E)), ('diag', (1, E))):
                add('_equality_parameter_sets.' + str(eqid) + '.' + key, shape, path=(root, '_equality_parameter_sets', eqid, key))
        elif kind == int(mujoco.mjtEq.mjEQ_FLEXVERT):
            if not 0 <= f < d.nflex:
                raise ValueError('original compiled flexvert equality flex ID invalid')
            VN = int(model.flex_vertnum[f])
            for key, shape in (('solimp', (5,)), ('solref', (2,)), ('diag', (1, 2 * VN))):
                add('_flexvert_eq_param_sets.' + str(eqid) + '.' + key, shape, path=(root, '_flexvert_eq_param_sets', eqid, key))
    for eqid, node_count, neig, npe, order, shell in material['flexstrain']:
        for key, shape, dtype in (('node_ids_t', (node_count,), 'int64'), ('shape_grad', (npe, 3), 'float32'), ('eigenvectors', (neig, npe, 3), 'float32'), ('solimp', (5,), 'float32'), ('solref', (2,), 'float32')):
            add('_flexstrain_records.' + str(eqid) + '.' + key, shape, dtype, path=(root, '_flexstrain_records', eqid, key))
        add('_position_context_buffers.flexstrain_' + str(eqid) + '_pos', (B, neig))
        add('_position_context_buffers.flexstrain_' + str(eqid) + '_J', (B, neig, max(N, 1)))
    views = []
    aliases = []
    for key, index in (('pos', 0), ('impedance', 1), ('b0', 2), ('k0', 3), ('diag', 4)):
        views.append(((root, '_equality_position_context', key), (root, '_eq_raw_context'), (B, E), (5 * max(E, 1), 5), index, 4 * B * E * 5))
    for key, field in (('edge_J', '_flexedge_J'),):
        aliases.append(((root, '_equality_position_context', key), (root, field)))
    if len({t.role for t in terms}) != len(terms):
        raise SourcePlanIncomplete('flex constructor roles collide')
    return ConstructorFlexTerms(recipe.profile, device, tuple(terms), (), tuple(views), tuple(aliases), ('compiled material/equality/flexstrain resident and gather sites joined; all emitted arithmetic/intermediate partial-error/backend source ownership remain OPEN', 'all exact source views/aliases, HOST/scalar/header/backend/encoded-argument/address/queued/error composition and complete original operation/lifecycle/source plans remain OPEN; physical flex018 is separate'))

def bind_constructor_flex_creations(scope, sim, terms):
    import torch
    if scope.name != 'construct' or not scope._active or scope._plan is None or (scope._ledger._sim() is not sim) or (not isinstance(terms, ConstructorFlexTerms)):
        raise SourcePlanIncomplete('flex publication has no exact original owner')

    def resolve(path):
        value = sim
        for key in path:
            value = value[key] if type(value) in (tuple, list, dict) else object.__getattribute__(value, '__dict__')[key]
        return value
    for term in terms.residents:
        value = resolve(term.path)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != term.shape or str(value.dtype) != 'torch.' + term.dtype or (value.device.type != terms.device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != term.payload_bytes):
            raise SourcePlanIncomplete('flex source backing differs: ' + term.role)
        scope.verify_created(term.role, value)
    for path, owner_path, shape, strides, offset, backing_bytes in terms.views:
        value, owner = (resolve(path), resolve(owner_path))
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or tuple(value.stride()) != strides or (value.storage_offset() != offset) or (value.dtype != torch.float32) or (value.device.type != terms.device) or (value.untyped_storage().nbytes() != backing_bytes) or (value.untyped_storage()._cdata != owner.untyped_storage()._cdata):
            raise SourcePlanIncomplete('flex retained strided view differs from original source')
    for path, owner_path in terms.exact_aliases:
        if resolve(path) is not resolve(owner_path):
            raise SourcePlanIncomplete('flex retained exact alias differs from original source')

def _original013_flex_material_layout(model, d):
    import numpy as np
    import mujoco
    from mujoco_metal.flex import MetalFlex
    _interp_shape_gradient = MetalFlex._interp_shape_gradient
    stretch_vertex, stretch_edge, stretch_metric = ([], [], [])
    stretch_vertex_host = []
    stretch_edge_count, stretch_vertex_count, stretch_damping = ([], [], [])
    for f in range(d.nflex):
        dim = int(d.dim[f])
        kadr = int(d.stiffnessadr[f])
        if dim not in (2, 3) or int(d.interp[f]) != 0 or kadr < 0:
            continue
        nvert, nedge = (dim + 1, 3 if dim == 2 else 6)
        for t in range(int(d.elemnum[f])):
            vstart = int(d.elemdataadr[f]) + t * nvert
            estart = int(d.elemedgeadr[f]) + t * nedge
            verts = int(model.flex_vertadr[f]) + np.asarray(d.elem[vstart:vstart + nvert], dtype=np.int32)
            edges = int(d.edgeadr[f]) + np.asarray(d.elemedge[estart:estart + nedge], dtype=np.int32)
            packed = np.asarray(d.stiffness[kadr + 21 * t:kadr + 21 * t + 21], dtype=np.float32)
            if len(packed) != 21:
                raise ValueError('compiled flex element stiffness is truncated')
            metric = np.zeros((6, 6), dtype=np.float32)
            index = 0
            for i in range(nedge):
                for j in range(i, nedge):
                    metric[i, j] = metric[j, i] = packed[index]
                    index += 1
            if not np.all(np.isfinite(metric)):
                raise ValueError('compiled flex stiffness must be finite and representable')
            stretch_vertex.append(np.pad(verts, (0, 4 - nvert), constant_values=-1))
            stretch_vertex_host.append(tuple(map(int, verts)))
            stretch_edge.append(np.pad(edges, (0, 6 - nedge), constant_values=-1))
            stretch_metric.append(metric)
            stretch_edge_count.append(nedge)
            stretch_vertex_count.append(nvert)
            stretch_damping.append(float(d.damping[f]))
    stretch_count = len(stretch_vertex)
    bend_vertex, bend_data, bend_damping = ([], [], [])
    bend_dofadr, bend_dofnum = ([], [])
    for f in range(d.nflex):
        if int(d.dim[f]) != 2 or int(d.bendingadr[f]) < 0 or bool(model.flex_rigid[f]):
            continue
        edge_start, edge_num = (int(d.edgeadr[f]), int(d.edgenum[f]))
        bend_start = int(d.bendingadr[f])
        vert_start = int(model.flex_vertadr[f])
        for e in range(edge_num):
            flap = d.edgeflap[edge_start + e]
            if int(flap[1]) < 0:
                continue
            pair = d.edge[edge_start + e]
            start = bend_start + 17 * e
            coeff = np.asarray(d.bending[start:start + 17], dtype=np.float32)
            if len(coeff) != 17:
                raise ValueError('compiled flex bending data is truncated')
            bend_vertex.append([int(pair[0]), int(pair[1]), int(flap[0]), int(flap[1])])
            bodies = [int(d.vertbodyid[v]) for v in bend_vertex[-1]]
            bend_dofadr.append([int(model.body_dofadr[body]) for body in bodies])
            bend_dofnum.append([int(model.body_dofnum[body]) for body in bodies])
            bend_data.append(coeff)
            bend_damping.append(float(d.damping[f]))
    bend_count = len(bend_vertex)
    interp_nodes, interp_matrix, interp_grad, interp_npe, interp_axes = ([], [], [], [], [])
    interp_damping, interp_owner = ([], [])
    shell_face_nodes, shell_face_axes, shell_face_order = ([], [], [])
    shell_face_offset_by_flex = {}
    shell_bend_records = []
    for f in range(d.nflex):
        signed_order = int(d.interp[f])
        kadr = int(d.stiffnessadr[f])
        if signed_order == 0 or kadr < 0 or bool(model.flex_rigid[f]) or (int(d.dim[f]) == 1):
            continue
        order = abs(signed_order)
        cx, cy, cz = map(int, d.cellnum[f])
        shell = signed_order < 0
        npe = (order + 1) ** (2 if shell else 3)
        has_stretch = d.stiffness[kadr] != 0 and int(d.edgeequality[f]) != 3
        if shell:
            nfe = 2 * (cy * cz + cx * cz + cx * cy)
            local_maps = []
            axes_maps = []
            sizes = [cy * cz, cy * cz, cx * cz, cx * cz, cx * cy, cx * cy]
            normals = [0, 0, 1, 1, 2, 2]
            counts = [cz, cz, cx, cx, cy, cy]
            fixed = [0, cx * order, 0, cy * order, 0, cz * order]
            offsets = np.cumsum([0] + sizes)
            ny, nz = (cy * order + 1, cz * order + 1)
            for fe in range(nfe):
                face = next((fi for fi in range(6) if fe < offsets[fi + 1]))
                within = fe - int(offsets[face])
                na0, na1, normal = ((normals[face] + 1) % 3, (normals[face] + 2) % 3, normals[face])
                q0, q1 = (within // counts[face], within % counts[face])
                ids = []
                for l0 in range(order + 1):
                    for l1 in range(order + 1):
                        g = [0, 0, 0]
                        g[normal] = fixed[face]
                        g[na0], g[na1] = (q0 * order + l0, q1 * order + l1)
                        ids.append(int(d.nodeadr[f]) + g[0] * ny * nz + g[1] * nz + g[2])
                local_maps.append(ids)
                axes_maps.append((na0, na1, normal))
            face_offset = len(shell_face_nodes)
            shell_face_offset_by_flex[f] = face_offset
            shell_face_nodes.extend(local_maps)
            shell_face_axes.extend(axes_maps)
            shell_face_order.extend([order] * nfe)
            badr = int(d.bendingadr[f])
            if badr >= 0:
                nbe = int(d.bending[badr])
                for e in range(nbe):
                    vals = np.asarray(d.bending[badr + 1 + 10 * e:badr + 1 + 10 * (e + 1)], dtype=np.float32)
                    if vals.size != 10:
                        raise ValueError('compiled interpolated shell bending record is truncated')
                    shell_bend_records.append((face_offset + int(vals[0]), face_offset + int(vals[1]), vals[2:6].copy(), float(vals[6]), vals[7:10].copy(), float(d.damping[f])))
        if not has_stretch:
            continue
        else:
            nfe = cx * cy * cz
            local_maps = []
            axes_maps = []
            ny, nz = (cy * order + 1, cz * order + 1)
            for fe in range(nfe):
                ci, cj, ck = (fe // (cy * cz), fe // cz % cy, fe % cz)
                ids = []
                for li in range(order + 1):
                    for lj in range(order + 1):
                        for lk in range(order + 1):
                            ids.append(int(d.nodeadr[f]) + (ci * order + li) * ny * nz + (cj * order + lj) * nz + ck * order + lk)
                local_maps.append(ids)
                axes_maps.append((0, 1, 2))
        npe3 = 3 * npe
        stride = npe3 * npe3
        grad_coeff = _interp_shape_gradient(order, shell=shell)
        for fe, ids in enumerate(local_maps):
            start = kadr + fe * stride
            matrix = np.asarray(d.stiffness[start:start + stride], dtype=np.float32)
            if matrix.size != stride:
                raise ValueError('compiled interpolated flex stiffness is truncated')
            if matrix[0] == 0:
                continue
            interp_nodes.append(ids)
            interp_matrix.append(matrix.reshape(npe3, npe3))
            interp_grad.append(grad_coeff)
            interp_npe.append(npe)
            interp_axes.append(axes_maps[fe])
            interp_damping.append(float(d.damping[f]))
            interp_owner.append(f)
    interp_count = len(interp_nodes)
    flexstrain = []
    for eqid in range(int(model.neq)):
        if int(model.eq_type[eqid]) != int(mujoco.mjtEq.mjEQ_FLEXSTRAIN):
            continue
        f = int(model.eq_obj1id[eqid])
        if f < 0 or f >= d.nflex:
            raise ValueError(f'compiled flexstrain equality {eqid} has invalid flex ID')
        signed_order = int(d.interp[f])
        order = abs(signed_order)
        shell = signed_order < 0
        if d.equality_row_counts[eqid] == 0:
            continue
        if order not in (1, 2) or int(d.nodenum[f]) == 0:
            raise NotImplementedError(f'compiled flexstrain equality {eqid} uses unsupported flex order {signed_order} or an empty node set')
        npe = (order + 1) ** (2 if shell else 3)
        data = np.asarray(model.eq_data[eqid], dtype=np.float64)
        if shell:
            elem = int(data[0])
            face_index = shell_face_offset_by_flex.get(f, -1) + elem
            if face_index < 0 or face_index >= len(shell_face_nodes):
                raise ValueError(f'compiled flexstrain equality {eqid} has invalid shell face {elem}')
            node_ids = np.asarray(shell_face_nodes[face_index], dtype=np.int32)
            axes = tuple(map(int, shell_face_axes[face_index]))
        else:
            ci, cj, ck = (int(data[0]), int(data[1]), int(data[2]))
            cx, cy, cz = map(int, d.cellnum[f])
            if not (0 <= ci < cx and 0 <= cj < cy and (0 <= ck < cz)):
                raise ValueError(f'compiled flexstrain equality {eqid} has invalid cell ({ci}, {cj}, {ck}) for shape ({cx}, {cy}, {cz})')
            elem = ci * cy * cz + cj * cz + ck
            ny, nz = (cy * order + 1, cz * order + 1)
            node_ids = np.asarray([int(d.nodeadr[f]) + (ci * order + li) * ny * nz + (cj * order + lj) * nz + ck * order + lk for li in range(order + 1) for lj in range(order + 1) for lk in range(order + 1)], dtype=np.int32)
            axes = (0, 1, 2)
        if node_ids.size != npe:
            raise ValueError('compiled flexstrain element node map is truncated')
        kadr = int(d.stiffnessadr[f])
        if kadr < 0:
            raise ValueError(f'compiled flexstrain equality {eqid} has no stiffness block')
        ndof = 3 * npe
        start = kadr + elem * ndof * ndof
        neig = int(d.stiffness[start])
        if neig <= 0 or neig > ndof:
            raise ValueError(f'compiled flexstrain equality {eqid} has invalid mode count {neig} for ndof={ndof}')
        vectors = np.asarray(d.stiffness[start + 1:start + 1 + neig * ndof], dtype=np.float32)
        if vectors.size != neig * ndof:
            raise ValueError('compiled flexstrain eigenmode block is truncated')
        bodies = np.asarray(d.nodebodyid[node_ids], dtype=np.int64)
        diag = float(np.mean(d.body_invweight0[2 * bodies]))
        flexstrain.append((eqid, len(node_ids), neig, npe, order, shell))
    return {'stretch_count': stretch_count, 'bend_count': bend_count, 'interp_count': interp_count, 'interp_nodes': tuple((tuple(row) for row in interp_nodes)), 'shell_face_nodes': tuple((tuple(row) for row in shell_face_nodes)), 'shell_bend_count': len(shell_bend_records), 'flexstrain': tuple(flexstrain)}

def compile_constructor_fixed_fill_backend_terms(pieces, recipe, *, descriptor, passive_damping_enabled):
    """Existing source-literal fresh-shape fill routes; NOT a complete bound.

    Tensor result payload is already a creation slot. Graph scalar bytes are
    additional source payloads, not SDK/pool footprint or observed completion.
    Like/preserve-format, scalar indexing, nested helpers and other operators
    stay explicit source gaps; this table never selects work or new storage.
    """
    import torch
    import torch.utils.deterministic
    deterministic = bool(torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory)
    if torch.version.git_version != '5811a8d7da873dd699ff6687092c225caffcf1bb' or not isinstance(recipe, ConstructorProgramRecipe):
        raise SourcePlanIncomplete('constructor fixed-fill source/recipe mismatch')
    selected = set(recipe.programs)
    direct = [terms for name, terms in pieces if name == 'direct']
    if len(direct) != 1 or not isinstance(direct[0], ConstructorDirectTerms) or direct[0].profile != recipe.profile or (direct[0].device != 'mps'):
        raise SourcePlanIncomplete('direct constructor backend requires exact matching MPS source component')
    selected.add(('', 'simulation.py', 'MetalSimulation'))
    by_path = {}
    for name, terms in pieces:
        if name == 'state':
            continue
        for term in terms.residents + getattr(terms, 'pending_temporaries', ()):
            if term.path == ():
                continue
            if term.path in by_path:
                raise SourcePlanIncomplete('constructor fill source owner path collides')
            by_path[term.path] = term
    sites = []
    for root, unit, kind, path, method, value in (('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_dummy'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'act_dot'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'act_next'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'ctrl_used'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'force'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'length'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'moment'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'qfrc'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'user_bias'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'user_gain'), 'ones', 1), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'velocity'), 'zeros', 0), ('_actuators', 'stateful_actuation.py', 'MetalActuators', ('_actuators', '_ws', 'velocity_derivative'), 'zeros', 0), ('_cable', 'bundled_cable.py', 'MetalBundledCable', ('_cable', '_dummy'), 'zeros', 0), ('_cable', 'bundled_cable.py', 'MetalBundledCable', ('_cable', '_flags'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_allow_indefinite'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_euler_dt'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_phase'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_row_index'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_workspace', 'all_world_mask'), 'ones', 1), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_workspace', 'dof_mask'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_workspace', 'factor_status'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_workspace', 'status'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_workspace', 'zero_blocks'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_workspace', 'zero_rhs_low'), 'zeros', 0), ('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance', ('_constraint_impedance', '_workspace', 'R'), 'zeros', 0), ('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance', ('_constraint_impedance', '_workspace', 'active_rows'), 'ones', 1), ('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance', ('_constraint_impedance', '_workspace', 'cone_mu'), 'zeros', 0), ('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance', ('_constraint_impedance', '_workspace', 'diagA'), 'zeros', 0), ('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance', ('_constraint_impedance', '_workspace', 'diagonal'), 'zeros', 0), ('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance', ('_constraint_impedance', '_workspace', 'world_status'), 'zeros', 0), ('_coupled_constraints', 'coupled_constraints.py', 'MetalCoupledConstraints', ('_coupled_constraints', '_sdf_stage_dims'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_params'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'active_dof'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'basis'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'coefficients'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'coo_product'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'coo_product_low'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'cycle_iterations'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'cycle_stop'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'done'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'edge_values'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'givens_cos'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'givens_sin'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'hessenberg'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'iterations'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'residual'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'residual_rhs'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'residual_vector'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'rhs_norms'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'solution'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'status'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'work'), 'zeros', 0), ('_effective_implicit', 'implicit_effective.py', 'MetalEffectiveImplicitSolve', ('_effective_implicit', '_workspace', 'work_low'), 'zeros', 0), ('_exact_impedance_dense_solver', 'smooth_solve.py', 'MetalFactorizedSolve', ('_exact_impedance_dense_solver', '_empty_input'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_damping_tangent'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_edge_b0'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_edge_diag'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_edge_k0'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexedge_J'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexedge_dir'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexedge_length'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexedge_velocity'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexvert_J'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexvert_eq_J'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexvert_eq_pos'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexvert_eq_vel'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexvert_xpos'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexvert_xvel'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_material_dummy_f'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_material_dummy_i'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_node_J'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_node_xpos'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_qfrc_passive'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_stiffness_tangent'), 'zeros', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_zero_body_pos_low'), 'zeros', 0), ('_fluid', 'fluid.py', 'MetalInertiaBoxFluid', ('_fluid', '_dummy'), 'zeros', 0), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_dummy_int'), 'zeros', 0), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_empty_input'), 'zeros', 0), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_sleep_filter'), 'zeros', 0), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_zero_acc_low'), 'zeros', 0), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_zero_override_words'), 'zeros', 0), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_zero_words'), 'zeros', 0), ('_midpoint', 'implicit_midpoint.py', 'FreeBodyMidpointProgram', ('_midpoint', '_empty'), 'zeros', 0), ('_passive', 'passive.py', 'MetalPassiveForces', ('_passive', '_dummy'), 'zeros', 0), ('_passive', 'passive.py', 'MetalPassiveForces', ('_passive', '_dummy_int'), 'zeros', 0), ('_passive', 'passive.py', 'MetalPassiveForces', ('_passive', '_gravcomp_output'), 'zeros', 0), ('_passive', 'passive.py', 'MetalPassiveForces', ('_passive', '_gravcomp_zero_wrench'), 'zeros', 0), ('_passive', 'passive.py', 'MetalPassiveForces', ('_passive', '_projection_accumulate'), 'zeros', 0), ('_passive', 'passive.py', 'MetalPassiveForces', ('_passive', '_projection_clear'), 'ones', 1), ('_passive', 'passive.py', 'MetalPassiveForces', ('_passive', '_sleep_filter'), 'zeros', 0), ('_passive', 'passive.py', 'MetalPassiveForces', ('_passive', '_wrench'), 'zeros', 0), ('_raw_sensor_program', 'sensors.py', 'SensorProgram', ('_raw_sensor_program', '_output'), 'zeros', 0), ('_raw_sensor_program', 'sensors.py', 'SensorProgram', ('_raw_sensor_program', '_stage_mask'), 'ones', 1), ('_raw_sensor_program', 'sensors.py', 'SensorProgram', ('_raw_sensor_program', '_tactile_failed'), 'zeros', 0), ('_raw_sensor_program', 'sensors.py', 'SensorProgram', ('_raw_sensor_program', '_tactile_previous'), 'zeros', 0), ('_raw_sensor_program', 'sensors.py', 'SensorProgram', ('_raw_sensor_program', '_tactile_status'), 'zeros', 0), ('_sensors', 'sensors.py', 'SensorProgram', ('_sensors', '_output'), 'zeros', 0), ('_sensors', 'sensors.py', 'SensorProgram', ('_sensors', '_stage_mask'), 'ones', 1), ('_sensors', 'sensors.py', 'SensorProgram', ('_sensors', '_tactile_failed'), 'zeros', 0), ('_sensors', 'sensors.py', 'SensorProgram', ('_sensors', '_tactile_previous'), 'zeros', 0), ('_sensors', 'sensors.py', 'SensorProgram', ('_sensors', '_tactile_status'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', '_mode_advance'), 'ones', 1), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', '_mode_wake'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', '_zero_pose_mismatch'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', '_zero_qfrc'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', '_zero_xfrc'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'active_worlds_default'), 'ones', 1), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'awake_counts'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'body_awake_ids'), 'full', -1), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'body_awake_mask'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'constraints_active'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'dof_awake_ids'), 'full', -1), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'links'), 'full', -1), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'links_overflow'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'status'), 'zeros', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'tree_awake'), 'ones', 1), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_all_world_mask'), 'ones', 1), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_awake_flags'), 'zeros', 0), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_empty_input'), 'zeros', 0), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_empty_int'), 'zeros', 0), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_solution'), 'zeros', 0), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_solution_low'), 'zeros', 0), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_status'), 'zeros', 0), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_zero_pair_low'), 'zeros', 0), ('_sparse_flex_implicit', 'sparse_flex_implicit.py', 'SparseFlexImplicitCorrection', ('_sparse_flex_implicit', '_active'), 'zeros', 0), ('_sparse_flex_implicit', 'sparse_flex_implicit.py', 'SparseFlexImplicitCorrection', ('_sparse_flex_implicit', '_full_derivative_values'), 'zeros', 0), ('_sparse_flex_implicit', 'sparse_flex_implicit.py', 'SparseFlexImplicitCorrection', ('_sparse_flex_implicit', '_iterations'), 'zeros', 0), ('_sparse_flex_implicit', 'sparse_flex_implicit.py', 'SparseFlexImplicitCorrection', ('_sparse_flex_implicit', '_preconditioner_derivative_values'), 'zeros', 0), ('_sparse_flex_implicit', 'sparse_flex_implicit.py', 'SparseFlexImplicitCorrection', ('_sparse_flex_implicit', '_status'), 'zeros', 0), ('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics', ('_spatial_tendons', '_dummy'), 'zeros', 0), ('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics', ('_spatial_tendons', '_source_pose'), 'zeros', 0), ('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics', ('_spatial_tendons', '_ws', 'armature'), 'zeros', 0), ('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics', ('_spatial_tendons', '_ws', 'damping'), 'zeros', 0), ('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics', ('_spatial_tendons', '_ws', 'dots'), 'zeros', 0), ('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics', ('_spatial_tendons', '_ws', 'jacobian'), 'zeros', 0), ('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics', ('_spatial_tendons', '_ws', 'length'), 'zeros', 0), ('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics', ('_spatial_tendons', '_ws', 'qfrc'), 'zeros', 0), ('_spatial_tendons', 'spatial_tendons.py', 'MetalSpatialTendonDynamics', ('_spatial_tendons', '_ws', 'velocity'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_clear_rows_dims'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_copy_packed_dims'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_qacc'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_qacc_warmstart'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_reset_dummy_float'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_reset_dummy_int'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_reset_mask_i32'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_row_operation_mask_i32'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_row_reset_epoch'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_status'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_strided_copy_dims'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_time'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_update_rows_dims'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_warning_number'), 'zeros', 0), ('_state', 'device_state.py', 'DeviceState', ('_state', '_warning_rows_dims'), 'zeros', 0), ('_tendons', 'tendons.py', 'MetalFixedTendonDynamics', ('_tendons', '_armature_matrix'), 'zeros', 0), ('_tendons', 'tendons.py', 'MetalFixedTendonDynamics', ('_tendons', '_dummy'), 'zeros', 0), ('_tendons', 'tendons.py', 'MetalFixedTendonDynamics', ('_tendons', '_last_length'), 'zeros', 0), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_all_worlds'), 'ones', 1), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_contact_active'), 'zeros', 0), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_contact_condim'), 'zeros', 0), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_contact_force'), 'zeros', 0), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_contact_frame'), 'zeros', 0), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_contact_mask_source'), 'zeros', 0), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_contact_mu'), 'zeros', 0), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_empty_contact', 'contact_mask'), 'zeros', 0), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_empty_contact', 'pair_geoms'), 'zeros', 0), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_slot_pair'), 'full', -1), ('_touch_grid', 'bundled_touch_grid.py', 'MetalBundledTouchGrid', ('_touch_grid', '_status'), 'zeros', 0), ('_transmissions', 'transmissions.py', 'MetalTransmissions', ('_transmissions', '_dummy'), 'zeros', 0), ('_transmissions', 'transmissions.py', 'MetalTransmissions', ('_transmissions', '_dummy_int'), 'zeros', 0), ('_transmissions', 'transmissions.py', 'MetalTransmissions', ('_transmissions', '_sleep_filter'), 'zeros', 0), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_workspace', 'factor'), 'empty', None), ('_component_solver', 'component_solve.py', 'MetalComponentMassSolver', ('_component_solver', '_workspace', 'matvec_output'), 'empty', None), ('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance', ('_constraint_impedance', '_workspace', 'row_impedance'), 'empty', None), ('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance', ('_constraint_impedance', '_workspace', 'component_rhs'), 'empty', None), ('_constraint_impedance', 'constraint_impedance.py', 'MetalConstraintImpedance', ('_constraint_impedance', '_workspace', 'dense_rhs'), 'empty', None), ('_coupled_constraints', 'coupled_constraints.py', 'MetalCoupledConstraints', ('_coupled_constraints', '_pair_contact_jclear_dims'), 'empty', None), ('_coupled_constraints', 'coupled_constraints.py', 'MetalCoupledConstraints', ('_coupled_constraints', '_position_refresh_copy_dims'), 'empty', None), ('_exact_impedance_dense_solver', 'smooth_solve.py', 'MetalFactorizedSolve', ('_exact_impedance_dense_solver', '_factor'), 'empty', None), ('_exact_impedance_dense_solver', 'smooth_solve.py', 'MetalFactorizedSolve', ('_exact_impedance_dense_solver', '_pivots'), 'empty', None), ('_exact_impedance_dense_solver', 'smooth_solve.py', 'MetalFactorizedSolve', ('_exact_impedance_dense_solver', '_solution'), 'empty', None), ('_exact_impedance_dense_solver', 'smooth_solve.py', 'MetalFactorizedSolve', ('_exact_impedance_dense_solver', '_factor_status'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_recovery_point_dims'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_recovery_edge_dims'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_recovery_edge_force_dims'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_recovery_copy_dims'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_recovery_matvec_dims'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexvert_spatial_J'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_eq_pos'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_eq_raw_context'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_position_context_buffers', 'body_pos'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_position_context_buffers', 'body_pos_low'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_position_context_buffers', 'body_pos_tail'), 'empty', None), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_position_context_buffers', 'body_quat'), 'empty', None), ('_fluid', 'fluid.py', 'MetalInertiaBoxFluid', ('_fluid', '_output'), 'empty', None), ('_fluid', 'fluid.py', 'MetalInertiaBoxFluid', ('_fluid', '_derivative_base'), 'empty', None), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_candidate_qpos'), 'empty', None), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_candidate_qvel'), 'empty', None), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_candidate_time'), 'empty', None), ('_integrator', 'integration.py', 'MetalEulerIntegration', ('_integrator', '_output_status'), 'empty', None), ('_midpoint', 'implicit_midpoint.py', 'FreeBodyMidpointProgram', ('_midpoint', '_outputs', 'qvel_next'), 'empty', None), ('_midpoint', 'implicit_midpoint.py', 'FreeBodyMidpointProgram', ('_midpoint', '_outputs', 'position_velocity'), 'empty', None), ('_midpoint', 'implicit_midpoint.py', 'FreeBodyMidpointProgram', ('_midpoint', '_outputs', 'qacc'), 'empty', None), ('_midpoint', 'implicit_midpoint.py', 'FreeBodyMidpointProgram', ('_midpoint', '_outputs', 'status'), 'empty', None), ('_midpoint', 'implicit_midpoint.py', 'FreeBodyMidpointProgram', ('_midpoint', '_eligibility'), 'empty', None), ('_sensor_sleep_policy', 'sensor_sleep.py', 'SensorSleepPolicy', ('_sensor_sleep_policy', 'out'), 'empty', None), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_awake_work'), 'empty', None), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_factor'), 'empty', None), ('_solver', 'smooth_solve.py', 'MetalDenseSolve', ('_solver', '_pair_work'), 'empty', None), ('_tendons', 'tendons.py', 'MetalFixedTendonDynamics', ('_tendons', '_qfrc'), 'empty', None), ('_tendons', 'tendons.py', 'MetalFixedTendonDynamics', ('_tendons', '_damping_matrix'), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_rhs',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_twosum_float',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_twosum_mask',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_damped_qvel',), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_solver_fwdinv',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_body_wrench',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_control',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_success',), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_sensor_plugin_status',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_act_dot',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_act_vel',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_component_solution_vector',), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_component_solution_low_vector',), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_component_solve_rhs',), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_component_world_status',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_forward_position_buffers', 'spatial_tendons', 'length'), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_forward_position_buffers', 'spatial_tendons', 'jacobian'), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_forward_position_buffers', 'actuators', 'length'), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_forward_position_buffers', 'actuators', 'moment'), 'empty', None), ('', 'simulation.py', 'MetalSimulation', ('_sleep_zero',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_native_actuator_force',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_component_tendon_J',), 'zeros', 0), ('', 'simulation.py', 'MetalSimulation', ('_forward_stage_actuator_qvel',), 'zeros', 0)):
        if (root, unit, kind) not in selected or path not in by_path:
            continue
        term = by_path[path]
        if term.dtype not in ('float32', 'int32', 'int64', 'bool'):
            raise SourcePlanIncomplete('fixed fill dtype route remains unbound')
        if term.elements:
            if term.dtype == 'bool':
                initial_route, initial_scalar = ('fresh_contiguous_initial_MAX_bool_byte_fill', 0)
                initial_chunks = term.payload_bytes + (1 << 32) - 1 >> 32
            else:
                initial_route = 'fresh_contiguous_initial_NaN_or_MAX_graph_fill'
                initial_scalar, initial_chunks = (8 if term.dtype == 'int64' else 4, 0)
            sites.append(StateBackendSite(term.role + '.deterministic_initial_fill', initial_route, term.payload_bytes, 0, 0, 0, initial_scalar, 0, initial_chunks, 'NONE'))
        if term.elements == 0:
            route = 'empty_no_source_payload'
            scalar = chunks = 0
        elif method == 'empty':
            route, scalar, chunks = ('fresh_contiguous_empty_result_already_owned', 0, 0)
        elif value == 0 or term.dtype == 'bool':
            route = 'fresh_contiguous_byte_fill'
            scalar = 0
            chunks = term.payload_bytes + (1 << 32) - 1 >> 32
        else:
            route = 'fresh_contiguous_graph_scalar_fill'
            scalar = 8 if term.dtype == 'int64' else 4
            chunks = 0
        sites.append(StateBackendSite(term.role + '.' + method, route, term.payload_bytes, 0, 0, 0, scalar, 0, chunks, 'NONE'))
    state_parts = [terms for name, terms in pieces if name == 'state']
    if len(state_parts) != 1 or not isinstance(state_parts[0], StateConstructorTerms) or state_parts[0].device != direct[0].device:
        raise SourcePlanIncomplete('direct like factories require exact original state source terms')
    state_by_path = {term.path: term for term in state_parts[0].residents}
    if len(state_by_path) != len(state_parts[0].residents):
        raise SourcePlanIncomplete('original state source operand paths collide')
    for path, operand_domain, operand_path, method in ((('_rhs_low',), 'direct', ('_rhs',), 'zeros_like'), (('_forward_stage_zero_constraint',), 'direct', ('_rhs',), 'zeros_like'), (('_forward_stage_passive_force',), 'direct', ('_rhs',), 'empty_like'), (('_forward_stage_actuator_force',), 'direct', ('_rhs',), 'empty_like'), (('_applied_force',), 'direct', ('_rhs',), 'zeros_like'), (('_combined_status',), 'state', ('_status',), 'zeros_like'), (('_next_qpos',), 'state', ('_qpos',), 'zeros_like'), (('_next_qvel',), 'state', ('_qvel',), 'zeros_like'), (('_next_qacc',), 'state', ('_qacc',), 'zeros_like'), (('_check_qacc_low',), 'state', ('_qacc',), 'zeros_like'), (('_integration_qacc_low',), 'state', ('_qacc',), 'zeros_like'), (('_next_time',), 'state', ('_time',), 'zeros_like'), (('_next_status',), 'state', ('_status',), 'zeros_like')):
        term = by_path.get(path)
        operand = state_by_path.get(operand_path) if operand_domain == 'state' else by_path.get(operand_path)
        if term is None or operand is None or term.shape != operand.shape or (term.dtype != operand.dtype) or (term.elements != operand.elements) or (term.payload_bytes != operand.payload_bytes):
            raise SourcePlanIncomplete('original unconditional direct like operand/source layout differs')
        if term.dtype not in ('float32', 'int32'):
            raise SourcePlanIncomplete('original direct like source dtype route remains unbound')
        if method == 'empty_like':
            route, chunks = ('original_dense_preserved_native_empty_strided_result_already_owned', 0)
        elif method == 'zeros_like':
            route = 'original_dense_preserved_native_empty_strided_then_zero_fillBuffer'
            chunks = term.payload_bytes + (1 << 32) - 1 >> 32
        else:
            raise SourcePlanIncomplete('original direct like source method changed')
        sites.append(StateBackendSite(term.role + '.' + method, route, term.payload_bytes, 0, 0, 0, 0, 0, chunks, 'NONE'))
    for root, unit, kind, path, operand_path, method, value in (('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexvert_xpos_low'), ('_flex', '_flexvert_xpos'), 'zeros_like', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_flexvert_xpos_tail'), ('_flex', '_flexvert_xpos'), 'zeros_like', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_zero_body_pos_tail'), ('_flex', '_zero_body_pos_low'), 'zeros_like', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_node_xpos_low'), ('_flex', '_node_xpos'), 'zeros_like', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_node_xpos_tail'), ('_flex', '_node_xpos'), 'zeros_like', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_node_xvel'), ('_flex', '_node_xpos'), 'zeros_like', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_recovery_qfrc_passive'), ('_flex', '_qfrc_passive'), 'zeros_like', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_recovery_damping_tangent'), ('_flex', '_damping_tangent'), 'zeros_like', 0), ('_flex', 'flex.py', 'MetalFlex', ('_flex', '_recovery_stiffness_tangent'), ('_flex', '_stiffness_tangent'), 'zeros_like', 0), ('_sleep_schedule', 'sleep_schedule.py', 'DeviceSleepScheduler', ('_sleep_schedule', 'parent_awake_ids'), ('_sleep_schedule', 'body_awake_ids'), 'full_like', -1)):
        if (root, unit, kind) not in selected or path not in by_path:
            continue
        term = by_path[path]
        operand = by_path.get(operand_path)
        if operand is None or term.shape != operand.shape or term.dtype != operand.dtype or (term.elements != operand.elements) or (term.payload_bytes != operand.payload_bytes):
            raise SourcePlanIncomplete('original like-fill operand/source layout differs')
        if term.dtype not in ('float32', 'int32', 'int64', 'bool'):
            raise SourcePlanIncomplete('original like-fill dtype route remains unbound')
        if term.elements == 0:
            route, scalar, chunks = ('empty_like_no_source_payload', 0, 0)
        elif value == 0 or term.dtype == 'bool':
            route, scalar = ('operand_proven_contiguous_like_byte_fill', 0)
            chunks = term.payload_bytes + (1 << 32) - 1 >> 32
        else:
            route = 'operand_proven_contiguous_like_graph_scalar_fill'
            scalar, chunks = (8 if term.dtype == 'int64' else 4, 0)
        sites.append(StateBackendSite(term.role + '.' + method, route, term.payload_bytes, 0, 0, 0, scalar, 0, chunks, 'NONE'))
    import numpy as np
    from mujoco_metal.model import ModelDescriptor
    if not isinstance(descriptor, ModelDescriptor) or type(passive_damping_enabled) is not bool:
        raise SourcePlanIncomplete('original descriptor/profile source required for direct uploads')
    nv = _count('direct upload descriptor nv', descriptor.nv)
    mask_term = by_path.get(('_euler_damping_dofs',))
    damping_term = by_path.get(('_damping',))
    if mask_term is None or mask_term.shape != (nv,) or mask_term.dtype != 'bool' or (mask_term.elements != nv) or (mask_term.payload_bytes != nv):
        raise SourcePlanIncomplete('original Euler mask upload source metadata differs')
    if damping_term is None or damping_term.shape != (nv,) or damping_term.dtype != 'float32' or (damping_term.elements != nv) or (damping_term.payload_bytes != 4 * nv):
        raise SourcePlanIncomplete('original damping upload source metadata differs')
    if passive_damping_enabled:
        operand = descriptor.dof_damping
        if not isinstance(operand, np.ndarray) or operand.shape != (nv,) or operand.dtype not in (np.dtype('float32'), np.dtype('float64')) or (not operand.flags.c_contiguous):
            raise SourcePlanIncomplete('original descriptor damping upload dtype/layout remains unbound')
        damping_source_dtype = str(operand.dtype)
    else:
        damping_source_dtype = 'float64'
    damping_cast = 0 if damping_source_dtype == 'float32' else 4 * nv
    for term, route, cast in ((mask_term, 'original_numpy_bool_C_copy_to_MPS_dense_blit', 0), (damping_term, 'original_numpy_' + damping_source_dtype + '_CPU_float32_cast_to_MPS_dense_blit', damping_cast)):
        chunks = term.payload_bytes + (1 << 31) - 1 >> 31
        sites.append(StateBackendSite(term.role + '.original_numpy_upload', route if term.payload_bytes else 'empty_no_blit_or_wait', term.payload_bytes, cast, 0, 0, 0, 0, chunks, 'COMMIT_AND_WAIT_requested' if term.payload_bytes else 'NONE'))
    nested_parts = [terms for name, terms in pieces if name == 'nested']
    if len(nested_parts) != 1 or not isinstance(nested_parts[0], ConstructorSmoothPassiveTerms) or nested_parts[0].profile != recipe.profile or (nested_parts[0].device != direct[0].device):
        raise SourcePlanIncomplete('original FK uploads require exact nested source terms')
    for root, unit, kind in recipe.programs:
        if kind not in ('MetalSmoothDynamics', 'MetalPassiveForces'):
            continue
        for field, dtype in (('static_int', 'int32'), ('static_float', 'float32')):
            path = (root, '_fk', '_arrays', field)
            term = by_path.get(path)
            if term is None or term.dtype != dtype or type(term.elements) is not int or (term.elements < 1) or (term.shape != (term.elements,)) or (term.payload_bytes != 4 * term.elements) or (term.role != 'constructor.nested.' + '.'.join(path)):
                raise SourcePlanIncomplete('original FK packed upload source layout/owner differs')
            chunks = term.payload_bytes + (1 << 31) - 1 >> 31
            sites.append(StateBackendSite(term.role + '.original_FK_packed_upload', 'original_typed_C_numpy_alias_to_MPS_dense_blit', term.payload_bytes, 0, 0, 0, 0, 0, chunks, 'COMMIT_AND_WAIT_requested'))
        fk_source_terms = nested_parts[0].residents + nested_parts[0].pending_temporaries
        fk_by_role = {term.role: term for term in fk_source_terms}
        if len(fk_by_role) != len(fk_source_terms):
            raise SourcePlanIncomplete('FK source roles collide')
        fk_owner = root + '._fk'
        fk_epochs = ('first', 'final') if kind == 'MetalSmoothDynamics' else ('only',)
        for fk_epoch in fk_epochs:
            for fk_field, fk_factory, fk_dtype in (('pose_output', 'empty', 'float32'), ('dims', 'tensor', 'int32'), ('auxiliary', 'zeros', 'float32'), ('position_words', 'zeros', 'float32'), ('qpos', 'empty', 'float32'), ('tree_awake', 'ones', 'int32'), ('tree_awake_cast', 'empty', 'int32'), ('all_world_mask', 'ones', 'int32')):
                fk_path = (root, '_fk', '_workspace', 'outputs', fk_field)
                fk_final = by_path.get(fk_path)
                fk_role = 'constructor.nested.pending.' + fk_owner + '.first_workspace.' + fk_field if fk_epoch == 'first' else 'constructor.nested.' + '.'.join(fk_path)
                fk_term = fk_by_role.get(fk_role)
                if fk_final is None or fk_term is None or fk_term.dtype != fk_dtype or (fk_term.shape != fk_final.shape) or (fk_term.dtype != fk_final.dtype) or (fk_term.elements != fk_final.elements) or (fk_term.payload_bytes != fk_final.payload_bytes) or (fk_term.payload_bytes != 4 * fk_term.elements):
                    raise SourcePlanIncomplete('original FK workspace source epoch/layout differs')
                if fk_factory == 'tensor':
                    sites.append(StateBackendSite(fk_term.role + '.original_dims_list_upload', 'original_int32_list_to_MPS_dense_blit', fk_term.payload_bytes, 0, fk_term.payload_bytes, 0, 0, 0, fk_term.payload_bytes + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested' if fk_term.payload_bytes else 'NONE'))
                    continue
                if fk_term.elements:
                    sites.append(StateBackendSite(fk_term.role + '.original_initial_deterministic_fill', 'fresh_contiguous_initial_NaN_or_MAX_graph_fill', fk_term.payload_bytes, 0, 0, 0, 4, 0, 0, 'NONE'))
                if fk_factory == 'empty':
                    fk_route, fk_scalar, fk_chunks = ('fresh_contiguous_empty_result_already_owned', 0, 0)
                elif fk_factory == 'zeros':
                    fk_route, fk_scalar = ('fresh_contiguous_zero_fillBuffer', 0)
                    fk_chunks = fk_term.payload_bytes + (1 << 32) - 1 >> 32
                elif fk_factory == 'ones':
                    fk_route, fk_scalar, fk_chunks = ('fresh_contiguous_graph_one_fill', 4 if fk_term.elements else 0, 0)
                else:
                    raise SourcePlanIncomplete('original FK workspace factory remains unbound')
                sites.append(StateBackendSite(fk_term.role + '.original_workspace_' + fk_factory, fk_route, fk_term.payload_bytes, 0, 0, 0, fk_scalar, 0, fk_chunks, 'NONE'))
            fk_nb = _count('original FK auxiliary nbody', descriptor.nbody)
            if fk_nb:
                fk_b = _count('original FK auxiliary batch', dict(recipe.selection_metadata)['batch'], 1)
                fk_nm = _count('original FK auxiliary nmocap', descriptor.nmocap)
                fk_tree_offset = fk_b * fk_nm * 7 if fk_nm else 1
                fk_aux_role = 'constructor.nested.pending.' + fk_owner + '.first_workspace.auxiliary' if fk_epoch == 'first' else 'constructor.nested.' + fk_owner + '._workspace.outputs.auxiliary'
                fk_aux = fk_by_role.get(fk_aux_role)
                if fk_aux is None or fk_aux.dtype != 'float32' or fk_tree_offset + len(('body_treeid', 'body_mocapid')) * fk_nb > fk_aux.elements:
                    raise SourcePlanIncomplete('original FK auxiliary copy source word range differs')
                for fk_index, fk_field in enumerate(('body_treeid', 'body_mocapid')):
                    fk_copy_offset = fk_tree_offset + fk_index * fk_nb
                    if fk_copy_offset < 0 or fk_copy_offset + fk_nb > fk_aux.elements:
                        raise SourcePlanIncomplete('original FK auxiliary view word endpoint differs')
                    fk_upload_role = 'constructor.nested.pending.' + fk_owner + '.' + fk_epoch + '_aux_upload.' + fk_field
                    fk_upload = fk_by_role.get(fk_upload_role)
                    if fk_upload is None or fk_upload.dtype != 'float32' or fk_upload.shape != (fk_nb,) or (fk_upload.elements != fk_nb) or (fk_upload.payload_bytes != 4 * fk_nb):
                        raise SourcePlanIncomplete('original FK auxiliary upload source extent differs')
                    fk_chunks = fk_upload.payload_bytes + (1 << 31) - 1 >> 31
                    sites.append(StateBackendSite(fk_upload.role + '.original_aux_numpy_upload', 'original_C_numpy_float32_to_MPS_dense_blit', fk_upload.payload_bytes, 0, 0, 0, 0, 0, fk_chunks, 'COMMIT_AND_WAIT_requested'))
                    sites.append(StateBackendSite(fk_upload.role + '.original_aux_queued_copy', 'original_same_dtype_contiguous_MPS_auxiliary_slice_blit', fk_upload.payload_bytes, 0, 0, 0, 0, 0, fk_chunks, 'NONE'))
    from mujoco_metal.source_rigid import source_rigid_position_words
    for root, unit, kind in recipe.programs:
        if kind != 'MetalSmoothDynamics':
            continue
        rigid_root = (root, '_source_rigid')
        for rigid_field, rigid_dtype in (('meta', 'int32'), ('constants', 'float32')):
            rigid_path = rigid_root + (rigid_field,)
            rigid_term = by_path.get(rigid_path)
            if rigid_term is None or rigid_term.dtype != rigid_dtype or type(rigid_term.elements) is not int or (rigid_term.elements < (1 if rigid_field == 'meta' else 0)) or (rigid_term.shape != (rigid_term.elements,)) or (rigid_term.payload_bytes != 4 * rigid_term.elements) or (rigid_term.role != 'constructor.nested.' + '.'.join(rigid_path)):
                raise SourcePlanIncomplete('original SourceRigid upload source layout/owner differs')
            rigid_chunks = rigid_term.payload_bytes + (1 << 31) - 1 >> 31
            sites.append(StateBackendSite(rigid_term.role + '.original_numpy_upload', 'original_typed_C_numpy_inferred_dtype_to_MPS_dense_blit' if rigid_term.elements else 'empty_no_blit_or_wait', rigid_term.payload_bytes, 0, 0, 0, 0, 0, rigid_chunks, 'COMMIT_AND_WAIT_requested' if rigid_term.elements else 'NONE'))
        rigid_b = _count('original SourceRigid batch', dict(recipe.selection_metadata)['batch'], 1)
        rigid_nb = _count('original SourceRigid nbody', descriptor.nbody)
        rigid_nv = _count('original SourceRigid nv', descriptor.nv)
        rigid_pw = source_rigid_position_words(descriptor)
        rigid_vw = 3 * (18 * rigid_nb + 6 * rigid_nv)
        for rigid_field, rigid_width in (('position_packet', rigid_pw), ('velocity_packet', rigid_vw)):
            rigid_path = rigid_root + (rigid_field,)
            rigid_term = by_path.get(rigid_path)
            if rigid_term is None or rigid_term.shape != (rigid_b, rigid_width) or rigid_term.dtype != 'float32' or (rigid_term.elements != rigid_b * rigid_width) or (rigid_term.payload_bytes != 4 * rigid_term.elements) or (rigid_term.role != 'constructor.nested.' + '.'.join(rigid_path)):
                raise SourcePlanIncomplete('original SourceRigid packet source layout/owner differs')
            if rigid_term.elements:
                sites.append(StateBackendSite(rigid_term.role + '.original_initial_deterministic_fill', 'fresh_contiguous_initial_NaN_graph_fill', rigid_term.payload_bytes, 0, 0, 0, 4, 0, 0, 'NONE'))
            sites.append(StateBackendSite(rigid_term.role + '.original_zero_fill', 'fresh_contiguous_zero_fillBuffer', rigid_term.payload_bytes, 0, 0, 0, 0, 0, rigid_term.payload_bytes + (1 << 32) - 1 >> 32, 'NONE'))
        rigid_path = rigid_root + ('dims',)
        rigid_term = by_path.get(rigid_path)
        if rigid_term is None or rigid_term.shape != (7,) or rigid_term.dtype != 'int32' or (rigid_term.elements != 7) or (rigid_term.payload_bytes != 4 * 7) or (rigid_term.role != 'constructor.nested.' + '.'.join(rigid_path)):
            raise SourcePlanIncomplete('original SourceRigid dims source layout/owner differs')
        sites.append(StateBackendSite(rigid_term.role + '.original_dims_list_upload', 'original_int32_list_to_MPS_dense_blit', rigid_term.payload_bytes, 0, rigid_term.payload_bytes, 0, 0, 0, rigid_term.payload_bytes + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested'))
    smooth_nested = [terms for name, terms in pieces if name == 'nested']
    if len(smooth_nested) != 1 or not isinstance(smooth_nested[0], ConstructorSmoothPassiveTerms) or smooth_nested[0].profile != recipe.profile or (smooth_nested[0].device != direct[0].device):
        raise SourcePlanIncomplete('original smooth uploads require exact nested source terms')
    smooth_aliases = dict(smooth_nested[0].exact_aliases)
    for root, unit, kind in recipe.programs:
        if kind != 'MetalSmoothDynamics':
            continue
        for smooth_name in ('body_parentid', 'body_rootid', 'body_treeid', 'body_jntadr', 'body_jntnum', 'body_dofadr', 'body_dofnum', 'dof_parentid', 'dof_bodyid', 'jnt_type', 'jnt_dofadr', 'body_mass', 'body_inertia', 'dof_armature', 'dof_simplenum', 'dof_M0', 'dof_M0_low', 'gravity', 'tendon_armature'):
            smooth_path = (root, '_arrays', smooth_name)
            smooth_term = by_path.get(smooth_path)
            if smooth_term is None or smooth_term.dtype not in ('int32', 'float32') or type(smooth_term.elements) is not int or (smooth_term.elements < 0) or (smooth_term.shape != (smooth_term.elements,)) or (smooth_term.payload_bytes != 4 * smooth_term.elements) or (smooth_term.role != 'constructor.nested.' + '.'.join(smooth_path)):
                raise SourcePlanIncomplete('original smooth prepared upload source layout/owner differs')
            smooth_chunks = smooth_term.payload_bytes + (1 << 31) - 1 >> 31
            sites.append(StateBackendSite(smooth_term.role + '.original_prepared_numpy_upload', 'original_typed_C_numpy_alias_to_MPS_dense_blit' if smooth_term.elements else 'empty_no_blit_or_wait', smooth_term.payload_bytes, 0, 0, 0, 0, 0, smooth_chunks, 'COMMIT_AND_WAIT_requested' if smooth_term.elements else 'NONE'))
        for smooth_field, smooth_dtype in (('_tree_layout_device', 'int32'), ('_dof_treeid_device', 'int32'), ('_tendon_treeid_device', 'int32'), ('_tendon_treenum_device', 'int32'), ('_tendon_j_rowadr_device', 'int32'), ('_tendon_j_rownnz_device', 'int32'), ('_tendon_j_colind_device', 'int32'), ('_mass_rowadr_device', 'int32'), ('_mass_rownnz_device', 'int32'), ('_mass_colind_device', 'int32'), ('_effective_tendon_armature_device', 'float32')):
            smooth_path = (root, smooth_field)
            smooth_term = by_path.get(smooth_path)
            if smooth_term is None or smooth_term.dtype != smooth_dtype or type(smooth_term.elements) is not int or (smooth_term.elements < 0) or (smooth_term.shape != (smooth_term.elements,)) or (smooth_term.payload_bytes != 4 * smooth_term.elements) or (smooth_term.role != 'constructor.nested.' + '.'.join(smooth_path)):
                raise SourcePlanIncomplete('original smooth explicit upload source layout/owner differs')
            smooth_chunks = smooth_term.payload_bytes + (1 << 31) - 1 >> 31
            sites.append(StateBackendSite(smooth_term.role + '.original_explicit_numpy_upload', 'original_typed_C_numpy_copy_or_placeholder_to_MPS_dense_blit' if smooth_term.elements else 'empty_no_blit_or_wait', smooth_term.payload_bytes, 0, 0, 0, 0, 0, smooth_chunks, 'COMMIT_AND_WAIT_requested' if smooth_term.elements else 'NONE'))
        smooth_column = (root, '_bias_column_offsets')
        smooth_alias_paths = tuple(((root, name) for name in ('_bias_empty_index', '_bias_edge_rows', '_bias_edge_slots')))
        smooth_alias_selected = tuple((smooth_aliases.get(path) == smooth_column for path in smooth_alias_paths))
        if all(smooth_alias_selected):
            if any((by_path.get((root, name)) is not None for name in ('_bias_edge_rows', '_bias_edge_slots'))):
                raise SourcePlanIncomplete('original smooth None-column aliases contradict owned source')
            smooth_term = by_path.get(smooth_column)
            if smooth_term is None or smooth_term.shape != (1,) or smooth_term.dtype != 'int32' or (smooth_term.elements != 1) or (smooth_term.payload_bytes != 4):
                raise SourcePlanIncomplete('original smooth None-column zero source differs')
            if True:
                sites.append(StateBackendSite(smooth_term.role + '.original_initial_deterministic_fill', 'fresh_contiguous_initial_MAX_graph_fill', smooth_term.payload_bytes, 0, 0, 0, 4, 0, 0, 'NONE'))
            sites.append(StateBackendSite(smooth_term.role + '.original_none_column_zero', 'fresh_contiguous_zero_fillBuffer', smooth_term.payload_bytes, 0, 0, 0, 0, 0, 1, 'NONE'))
        else:
            if any(smooth_alias_selected):
                raise SourcePlanIncomplete('original smooth sparse column source alias selection differs')
            for smooth_field, smooth_dtype in (('_bias_column_offsets', 'int32'), ('_bias_edge_rows', 'int32'), ('_bias_edge_slots', 'int32')):
                smooth_path = (root, smooth_field)
                smooth_term = by_path.get(smooth_path)
                if smooth_term is None or smooth_term.dtype != smooth_dtype or type(smooth_term.elements) is not int or (smooth_term.elements < 1) or (smooth_term.shape != (smooth_term.elements,)) or (smooth_term.payload_bytes != 4 * smooth_term.elements) or (smooth_term.role != 'constructor.nested.' + '.'.join(smooth_path)):
                    raise SourcePlanIncomplete('original smooth sparse column source layout/owner differs')
                smooth_chunks = smooth_term.payload_bytes + (1 << 31) - 1 >> 31
                sites.append(StateBackendSite(smooth_term.role + '.original_sparse_column_numpy_upload', 'original_frozen_int32_C_copy_to_MPS_dense_blit', smooth_term.payload_bytes, 0, 0, 0, 0, 0, smooth_chunks, 'COMMIT_AND_WAIT_requested'))
    for root, unit, kind in recipe.programs:
        if kind != 'MetalSmoothDynamics':
            continue
        smooth_source = smooth_nested[0]
        smooth_nb, smooth_nv = (int(descriptor.nbody), int(descriptor.nv))
        smooth_mass = (root, '_workspace', 'mass') in by_path
        smooth_blocks = (root, '_workspace', 'mass_blocks') in by_path
        if smooth_mass == smooth_blocks:
            raise SourcePlanIncomplete('original smooth mass source selection differs')
        smooth_none_column = all((smooth_aliases.get((root, name)) == (root, '_bias_column_offsets') for name in ('_bias_empty_index', '_bias_edge_rows', '_bias_edge_slots')))
        for smooth_field, smooth_factory, smooth_dtype, smooth_fill_source in (('_workspace.mass_low', 'buffer', 'float32', '0'), ('_workspace.mass_sparse_product', 'buffer', 'float32', '0'), ('_workspace.pose_status', 'zeros', 'int32', '0'), ('_workspace.mass_zero_blocks', 'buffer', 'float32', '0'), ('_workspace.mass_armature', 'buffer', 'float32', '0'), ('_workspace.root_com', 'buffer', 'float32', '0'), ('_workspace.cdof', 'buffer', 'float32', '0'), ('_workspace.crb', 'buffer', 'float32', '0'), ('_workspace.local_inertia', 'buffer', 'float32', '0'), ('_workspace.qvel', 'buffer', 'float32', '0'), ('_workspace.bias_velocity_words', 'buffer', 'float32', '0'), ('_workspace.bias', 'buffer', 'float32', '0'), ('_workspace.bias_low', 'buffer', 'float32', '0'), ('_workspace.cvel_low', 'buffer', 'float32', '0'), ('_workspace.cdof_dot_low', 'buffer', 'float32', '0'), ('_workspace.cacc_low', 'buffer', 'float32', '0'), ('_workspace.body_force_low', 'buffer', 'float32', '0'), ('_workspace.cvel', 'buffer', 'float32', '0'), ('_workspace.cdof_dot', 'buffer', 'float32', '0'), ('_workspace.cacc', 'buffer', 'float32', '0'), ('_workspace.body_force', 'buffer', 'float32', '0'), ('_workspace.mass_dims', 'tensor', 'int32', '0'), ('_workspace.pose_finite_dims', 'tensor', 'int32', '0'), ('_workspace.bias_derivative_dims_dense', 'tensor', 'int32', '0'), ('_workspace.bias_derivative_dims_sparse', 'tensor', 'int32', '0'), ('_workspace.mass_layout_dims', 'tensor', 'int32', '0'), ('_workspace.mass_matvec_dims', 'tensor', 'int32', '0'), ('_workspace.energy_velocity_dims', 'tensor', 'int32', '0'), ('_workspace.tendon_armature_dims', 'tensor', 'int32', '0'), ('_workspace.bias_dims', 'tensor', 'int32', '0'), ('_workspace.disableflags', 'tensor', 'int32', '0'), ('_workspace.mass', 'buffer', 'float32', '0'), ('_workspace.mass_blocks', 'buffer', 'float32', '0'), ('_workspace.bias_derivative_scratch', 'buffer', 'float32', '0'), ('_workspace.all_awake_lists.body_ids', 'numpy', 'int32', '0'), ('_workspace.all_awake_lists.parent_ids', 'numpy', 'int32', '0'), ('_workspace.all_awake_lists.dof_ids', 'numpy', 'int32', '0'), ('_workspace.all_awake_lists.body_mask', 'ones', 'int32', '1'), ('_workspace.all_awake_lists.body_count', 'full', 'int32', 'nb'), ('_workspace.all_awake_lists.parent_count', 'full', 'int32', 'nb - 1'), ('_workspace.all_awake_lists.dof_count', 'full', 'int32', 'nv'), ('_workspace.all_awake_lists.counts', 'numpy', 'int32', '0'), ('_workspace.all_awake_lists.list_dims', 'tensor', 'int32', '0'), ('_workspace.all_tree_awake', 'ones', 'int32', '1')):
            smooth_path = (root,) + tuple(smooth_field.split('.'))
            smooth_term = by_path.get(smooth_path)
            smooth_absent = smooth_field == '_workspace.mass' and smooth_blocks or (smooth_field == '_workspace.mass_blocks' and smooth_mass) or (smooth_field == '_workspace.bias_derivative_scratch' and smooth_none_column)
            if smooth_absent:
                if smooth_term is not None:
                    raise SourcePlanIncomplete('unselected original smooth source backing present')
                continue
            if smooth_term is None or smooth_term.dtype != smooth_dtype or type(smooth_term.elements) is not int or (smooth_term.elements < 1) or (smooth_term.payload_bytes != 4 * smooth_term.elements) or (smooth_term.role != 'constructor.nested.' + '.'.join(smooth_path)):
                raise SourcePlanIncomplete('original smooth workspace source owner/dtype differs')
            if smooth_factory == 'buffer' and smooth_term.shape != (smooth_term.elements,):
                raise SourcePlanIncomplete('original smooth buffer source shape differs')
            if smooth_factory in ('numpy', 'tensor'):
                smooth_chunks = smooth_term.payload_bytes + (1 << 31) - 1 >> 31
                smooth_list_bytes = smooth_term.payload_bytes if smooth_factory == 'tensor' else 0
                sites.append(StateBackendSite(smooth_term.role + '.original_workspace_upload', 'original_int32_list_CPU_tensor_to_MPS_dense_blit' if smooth_factory == 'tensor' else 'original_C_int32_numpy_alias_to_MPS_dense_blit', smooth_term.payload_bytes, 0, smooth_list_bytes, 0, 0, 0, smooth_chunks, 'COMMIT_AND_WAIT_requested'))
                continue
            if True:
                sites.append(StateBackendSite(smooth_term.role + '.original_initial_deterministic_fill', 'fresh_contiguous_initial_MAX_graph_fill' if smooth_dtype == 'int32' else 'fresh_contiguous_initial_NaN_graph_fill', smooth_term.payload_bytes, 0, 0, 0, 4, 0, 0, 'NONE'))
            if smooth_factory == 'buffer':
                sites.append(StateBackendSite(smooth_term.role + '.original_workspace_empty', 'fresh_contiguous_empty_already_owned', smooth_term.payload_bytes, 0, 0, 0, 0, 0, 0, 'NONE'))
            else:
                smooth_fill_value = {'0': 0, '1': 1, 'nb': smooth_nb, 'nb - 1': smooth_nb - 1, 'nv': smooth_nv}[smooth_fill_source]
                smooth_zero = smooth_fill_value == 0
                smooth_chunks = smooth_term.payload_bytes + (1 << 32) - 1 >> 32 if smooth_zero else 0
                sites.append(StateBackendSite(smooth_term.role + '.original_workspace_fixed_fill', 'fresh_contiguous_zero_fillBuffer' if smooth_zero else 'fresh_contiguous_int32_scalar_graph_fill', smooth_term.payload_bytes, 0, 0, 0, 0 if smooth_zero else 4, 0, smooth_chunks, 'NONE'))
        for smooth_zero_field in ('mass', 'mass_blocks', 'mass_armature', 'mass_low', 'root_com', 'mass_zero_blocks', 'cdof', 'crb', 'local_inertia', 'cvel', 'cdof_dot', 'cacc', 'body_force', 'bias', 'bias_low', 'cvel_low', 'cdof_dot_low', 'cacc_low', 'body_force_low'):
            smooth_path = (root, '_workspace', smooth_zero_field)
            smooth_term = by_path.get(smooth_path)
            if smooth_term is None and smooth_zero_field in ('mass', 'mass_blocks'):
                continue
            if smooth_term is None or smooth_term.dtype != 'float32' or smooth_term.shape != (smooth_term.elements,) or (smooth_term.payload_bytes != 4 * smooth_term.elements):
                raise SourcePlanIncomplete('original smooth queued zero source differs')
            smooth_chunks = smooth_term.payload_bytes + (1 << 32) - 1 >> 32
            sites.append(StateBackendSite(smooth_term.role + '.original_later_zero', 'existing_contiguous_zero_fillBuffer_no_new_backing', smooth_term.payload_bytes, 0, 0, 0, 0, 0, smooth_chunks, 'NONE'))
        smooth_cache_views = [v for v in smooth_source.views if v.path[:2] == (root, '_position_views')]
        smooth_cache_backings = {p for p in by_path if p[:2] == (root, '_position_buffers')}
        if not smooth_cache_views or {v.owner_path for v in smooth_cache_views} != smooth_cache_backings or len(smooth_cache_views) != len(smooth_cache_backings):
            raise SourcePlanIncomplete('original smooth cache source owner/view set differs')
        for smooth_view in smooth_cache_views:
            smooth_term = by_path.get(smooth_view.owner_path)
            smooth_view_words = 1
            for smooth_dim in smooth_view.shape:
                if type(smooth_dim) is not int or smooth_dim < 0:
                    raise SourcePlanIncomplete('original smooth cache source view extent differs')
                smooth_view_words *= smooth_dim
            smooth_dtype = 'int32' if smooth_view.path[-1] == 'pose_status' else 'float32'
            if smooth_term is None or smooth_view.path != (root, '_position_views', smooth_view.owner_path[-1]) or smooth_term.dtype != smooth_dtype or (smooth_view.dtype != smooth_dtype) or (smooth_term.shape != (max(smooth_view_words, 1),)) or (smooth_term.elements != max(smooth_view_words, 1)) or (smooth_view.storage_offset != 0) or (smooth_view.backing_bytes != smooth_term.payload_bytes) or (smooth_term.payload_bytes != 4 * smooth_term.elements) or (smooth_term.role != 'constructor.nested.' + '.'.join(smooth_view.owner_path)):
                raise SourcePlanIncomplete('original smooth cache source backing/view range differs')
            if True:
                sites.append(StateBackendSite(smooth_term.role + '.original_initial_deterministic_fill', 'fresh_contiguous_initial_MAX_graph_fill' if smooth_dtype == 'int32' else 'fresh_contiguous_initial_NaN_graph_fill', smooth_term.payload_bytes, 0, 0, 0, 4, 0, 0, 'NONE'))
            sites.append(StateBackendSite(smooth_term.role + '.original_position_cache_empty', 'fresh_contiguous_empty_with_bounded_source_views', smooth_term.payload_bytes, 0, 0, 0, 0, 0, 0, 'NONE'))
    for root, unit, kind in recipe.programs:
        if kind != 'MetalPassiveForces':
            continue
        for passive_field, passive_dtype in (('_qadr', 'int32'), ('_dadr', 'int32'), ('_type', 'int32'), ('_ref', 'float32'), ('_stiff', 'float32'), ('_spoly', 'float32'), ('_damp', 'float32'), ('_dpoly', 'float32'), ('_dims', 'int32'), ('_body_parentid', 'int32'), ('_body_jntadr', 'int32'), ('_body_jntnum', 'int32'), ('_jnt_bodyid', 'int32'), ('_body_mass', 'float32'), ('_body_gravcomp', 'float32'), ('_jnt_actgravcomp', 'int32'), ('_gravity', 'float32'), ('_projection_dims', 'int32'), ('_gravcomp_dims', 'int32')):
            passive_path = (root, passive_field)
            passive_term = by_path.get(passive_path)
            if passive_term is None or passive_term.dtype != passive_dtype or type(passive_term.elements) is not int or (passive_term.elements < 1) or (passive_term.shape != (passive_term.elements,)) or (passive_term.payload_bytes != 4 * passive_term.elements) or (passive_term.role != 'constructor.nested.' + '.'.join(passive_path)):
                raise SourcePlanIncomplete('original passive typed-copy upload source owner/layout differs')
            passive_chunks = passive_term.payload_bytes + (1 << 31) - 1 >> 31
            sites.append(StateBackendSite(passive_term.role + '.original_numpy_copy_upload', 'original_local_numpy_C_typed_copy_or_fallback_to_MPS_dense_blit', passive_term.payload_bytes, 0, 0, 0, 0, 0, passive_chunks, 'COMMIT_AND_WAIT_requested'))
    dense_core = [terms for name, terms in pieces if name == 'core']
    if len(dense_core) != 1 or not isinstance(dense_core[0], ConstructorCoreProgramTerms) or dense_core[0].profile != recipe.profile or (dense_core[0].device != direct[0].device):
        raise SourcePlanIncomplete('original Dense uploads require exact core source terms')
    for root, unit, kind in recipe.programs:
        if kind != 'MetalDenseSolve':
            continue
        if unit != 'smooth_solve.py':
            raise SourcePlanIncomplete('original Dense source unit differs')
        for dense_field, dense_words in (('_awake_dims', 3), ('_pair_dims', 4), ('_dims', 3)):
            dense_path = (root, dense_field)
            dense_term = by_path.get(dense_path)
            if dense_term is None or dense_term.dtype != 'int32' or dense_term.shape != (dense_words,) or (dense_term.elements != dense_words) or (dense_term.element_size != 4) or (dense_term.payload_bytes != 4 * dense_words) or (dense_term.role != 'constructor.program.' + '.'.join(dense_path)):
                raise SourcePlanIncomplete('original Dense list source owner/layout differs')
            dense_chunks = dense_term.payload_bytes + (1 << 31) - 1 >> 31
            sites.append(StateBackendSite(dense_term.role + '.original_int32_list_upload', 'original_int32_list_CPU_tensor_to_MPS_dense_blit', dense_term.payload_bytes, 0, dense_term.payload_bytes, 0, 0, 0, dense_chunks, 'COMMIT_AND_WAIT_requested'))
    for root, unit, kind in recipe.programs:
        if kind != 'MetalEulerIntegration':
            continue
        for euler_suffix, euler_words, euler_dtype in ((('_dims',), 5, 'int32'), (('_dt',), 3, 'float32'), (('_velocity_modes', 0), 1, 'int32'), (('_velocity_modes', 1), 1, 'int32'), (('_velocity_modes', 2), 1, 'int32'), (('_velocity_modes', 3), 1, 'int32')):
            euler_path = (root,) + euler_suffix
            euler_term = by_path.get(euler_path)
            if euler_term is None or euler_term.dtype != euler_dtype or euler_term.shape != (euler_words,) or (euler_term.elements != euler_words) or (euler_term.payload_bytes != 4 * euler_words) or (euler_term.role != 'constructor.program.' + '.'.join(map(str, euler_path))):
                raise SourcePlanIncomplete('original Euler list source owner/layout differs')
            sites.append(StateBackendSite(euler_term.role + '.original_typed_list_upload', 'original_typed_list_CPU_tensor_to_MPS_dense_blit', euler_term.payload_bytes, 0, euler_term.payload_bytes, 0, 0, 0, euler_term.payload_bytes + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested'))
        for euler_field, euler_operand in (('_candidate_words', '_zero_words'), ('_output_words', '_zero_words'), ('_output_qpos', '_candidate_qpos'), ('_output_qvel', '_candidate_qvel'), ('_output_time', '_candidate_time')):
            euler_path = (root, euler_field)
            euler_term, euler_source = (by_path.get(euler_path), by_path.get((root, euler_operand)))
            if euler_term is None or euler_source is None or euler_term.dtype != 'float32' or (euler_term.dtype != euler_source.dtype) or (euler_term.shape != euler_source.shape) or (euler_term.elements != euler_source.elements) or (euler_term.payload_bytes != euler_source.payload_bytes) or (euler_term.payload_bytes != 4 * euler_term.elements) or (euler_term.role != 'constructor.program.' + '.'.join(euler_path)):
                raise SourcePlanIncomplete('original Euler preserve-format source owner/layout differs')
            sites.append(StateBackendSite(euler_term.role + '.original_empty_like', 'native_empty_strided_zero_size_then_resize_no_final_deterministic_fill', euler_term.payload_bytes, 0, 0, 0, 0, 0, 0, 'NONE'))
    for root, unit, kind in recipe.programs:
        if kind != 'MetalEulerIntegration':
            continue
        for euler_field, euler_input in (('_joint_type', 'jnt_type'), ('_joint_qposadr', 'jnt_qposadr'), ('_joint_dofadr', 'jnt_dofadr'), ('_body_jntadr', 'body_jntadr'), ('_body_jntnum', 'body_jntnum')):
            euler_path = (root, euler_field)
            euler_value = getattr(descriptor, euler_input)
            euler_words = int(euler_value.size)
            euler_term = by_path.get(euler_path)
            if euler_value.ndim != 1 or euler_term is None or euler_term.shape != (max(euler_words, 1),) or (euler_term.dtype != 'int32') or (euler_term.elements != max(euler_words, 1)) or (euler_term.payload_bytes != 4 * max(euler_words, 1)) or (euler_term.role != 'constructor.program.' + '.'.join(euler_path)):
                raise SourcePlanIncomplete('original Euler device-array source owner/layout differs')
            if euler_words:
                sites.append(StateBackendSite(euler_term.role + '.original_numpy_int32_upload', 'original_1D_numpy_int32_copy_to_MPS_dense_blit', euler_term.payload_bytes, 0, 0, 0, 0, 0, euler_term.payload_bytes + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested'))
            else:
                if True:
                    sites.append(StateBackendSite(euler_term.role + '.original_initial_deterministic_fill', 'fresh_contiguous_initial_MAX_graph_fill', euler_term.payload_bytes, 0, 0, 0, 4, 0, 0, 'NONE'))
                sites.append(StateBackendSite(euler_term.role + '.original_empty_array_zero', 'fresh_int32_zero_placeholder_fillBuffer', euler_term.payload_bytes, 0, 0, 0, 0, 0, 1, 'NONE'))
    for root, unit, kind in recipe.programs:
        if kind != 'DeviceHistory':
            continue
        history_meta = by_path.get((root, '_meta'))
        history_parameters = by_path.get((root, '_parameters'))
        if history_meta is None or history_parameters is None or history_meta.elements != history_parameters.elements or history_meta.elements % 6:
            raise SourcePlanIncomplete('original history packed source count differs')
        for history_field, history_dtype in (('_meta', 'int32'), ('_parameters', 'float32')):
            history_path = (root, history_field)
            history_term = by_path[history_path]
            if type(history_term.elements) is not int or history_term.elements < 0 or history_term.dtype != history_dtype or (history_term.shape != (history_term.elements,)) or (history_term.payload_bytes != 4 * history_term.elements) or (history_term.role != 'constructor.program.' + '.'.join(history_path)):
                raise SourcePlanIncomplete('original history typed NumPy source layout/owner differs')
            history_chunks = history_term.payload_bytes + (1 << 31) - 1 >> 31
            sites.append(StateBackendSite(history_term.role + '.original_inferred_numpy_upload', 'original_flat_C_typed_numpy_alias_to_MPS_dense_blit' if history_term.elements else 'empty_no_blit_or_wait', history_term.payload_bytes, 0, 0, 0, 0, 0, history_chunks, 'COMMIT_AND_WAIT_requested' if history_term.elements else 'NONE'))
        history_dims = by_path.get((root, '_dims'))
        if history_dims is None or history_dims.shape != (5,) or history_dims.dtype != 'int32' or (history_dims.elements != 5) or (history_dims.payload_bytes != 4 * 5) or (history_dims.role != 'constructor.program.' + root + '._dims'):
            raise SourcePlanIncomplete('original history dims source layout/owner differs')
        sites.append(StateBackendSite(history_dims.role + '.original_int32_list_upload', 'original_int32_list_CPU_tensor_to_MPS_dense_blit', history_dims.payload_bytes, 0, history_dims.payload_bytes, 0, 0, 0, history_dims.payload_bytes + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested'))
    for root, unit, kind in recipe.programs:
        if kind != 'MetalCoupledConstraints':
            continue
        coupled_parts = [terms for name, terms in pieces if name == 'coupled']
        if len(coupled_parts) != 1 or not isinstance(coupled_parts[0], ConstructorCoupledTerms):
            raise SourcePlanIncomplete('original initial coupled source component differs')
        resource_dims = by_path.get((root, '_constants', 'sdf_resource_dims'))
        if resource_dims is None or resource_dims.shape != (2,) or resource_dims.dtype != 'int32' or (resource_dims.elements != 2) or (resource_dims.element_size != 4) or (resource_dims.payload_bytes != 8) or (resource_dims.role != 'constructor.coupled.' + root + '._constants.sdf_resource_dims'):
            raise SourcePlanIncomplete('original SDF resource sidecar source slot differs')
        for resource_field, resource_dtype in (('mesh_hull', 'float32'), ('mesh_hull_info', 'int32')):
            resource_operand = by_path.get((root, '_constants', resource_field))
            if resource_operand is None or resource_operand.dtype != resource_dtype or resource_operand.element_size != 4 or (resource_operand.elements < 0) or (resource_operand.elements >= 1 << 31) or (resource_operand.payload_bytes != 4 * resource_operand.elements):
                raise SourcePlanIncomplete('original SDF resource operand/int32 extent differs')
        sites.append(StateBackendSite(resource_dims.role + '.original_typed_list_upload', 'original_int32_list_CPU_tensor_to_MPS_dense_blit', resource_dims.payload_bytes, 0, resource_dims.payload_bytes, 0, 0, 0, 1, 'COMMIT_AND_WAIT_requested'))
        initial_rows = dict(coupled_parts[0].source_metadata).get('initial_numpy_uploads')
        if type(initial_rows) is not tuple or len({row[0] for row in initial_rows}) != len(initial_rows):
            raise SourcePlanIncomplete('original initial coupled source layout missing')
        for field, shape, dtype in initial_rows:
            path = (root, '_constants', field)
            term = by_path.get(path)
            width = {'float32': 4, 'int32': 4, 'uint8': 1}[dtype]
            if term is None or term.shape != shape or term.dtype != dtype or (term.elements != shape[0]) or (term.element_size != width) or (term.payload_bytes != width * shape[0]) or (term.role != 'constructor.coupled.' + '.'.join(path)):
                raise SourcePlanIncomplete('original initial coupled source upload slot differs: ' + field)
            size = term.payload_bytes
            sites.append(StateBackendSite(term.role + '.original_initial_numpy_upload', 'original_C_numpy_copy_alias_to_MPS_dense_blit' if size else 'empty_no_blit_or_wait', size, 0, 0, 0, 0, 0, size + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested' if size else 'NONE'))
    for root, unit, kind in recipe.programs:
        if kind != 'MetalCoupledConstraints':
            continue
        header_parts = [terms for name, terms in pieces if name == 'coupled']
        if len(header_parts) != 1 or not isinstance(header_parts[0], ConstructorCoupledTerms):
            raise SourcePlanIncomplete('original coupled header source component differs')
        header_terms = header_parts[0]
        header_metadata = dict(header_terms.source_metadata)
        header_batch = _count('original header batch', header_metadata['constructor_batch'], 1)
        component_header = header_metadata['component_header_replacement']
        if type(component_header) is not bool:
            raise SourcePlanIncomplete('original component header source selection differs')
        pending_headers = {term.role: term for term in header_terms.pending_temporaries}

        def header_slot(field, words, label=None, dtype='int32'):
            path = (root,) + tuple(field.split('.'))
            role = 'constructor.coupled.pending.' + label if label else 'constructor.coupled.' + '.'.join(path)
            term = pending_headers.get(role) if label else by_path.get(path)
            if term is None or term.role != role or term.path != (() if label else path) or (term.dtype != dtype) or (term.shape != (words,)) or (term.elements != words) or (term.element_size != 4) or (term.payload_bytes != 4 * words):
                raise SourcePlanIncomplete('original coupled header source slot differs: ' + role)
            return term
        packed_owner = by_path.get((root, '_constants', 'pair_contact_offsets_dims'))
        solver_owner = by_path.get((root, '_constants', 'solver_dims'))
        if packed_owner is None or solver_owner is None or len(packed_owner.shape) != 1 or (len(solver_owner.shape) != 1):
            raise SourcePlanIncomplete('original complete prepared header owner missing')
        packed_words, solver_words = (packed_owner.elements, solver_owner.elements)
        pair_mask, solver_mask = (packed_words - header_batch, solver_words - header_batch)
        if min(pair_mask, solver_mask) <= 0 or max(packed_words, solver_words, 6 + header_batch) > (1 << 31) - 1:
            raise SourcePlanIncomplete('original prepared header source address exceeds int32')
        for field, words, label in (('_constants.c_dims', 10, 'initial_unpacked_c_dims'), ('_constants.body_dims', 6 + header_batch, 'initial_before_prepared_header.body_dims'), ('_pair_contact_status_dims', 2 + header_batch, 'initial_before_prepared_header._pair_contact_status_dims')):
            term = header_slot(field, words, label)
            sites.append(StateBackendSite(term.role + '.original_typed_list_upload', 'original_int32_list_CPU_tensor_to_MPS_dense_blit', term.payload_bytes, 0, term.payload_bytes, 0, 0, 0, term.payload_bytes + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested'))
        parameter_term = header_slot('_constants.solver_params', 7, dtype='float32')
        sites.append(StateBackendSite(parameter_term.role + '.original_float32_numpy_parameter_upload', 'original_float32_NumPy_alias_to_MPS_dense_blit', parameter_term.payload_bytes, 0, 0, 0, 0, 0, 1, 'COMMIT_AND_WAIT_requested'))
        numpy_headers = [header_slot('_constants.solver_dims', solver_words, 'initial_before_prepared_header.solver_dims'), header_slot('_constants.pair_contact_offsets_dims', packed_words, 'initial_before_prepared_header.pair_contact_offsets_dims')]
        if component_header:
            numpy_headers.append(header_slot('_constants.solver_dims', solver_words))
            component_layout = by_path.get((root, '_component_operator_layout_device'))
            if component_layout is None or component_layout.dtype != 'int32' or len(component_layout.shape) != 1 or (component_layout.elements != component_layout.shape[0]) or (component_layout.payload_bytes != 4 * component_layout.elements):
                raise SourcePlanIncomplete('original component layout NumPy upload differs')
            numpy_headers.append(component_layout)
        for term in numpy_headers:
            size = term.payload_bytes
            sites.append(StateBackendSite(term.role + '.original_header_numpy_copy_upload', 'original_int32_C_numpy_copy_to_MPS_dense_blit' if size else 'empty_no_blit_or_wait', size, 0, 0, 0, 0, 0, size + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested' if size else 'NONE'))
        fresh_headers = [header_slot('_pair_contact_jclear_dims', 4 + header_batch, 'initial_before_prepared_header._pair_contact_jclear_dims'), header_slot('_position_refresh_copy_dims', 6 + header_batch, 'initial_before_prepared_header._position_refresh_copy_dims'), header_slot('_constants.pair_contact_offsets_dims', packed_words), header_slot('_constants.solver_dims', solver_words, 'prepared_component_solver_dims' if component_header else None), header_slot('_constants.body_dims', 6 + header_batch), header_slot('_pair_contact_jclear_dims', 4 + header_batch), header_slot('_position_refresh_copy_dims', 6 + header_batch)]
        for term in fresh_headers:
            if True:
                sites.append(StateBackendSite(term.role + '.original_header_deterministic_initial_fill', 'fresh_contiguous_initial_MAX_graph_fill', term.payload_bytes, 0, 0, 0, 4, 0, 0, 'NONE'))
            sites.append(StateBackendSite(term.role + '.original_header_empty', 'fresh_contiguous_empty_result_already_owned', term.payload_bytes, 0, 0, 0, 0, 0, 0, 'NONE'))
        clone_term = header_slot('_pair_contact_status_dims', 2 + header_batch)
        sites.append(StateBackendSite(clone_term.role + '.original_header_status_clone', 'native_empty_strided_zero_size_resize_then_same_dtype_MPS_copy_no_final_deterministic_fill', clone_term.payload_bytes, 0, 0, 0, 0, 0, clone_term.payload_bytes + (1 << 31) - 1 >> 31, 'NONE'))
        for field, prefix_words in (('pair_contact_offsets_dims', pair_mask), ('solver_dims', solver_mask), ('body_dims', 6)):
            prepared_role = 'constructor.coupled.pending.prepared_component_solver_dims' if component_header and field == 'solver_dims' else 'constructor.coupled.' + root + '._constants.' + field
            for section, words in (('prefix', prefix_words), ('mask_suffix', header_batch)):
                sites.append(StateBackendSite(prepared_role + '.original_header_' + section + '_copy', 'original_same_dtype_contiguous_MPS_header_slice_copy', 4 * words, 0, 0, 0, 0, 0, 4 * words + (1 << 31) - 1 >> 31, 'NONE'))
        for field, index_name, value in (('pair_contact_offsets_dims', 'batch_index_3', header_batch), ('pair_contact_offsets_dims', 'marker_index', pair_mask), ('solver_dims', 'batch_index_5', header_batch), ('body_dims', 'zero_index_3', 0), ('body_dims', 'batch_index_4', header_batch)):
            scalar_site = 'constructor.coupled.' + root + '.prepared_header.' + field + '.' + index_name
            if True:
                sites.append(StateBackendSite(scalar_site + '.original_scalar_deterministic_initial_fill', 'fresh_scalar_int32_initial_MAX_graph_fill', 4, 0, 0, 0, 4, 0, 0, 'NONE'))
            sites.append(StateBackendSite(scalar_site + '.original_device_scalar', 'original_int32_scalar_tensor_fillBuffer' if value == 0 else 'original_int32_scalar_tensor_graph_fill', 4, 0, 0, 4, 0 if value == 0 else 4, 0, 1 if value == 0 else 0, 'NONE'))
            sites.append(StateBackendSite(scalar_site + '.original_scalar_store', 'original_basic_index_same_shape_MPS_copy', 4, 0, 0, 0, 0, 0, 1, 'NONE'))
    import math
    for root, unit, kind in recipe.programs:
        if kind != 'MetalCoupledConstraints':
            continue
        workspace_parts = [terms for name, terms in pieces if name == 'coupled']
        if len(workspace_parts) != 1 or not isinstance(workspace_parts[0], ConstructorCoupledTerms):
            raise SourcePlanIncomplete('original coupled workspace source component differs')
        workspace_metadata = dict(workspace_parts[0].source_metadata)
        workspace_rows = workspace_metadata.get('workspace_factory_rows')
        if type(workspace_rows) is not tuple or len({row[0] for row in workspace_rows}) != len(workspace_rows):
            raise SourcePlanIncomplete('original coupled workspace source factories missing')
        for field, shape, dtype, factory, value, operand in workspace_rows:
            path = (root,) + tuple(field.split('.'))
            term = by_path.get(path)
            if term is None or term.shape != shape or term.dtype != dtype or (dtype not in ('float32', 'int32')) or (term.element_size != 4) or (term.elements != math.prod(shape)) or (term.payload_bytes != 4 * math.prod(shape)) or (term.role != 'constructor.coupled.' + '.'.join(path)):
                raise SourcePlanIncomplete('original coupled workspace source slot differs: ' + field)
            size = term.payload_bytes
            if factory == 'numpy_upload':
                sites.append(StateBackendSite(term.role + '.original_workspace_numpy_upload', 'original_typed_C_NumPy_to_MPS_contiguous_upload' if size else 'empty_no_blit_or_wait', size, 0, 0, 0, 0, 0, size + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested' if size else 'NONE'))
                continue
            if factory == 'typed_list':
                if dtype != 'int32':
                    raise SourcePlanIncomplete('original helper typed list dtype differs')
                sites.append(StateBackendSite(term.role + '.original_workspace_list_upload', 'original_int32_list_CPU_tensor_to_MPS_dense_blit', size, 0, size, 0, 0, 0, size + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested' if size else 'NONE'))
                continue
            if factory == 'clone':
                original = by_path.get((root,) + tuple(operand.split('.')))
                if original is None or term.shape != original.shape or term.dtype != original.dtype or (term.elements != original.elements) or (term.payload_bytes != original.payload_bytes):
                    raise SourcePlanIncomplete('original workspace clone source owner differs')
                sites.append(StateBackendSite(term.role + '.original_workspace_clone', 'native_empty_strided_zero_size_resize_then_same_dtype_MPS_copy_no_final_deterministic_fill', size, 0, 0, 0, 0, 0, size + (1 << 31) - 1 >> 31, 'NONE'))
                continue
            if factory not in ('zeros', 'ones', 'full'):
                raise SourcePlanIncomplete('original workspace factory remains unbound')
            if term.elements:
                sites.append(StateBackendSite(term.role + '.original_workspace_deterministic_initial_fill', 'fresh_contiguous_initial_NaN_or_MAX_graph_fill', size, 0, 0, 0, 4, 0, 0, 'NONE'))
            if not term.elements:
                route, scalar, chunks = ('empty_no_source_payload', 0, 0)
            elif value == 0:
                route, scalar, chunks = ('original_contiguous_zero_fillBuffer', 0, size + (1 << 32) - 1 >> 32)
            else:
                route, scalar, chunks = ('original_contiguous_real_graph_fill', 4, 0)
            sites.append(StateBackendSite(term.role + '.original_workspace_' + factory, route, size, 0, 0, 0, scalar, 0, chunks, 'NONE'))
        workspace_batch = _count('original workspace batch', workspace_metadata['constructor_batch'], 1)
        for field, index, value in (('c_dims', 3, workspace_batch), ('solver_dims', 5, workspace_batch), ('body_dims', 3, 0), ('body_dims', 4, workspace_batch)):
            epoch = 'prepared_component_pending' if field == 'solver_dims' and workspace_metadata['component_header_replacement'] else 'prepared'
            scalar_site = 'constructor.coupled.' + root + '.workspace_final_header.' + epoch + '.' + field + '.' + str(index)
            if True:
                sites.append(StateBackendSite(scalar_site + '.original_scalar_deterministic_initial_fill', 'fresh_scalar_int32_initial_MAX_graph_fill', 4, 0, 0, 0, 4, 0, 0, 'NONE'))
            sites.append(StateBackendSite(scalar_site + '.original_device_scalar', 'original_int32_scalar_tensor_fillBuffer' if value == 0 else 'original_int32_scalar_tensor_graph_fill', 4, 0, 0, 4, 0 if value == 0 else 4, 0, 1 if value == 0 else 0, 'NONE'))
            sites.append(StateBackendSite(scalar_site + '.original_scalar_store', 'original_basic_index_same_shape_MPS_copy', 4, 0, 0, 0, 0, 0, 1, 'NONE'))
    for root, unit, kind in recipe.programs:
        if kind != 'MetalCoupledConstraints':
            continue
        coupled_source = [terms for name, terms in pieces if name == 'coupled']
        if len(coupled_source) != 1 or not isinstance(coupled_source[0], ConstructorCoupledTerms) or coupled_source[0].profile != recipe.profile or (coupled_source[0].device != direct[0].device):
            raise SourcePlanIncomplete('original pending coupled upload requires exact source component')
        offset_role = 'constructor.coupled.pending.' + 'initial_unpacked_pair_contact_offset'
        offset_terms = [t for t in coupled_source[0].pending_temporaries if t.role == offset_role]
        offset_views = [v for v in coupled_source[0].views if v.path == (root, '_constants', 'pair_contact_offset')]
        if len(offset_terms) != 1 or len(offset_views) != 1:
            raise SourcePlanIncomplete('original pending offset source role/view differs')
        offset_term, offset_view = (offset_terms[0], offset_views[0])
        offset_owner = by_path.get(offset_view.owner_path)
        if offset_term.path != () or offset_term.dtype != 'int32' or offset_term.element_size != 4 or (len(offset_term.shape) != 1) or (offset_term.elements < 1) or (offset_term.shape != (offset_term.elements,)) or (offset_term.payload_bytes != 4 * offset_term.elements) or (offset_view.shape != offset_term.shape) or (offset_view.dtype != 'int32') or (offset_view.storage_offset != 10) or (offset_owner is None) or (offset_owner.path != (root, '_constants', 'pair_contact_offsets_dims')) or (offset_owner.dtype != 'int32') or (offset_view.backing_bytes != offset_owner.payload_bytes) or (4 * (offset_view.storage_offset + offset_term.elements) > offset_owner.payload_bytes):
            raise SourcePlanIncomplete('original pending offset source dtype/shape/packed owner differs')
        sites.append(StateBackendSite(offset_role + '.original_numpy_int32_upload', 'original_int32_C_numpy_copy_to_MPS_dense_blit', offset_term.payload_bytes, 0, 0, 0, 0, 0, offset_term.payload_bytes + (1 << 31) - 1 >> 31, 'COMMIT_AND_WAIT_requested'))
    return StateBackendTerms('5811a8d7da873dd699ff6687092c225caffcf1bb', tuple(sites), deterministic, ('Opaque SDK/pool/buffer/process resource footprint UNKNOWN, separately attributed', 'Scalar source payload extent is not allocation/page/pool footprint or completed queue ownership'), ('remaining constructor uploads/like/index/scalar/backend argument/address/error/queue source terms and deterministic/profiler routes remain OPEN', 'source scalar payload rows still require complete operation bound/custody; no request or Python return is completion'))

def freeze_original013_lifecycle_capture(sim, plugins, storage_plan, plugin_bindings, *, omitted_root_fields=()):
    """Freeze ONLY the existing original lifecycle selector's observation.

    The complete source factory must supply its expected post-prefix frame
    before admission. This observation supplies no allocation bound or plan.
    References retain exact owners per operation; signature data are primitive
    immutable tuples. No Tensor value/equality/clone or plugin callback runs.
    Metadata/reference lifetime and the restore prefix still require full plans.
    """
    primitive = node_index = None
    try:
        import inspect
        import types
        import weakref
        if type(plugins) is not tuple or type(plugin_bindings) is not tuple or len(plugins) != len(plugin_bindings):
            raise SourcePlanIncomplete('lifecycle plugin selection is not the exact source tuple')
        saved, stats = storage_plan
        required = {'tensor_objects', 'mps_clone_bytes', 'HOST_array_bytes', 'nonMPS_Tensor_clone_bytes'}
        if type(saved) is not list or type(stats) is not dict or set(stats) != required:
            raise SourcePlanIncomplete('lifecycle selector observation schema changed')
        refs, ref_ids, nodes, node_ids = ([], {}, [], {})
        if type(omitted_root_fields) is not tuple or any((type(name) is not str for name in omitted_root_fields)) or len(set(omitted_root_fields)) != len(omitted_root_fields):
            raise SourcePlanIncomplete('invalid declared lifecycle root normalization')
        omitted = frozenset(omitted_root_fields)
        selected_counts = dict(mps_clone_bytes=0, HOST_array_bytes=0, nonMPS_Tensor_clone_bytes=0)
        selected_tensor_order = []

        def ref(value):
            key = id(value)
            if key not in ref_ids:
                ref_ids[key] = len(refs)
                refs.append(value)
            return ref_ids[key]

        def primitive(value):
            if type(value) in (str, int, bool, type(None)):
                return value
            if type(value) is tuple:
                return tuple((primitive(v) for v in value))
            raise SourcePlanIncomplete('nonprimitive lifecycle source signature')

        def node_index(node):
            if type(node) is not tuple or len(node) != 3:
                raise SourcePlanIncomplete('lifecycle storage node schema changed')
            key = id(node)
            if key in node_ids:
                return node_ids[key]
            index = len(nodes)
            node_ids[key] = index
            nodes.append(None)
            tag, owner, children = node
            if type(tag) is not str:
                raise SourcePlanIncomplete('lifecycle node tag is not source text')
            owner_ref = ref(owner)
            if tag == 'tensor':
                storage = owner.untyped_storage()
                metadata = (str(owner.dtype), str(owner.device), str(owner.layout), tuple((int(v) for v in owner.shape)), tuple((int(v) for v in owner.stride())), int(owner.storage_offset()), int(storage.nbytes()), int(storage._cdata))
                if children is not None:
                    raise SourcePlanIncomplete('capture frame must precede actual clones')
                selected_tensor_order.append(owner_ref)
                amount = int(owner.numel()) * int(owner.element_size())
                selected_counts['mps_clone_bytes' if owner.device.type == 'mps' else 'nonMPS_Tensor_clone_bytes'] += amount
                row = (tag, owner_ref, metadata)
            elif tag == 'array':
                if children is not None:
                    raise SourcePlanIncomplete('capture frame must precede actual HOST copies')
                metadata = (str(owner.dtype), tuple((int(v) for v in owner.shape)), tuple((int(v) for v in owner.strides)), int(owner.nbytes), bool(owner.flags.writeable), int(owner.__array_interface__['data'][0]))
                selected_counts['HOST_array_bytes'] += int(owner.nbytes)
                row = (tag, owner_ref, metadata)
            elif tag in ('dict', 'record'):
                if type(children) is not dict:
                    raise SourcePlanIncomplete('lifecycle mapping node changed')
                row = (tag, owner_ref, tuple(((ref(k), node_index(v)) for k, v in children.items())))
            elif tag == 'sequence':
                if type(children) is not list:
                    raise SourcePlanIncomplete('lifecycle sequence node changed')
                row = (tag, owner_ref, tuple((node_index(v) for v in children)))
            elif tag == 'leaf':
                if children is not None:
                    raise SourcePlanIncomplete('lifecycle leaf node changed')
                row = (tag, owner_ref)
            else:
                raise SourcePlanIncomplete('unknown lifecycle source node')
            nodes[index] = row
            return index
        programs = []
        for program, attributes, storage in saved:
            if type(attributes) is not dict or type(storage) is not dict:
                raise SourcePlanIncomplete('lifecycle program observation changed')
            programs.append((ref(program), tuple(((ref(k), ref(v)) for k, v in attributes.items() if not (program is sim and k in omitted))), tuple(((ref(k), node_index(v)) for k, v in storage.items() if not (program is sim and k in omitted)))))
        if not programs or refs[programs[0][0]] is not sim:
            raise SourcePlanIncomplete('lifecycle selection has a foreign root')
        names = ('mps_clone_bytes', 'HOST_array_bytes', 'nonMPS_Tensor_clone_bytes')
        if any((type(stats[name]) is not int or stats[name] < 0 for name in names)):
            raise SourcePlanIncomplete('invalid lifecycle source extent')
        counts = tuple(((name, selected_counts[name]) for name in names))
        tensor_order = tuple(selected_tensor_order)
        if not omitted and (any((selected_counts[name] != stats[name] for name in names)) or len(tensor_order) != len(stats['tensor_objects']) or any((refs[index] is not value for index, value in zip(tensor_order, stats['tensor_objects'])))):
            raise SourcePlanIncomplete('actual lifecycle selector/count sequence differs')
        methods = []
        for plugin, binding in zip(plugins, plugin_bindings):
            if type(binding) is not dict or type(binding.get('owner_ref')) is not weakref.ReferenceType or binding['owner_ref']() is not plugin:
                raise SourcePlanIncomplete('lifecycle plugin binding has a foreign owner')
            identities = []
            for name in ('snapshot', 'device_snapshot', 'device_snapshot_bytes'):
                method = inspect.getattr_static(plugin, name, None)
                identities.append((name, ref(method), ref(method.__code__) if type(method) is types.FunctionType else ref(None), ref(method.__defaults__) if type(method) is types.FunctionType else ref(None), ref(method.__kwdefaults__) if type(method) is types.FunctionType else ref(None)))
            observed = tuple(((str(k), primitive(v)) for k, v in binding.items() if k != 'owner_ref'))
            methods.append((ref(plugin), tuple(identities), observed))
        signature = (tuple(programs), tuple(nodes), counts, tensor_order, tuple(methods), omitted_root_fields)
        return ('original013-lifecycle-capture-v3', tuple(refs), signature)
    finally:
        primitive = None
        node_index = None

def match_original013_lifecycle_capture(expected, actual):
    """Use identity for references; never delegate equality to a Tensor."""
    for frame in (expected, actual):
        if type(frame) is not tuple or len(frame) != 3 or type(frame[0]) is not str or (frame[0] != 'original013-lifecycle-capture-v3') or (type(frame[1]) is not tuple) or (type(frame[2]) is not tuple):
            raise SourcePlanIncomplete('exact pre-admission lifecycle source frame missing')

    def immutable_signature(value):
        if type(value) is tuple:
            return all((immutable_signature(item) for item in value))
        return type(value) in (str, int, bool, type(None))
    if not immutable_signature(expected[2]) or not immutable_signature(actual[2]):
        raise SourcePlanIncomplete('lifecycle frame signature is not immutable primitive data')
    return len(expected[1]) == len(actual[1]) and all((left is right for left, right in zip(expected[1], actual[1]))) and (expected[2] == actual[2])

def original013_restore_energy_births(terms):
    """Source declarations for the original lazy energy helper, not admission."""
    if not isinstance(terms, ConstructorEnergyTerms) or not dict(terms.source_metadata).get('enabled'):
        raise SourcePlanIncomplete('materialized original energy source layout required')
    rows = tuple((('tensor', t.path[0], t.role, t.shape, t.dtype, terms.device, t.payload_bytes) for t in terms.residents))
    return rows + (('literal', '_energy_flex_row_count', dict(terms.source_metadata)['flex_rows']),)

def validate_original013_lifecycle_births(scope, sim, *, pending_energy=None):
    """Bind declared energy outputs to exact actually owned creation slots.

    No expected owner is invented from the current root. The prior plan must
    reserve source roles/metadata, and the original created callback must have
    recorded each exact object/backing as fresh. Original roots are separately
    compared with the complete pre-admission lifecycle before-image. Pending
    newborns are not root rollback copies before publication. Full plans must
    additionally reserve their source inputs and all old/new/prefix lifetimes.
    """
    import torch
    from mujoco_metal.operation_ownership import TorchBackingAdapter
    births = scope._plan.lifecycle_births
    if type(births) is not tuple or (births and scope.name != 'restore'):
        raise SourcePlanIncomplete('lifecycle births require original restore source selection')
    if not births:
        if pending_energy is not None:
            raise SourcePlanIncomplete('unexpected original pending energy outputs')
        return ()
    if type(pending_energy) is not dict or set(pending_energy) != {row[1] for row in births}:
        raise SourcePlanIncomplete('declared pending energy output container differs from original source')
    fields = []
    for row in births:
        kind, name = row[:2]
        value = pending_energy[name]
        if kind == 'tensor':
            _, _, role, shape, dtype, device, size = row
            born = scope.created_object(role)
            indices = [i for i, (r, n) in enumerate(scope._plan.creations) if r == role and i in scope._used]
            if len(indices) != 1 or scope._created_fresh.get(indices[0]) is not True:
                raise SourcePlanIncomplete('declared fresh lifecycle output reuses an earlier backing')
            if value is not born or not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or (str(value.dtype) != 'torch.' + dtype) or (value.device.type != device) or (TorchBackingAdapter.canonical_device(value.device) != scope._ledger._device) or (value.storage_offset() != 0) or (not value.is_contiguous()) or (value.untyped_storage().nbytes() != size):
                raise SourcePlanIncomplete('declared lifecycle output identity/metadata differs from source birth')
        elif kind == 'literal':
            if type(value) is not int or value != row[2]:
                raise SourcePlanIncomplete('declared lifecycle literal differs from source layout')
        else:
            raise SourcePlanIncomplete('unknown lifecycle source birth kind')
        fields.append(name)
    return tuple(fields)

@dataclass(frozen=True)
class QueryCaptureSourceTerms:
    """Unactivated source component, never an admissible OperationPlan."""
    clone_rows: tuple
    mps_clone_bytes: int
    copy_operand_upper_bytes: int
    HOST_array_bytes: int
    recompute_terms: object
    output_rows: tuple
    output_copy_operand_upper_bytes: int
    unresolved: tuple

@dataclass(frozen=True)
class QueryRecomputeSourceTerms:
    """Unactivated original child source recipe, never an OperationPlan."""
    parent_edge: str
    creation_rows: tuple
    data_terms: tuple
    control_terms: tuple
    source_volume_upper_bytes: int
    unresolved: tuple


"""Candidate pure source accounting; no device factory or native route."""

def compile_constructor_static_geometry_sensor_backend_terms(model, recipe, pieces, backends):
    import math
    import mujoco
    from mujoco_metal.operation_source_plans import (
        ConstructorProgramRecipe, SourcePlanIncomplete, StateBackendSite,
        StateBackendTerms, compile_constructor_sensor_terms)
    from mujoco_metal.capacity import CapacityLimits
    if not isinstance(recipe, ConstructorProgramRecipe):
        raise SourcePlanIncomplete('static geometry sensor recipe type differs')
    allowed = {int(mujoco.mjtSensor.mjSENS_GEOMDIST),
               int(mujoco.mjtSensor.mjSENS_GEOMNORMAL),
               int(mujoco.mjtSensor.mjSENS_GEOMFROMTO)}
    if not model.nsensor or any(int(v) not in allowed for v in model.sensor_type):
        raise SourcePlanIncomplete('static geometry sensor source class differs')
    parts = dict(pieces)
    if len(parts) != len(pieces) or 'sensors' not in parts or 'direct' not in parts:
        raise SourcePlanIncomplete('static geometry sensor source parts differ')
    # This metadata compiler never runs a child constructor or adopts an
    # observed backing. Recompute its complete original HOST-derived schema.
    expected = compile_constructor_sensor_terms(model, recipe=recipe, limits=CapacityLimits())
    sensor = parts['sensors']
    if sensor != expected or sensor.device != 'mps':
        raise SourcePlanIncomplete('static geometry sensor creation/alias schema differs')
    if type(backends) is not tuple or len(backends) != 2 or any(
            not isinstance(b, StateBackendTerms) or
            b.torch_source_commit != '5811a8d7da873dd699ff6687092c225caffcf1bb'
            for b in backends):
        raise SourcePlanIncomplete('static geometry sensor pinned backend differs')
    deterministic = backends[0].deterministic_empty_fill_selected
    if any(b.deterministic_empty_fill_selected != deterministic for b in backends):
        raise SourcePlanIncomplete('static geometry sensor deterministic source differs')
    if deterministic:
        raise SourcePlanIncomplete('static geometry sensor deterministic upload backend remains OPEN')
    old_sites = tuple(s for b in backends for s in b.sites)
    sites = []
    zero_fields = {
        '_s_subtree_runtime', '_s_dummy', '_s_state_out_pair',
        '_rne_cacc_pair', '_rne_scom', '_rne_com_scratch', '_rne_qacc_low_zero',
        '_sp_hull_info', '_geometry_queries.results', '_geometry_queries.zeros',
        '_geometry_queries._terrain_map', '_geometry_queries._terrain_status',
        '_geometry_queries._terrain_matrices', '_geometry_queries._sdf_stage_dims',
        *('_geometry_queries._sdf_workspace.' + n for n in (
            'contact_pair_count', 'contact_pair_records', 'contact_pair_scratch',
            'contact_sdf_seed_records', 'contact_sdf_seed_valid',
            'contact_sdf_seed_state', 'contact_sdf_seed_ctrl'))}
    numpy_fields = {
        *('_meta.' + n for n in (
            'sensor_type','sensor_datatype','sensor_needstage','sensor_objtype',
            'sensor_objid','sensor_reftype','sensor_refid','sensor_dim','sensor_adr',
            'sensor_cutoff','jnt_type','jnt_qposadr','jnt_dofadr','body_iquat',
            'body_rootid','geom_bodyid','geom_pos','geom_quat','site_bodyid',
            'site_pos','site_quat')),
        '_s_meta','_s_jnt_meta','_s_jnt_lim','_s_ten_lim','_s_massub',
        '_s_body_tree','_s_site_geom','_s_econst','_s_ten_fix_lmap',
        '_s_ten_fix_mmap','_s_act_stat_lmap','_s_act_stat_mmap',
        *('_rne_' + n for n in ('body_jnt','dof_jntid','jnt_type','jnt_dofadr',
            'mass','body_tree','inertia','gravity','body_weld','geom_bodyid',
            'site_bodyid','eq_meta','eq_data','site_lpos','act_trn')),
        *('_sp_' + n for n in ('geom_type','geom_size','geom_bodyid','geom_matid',
            'geom_rgba','mat_rgba','body_geoms','geom_rbound')),
        '_tactile_meta','_tactile_frames','_tactile_oct_info','_tactile_oct',
        *('_geometry_queries.' + n for n in ('hull','info','pairs','cutoff',
            'spans','types','dims','_terrain_dims','_terrain_geoms',
            '_terrain_margins','_terrain_margin_source','_terrain_sizes',
            '_terrain_bounds'))}
    list_fields = {'_dims','_tactile_dims','_geometry_queries._sdf_resource_dims'}
    like_fields = {'_rne_cfrc','_rne_ext'}
    roots = {root for root, unit, kind in recipe.programs if kind == 'SensorProgram'}
    if roots != {'_sensors'}:
        raise SourcePlanIncomplete('static geometry sensor original root differs')
    terms = sensor.residents + sensor.pending_temporaries
    direct = [t for t in parts['direct'].residents
              if t.path == ('_forward_stage_raw_sensor_rollback',)]
    if len(direct) != 1 or direct[0].shape != (dict(recipe.selection_metadata)['batch'], model.nsensordata) or direct[0].dtype != 'float32':
        raise SourcePlanIncomplete('static geometry sensor rollback zeros source differs')
    for term in terms + tuple(direct):
        if any(site.site == term.role or site.site.startswith(term.role + '.') for site in old_sites):
            continue
        if term.dtype not in ('float32','int32') or term.payload_bytes != 4 * math.prod(term.shape):
            raise SourcePlanIncomplete('static geometry sensor typed payload differs')
        if term is direct[0]:
            field = None
            route = 'zero'
        else:
            prefix = 'constructor.sensors._sensors.'
            if not term.role.startswith(prefix):
                raise SourcePlanIncomplete('static geometry sensor birth owner differs')
            field = term.role[len(prefix):]
            route = ('zero' if field in zero_fields else 'numpy' if field in numpy_fields
                     else 'list' if field in list_fields else 'like' if field in like_fields else None)
            if route is None:
                raise SourcePlanIncomplete('static geometry sensor source factory unbound: ' + field)
        size = term.payload_bytes
        if route == 'like':
            # Original _rne_cfrc/_rne_ext=zeros_like(_rne_cacc), a dense
            # first slice of _rne_cacc_pair. No inferred backing/layout.
            views = [v for v in sensor.views if v.path == ('_sensors','_rne_cacc')]
            if len(views) != 1 or views[0].owner_path != ('_sensors','_rne_cacc_pair') or views[0].storage_offset != 0 or views[0].shape != term.shape or views[0].dtype != term.dtype:
                raise SourcePlanIncomplete('static geometry sensor zeros_like operand differs')
        if route in ('zero','like'):
            if deterministic and size:
                sites.append(StateBackendSite(term.role + '.sensor_initial_fill',
                    'fresh_contiguous_initial_NaN_or_MAX_graph_fill', size,
                    0,0,0,4,0,0,'NONE'))
            sites.append(StateBackendSite(term.role + '.sensor_zero',
                'empty_no_source_payload' if not size else
                'dense_preserved_native_empty_then_zero_fillBuffer' if route == 'like' else
                'fresh_contiguous_zero_fillBuffer', size,0,0,0,0,0,
                (size + (1 << 32) - 1) >> 32,'NONE'))
        else:
            # Original helpers produce C int32/float32 NumPy arrays (or
            # explicit int32 lists), then upload. Final MPS payload is the
            # already-declared creation; no additional GPU result or cast.
            sites.append(StateBackendSite(term.role + '.sensor_source_upload',
                'empty_no_blit_or_wait' if not size else
                'original_int32_list_CPU_tensor_to_MPS_dense_blit' if route == 'list' else
                'original_C_typed_NumPy_to_MPS_dense_blit', size,
                0,size if route == 'list' else 0,0,0,0,
                (size + (1 << 31) - 1) >> 31,
                'COMMIT_AND_WAIT_requested' if size else 'NONE'))
    return StateBackendTerms('5811a8d7da873dd699ff6687092c225caffcf1bb',
        tuple(sites), deterministic,
        ('Opaque SDK/pool/process footprint UNKNOWN; only existing source payloads',),
        ('HOST NumPy copies/headers/compiler/SDK resources remain separate obligations',
         'Actual complete native normal/fresh constructor/query/lifecycle proof required'))


def _original013_static_geometry_sensor_constructor_extra(model, profile, recipe, pieces, backends, *, mass_storage, velocity_derivative_layout, bundled_plugin_model):
    import mujoco
    from mujoco_metal.operation_source_plans import SourcePlanIncomplete, StateBackendSite, _count
    if model.nq != 0 or model.nv != 0 or model.njnt != 0 or model.nplugin != 0 or bundled_plugin_model is not None:
        raise SourcePlanIncomplete('static geometry sensor source coordinate/plugin branch differs')
    if recipe.profile != 'integrated_euler_v1' or profile.name != recipe.profile or mass_storage != 'dense' or velocity_derivative_layout is not None or profile.implicit_euler_damping or int(model.opt.solver) == int(mujoco.mjtSolver.mjSOL_PGS):
        raise SourcePlanIncomplete('static geometry sensor source profile/work differs')
    for name in ('nu','na','neq','nmocap','ntendon','nflex','nhistory','nuserdata','npluginstate'):
        if int(getattr(model,name)) != 0:
            raise SourcePlanIncomplete('static geometry sensor optional source differs: ' + name)
    flags = dict(recipe.selection_metadata)
    for name in ('actuation','fixed_tendons','fluid_forces','euler_damping',
            'component_mass','sparse_implicit','general_actuation','transmissions',
            'spatial_tendons','flex','diag_exact','energy_sensors','cable','touch_grid',
            'raw_sensor_replacement','sleep','coupled_constraints'):
        if flags.get(name) is not False:
            raise SourcePlanIncomplete('static geometry sensor source selection differs: ' + name)
    if flags.get('passive_forces') is not True or flags.get('sensor_query') is not True or recipe.native_registrations:
        raise SourcePlanIncomplete('static geometry sensor source helpers differ')
    expected = {('_state','device_state.py','DeviceState'),
        ('_forward_stages','forward_stages.py','ForwardStageCoordinator'),
        ('_smooth','smooth_metal.py','MetalSmoothDynamics'),
        ('_integrator','integration.py','MetalEulerIntegration'),
        ('_history_program','history.py','DeviceHistory'),
        ('_islands','islands.py','IslandManager'),
        ('_passive','passive.py','MetalPassiveForces'),
        ('_sensors','sensors.py','SensorProgram'),
        ('_solver','smooth_solve.py','MetalDenseSolve')}
    if len(recipe.programs) != len(expected) or set(recipe.programs) != expected:
        raise SourcePlanIncomplete('static geometry sensor reachable original programs differ')
    terms = dict(pieces)
    if len(terms) != len(pieces) or set(terms) != {'state','direct','core','nested','energy','component','implicit','secondary','sensors','flex'}:
        raise SourcePlanIncomplete('static geometry sensor source component set differs')
    for name in ('energy','component','implicit','secondary','flex'):
        if terms[name].residents or getattr(terms[name],'pending_temporaries',()):
            raise SourcePlanIncomplete('static geometry sensor optional payload selected: ' + name)
    sensor_backend = compile_constructor_static_geometry_sensor_backend_terms(model,recipe,pieces,backends)
    roles = []
    for name,part in pieces:
        if part.device != 'mps':
            raise SourcePlanIncomplete('static geometry sensor source device differs')
        pending = part.pending_uploads if name == 'state' else getattr(part,'pending_temporaries',())
        roles.extend(t.role for t in part.residents + pending)
    sites = [site for group in backends + (sensor_backend,) for site in group.sites]
    if len(roles) != len(set(roles)) or len({site.site for site in sites}) != len(sites):
        raise SourcePlanIncomplete('static geometry sensor source identities collide')
    if any(not any(site.site == role or site.site.startswith(role + '.') for site in sites) for role in roles):
        raise SourcePlanIncomplete('static geometry sensor source birth has no backend route')
    if any(not isinstance(site,StateBackendSite) for site in sites):
        raise SourcePlanIncomplete('static geometry sensor source backend type differs')
    return sum(_count(site.site+'.'+field,getattr(site,field)) for site in sites
               for field in ('extra_mps_tensor_bytes','graph_scalar_bytes','metal_set_bytes_payload'))



"""Exact original sensor callback/Event metadata; no factory or dispatch."""

def _original013_sensor_constructor_python_owners(sim):
    from functools import partial
    from types import FunctionType
    import mujoco
    import torch
    from mujoco_metal import sensors as module
    from mujoco_metal.sensors import SensorProgram
    from mujoco_metal.geometry_queries import GeometryQueryProgram
    from mujoco_metal.operation_source_plans import SourcePlanIncomplete
    roots = vars(sim)
    sensor = roots.get('_sensors')
    raw = roots.get('_raw_sensor_program')
    if sensor is None and raw is None:
        return ()
    def require(value, label):
        if not value:
            raise SourcePlanIncomplete('sensor constructor Python owner differs: ' + label)
    # This existing source branch publishes the same raw SensorProgram alias.
    # Other raw replacement/unsupported sensor branches retain separate proof.
    require(type(sensor) is SensorProgram and raw is sensor, 'sensor class/raw alias')
    model = roots.get('_mjmodel')
    batch = roots.get('batch_size')
    require(type(model) is mujoco.MjModel and type(batch) is int and batch > 0,
            'simulation model/batch')
    require(vars(sensor).get('_mjmodel') is model and
            type(vars(sensor).get('batch_size')) is int and sensor.batch_size == batch and
            vars(sensor).get('_torch') is torch, 'sensor model/batch/module')
    allowed = {int(mujoco.mjtSensor.mjSENS_GEOMDIST),
               int(mujoco.mjtSensor.mjSENS_GEOMNORMAL),
               int(mujoco.mjtSensor.mjSENS_GEOMFROMTO)}
    require(model.nsensor > 0 and all(int(v) in allowed for v in model.sensor_type),
            'selected original geometry sensor classes')
    dispatch = module._dispatch_spatial
    require(type(dispatch) is FunctionType, 'original dispatch function type')
    require(dispatch.__closure__ is None and dispatch.__defaults__ is None and
            dispatch.__kwdefaults__ is None and dispatch.__globals__ is vars(module),
            'original dispatch closure/default namespace')
    selected = []
    for name, args in (('_sp_contact', (2, 'evaluate_contact_sensors')),
                       ('_sp_tactile', (1, 'evaluate_tactile'))):
        value = vars(sensor).get(name)
        require(type(value) is partial and value.func is dispatch,
                name + ' original partial/function')
        require(type(value.args) is tuple and len(value.args) == 2 and
                type(value.args[0]) is int and type(value.args[1]) is str and
                value.args == args and type(value.keywords) is dict and
                not value.keywords and not vars(value), name + ' bindings/fields')
        selected.append(value)
    program = vars(sensor).get('_geometry_queries')
    require(type(program) is GeometryQueryProgram and
            vars(program).get('model') is model and
            type(vars(program).get('batch_size')) is int and program.batch_size == batch and
            vars(program).get('_torch') is torch, 'query class/model/batch/module')
    event = vars(program).get('_completion')
    require(type(event) is torch.mps.Event, 'query ordering Event class')
    fields = vars(event)
    require(set(fields) == {'_Event__eventId'} and
            type(fields['_Event__eventId']) is int and fields['_Event__eventId'] >= 0,
            'query ordering Event schema/handle')
    selected.append(event)
    return tuple(selected)



def _original013_constructor_coupled_selected(context):
    if type(context) is not dict or type(context.get('selection_metadata')) is not tuple:
        raise SourcePlanIncomplete('constructor binding selection source missing')
    flags = dict(context['selection_metadata'])
    if len(flags) != len(context['selection_metadata']) or type(flags.get('coupled_constraints')) is not bool:
        raise SourcePlanIncomplete('constructor binding coupled source selector differs')
    return flags['coupled_constraints']

def _original013_binding_witness_roles(context):
    if _original013_constructor_coupled_selected(context):
        return _ORIGINAL013_BINDING_WITNESS_ROLES
    counts = dict(context.get('model_counts', ()))
    lowering = dict(context.get('lowering_counts', ()))
    dimensions = (counts.get('nq'), counts.get('nv'), lowering.get('nr'))
    if any(type(value) is not int or value != 0 for value in dimensions):
        raise SourcePlanIncomplete('no-coupled binding role source dimensions remain OPEN')
    return tuple(role for role in _ORIGINAL013_BINDING_WITNESS_ROLES
                 if role != 'restore.warm_HIGH')
