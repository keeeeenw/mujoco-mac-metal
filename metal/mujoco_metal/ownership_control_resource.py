"""Private source-derived control/receipt resource component, unactivated.

Direct event arithmetic requires independently source-derived invocation/loop
upper bounds. Unknown helper, retention, allocator and c10 terms remain unknown.
Nothing here observes an original object graph or supplies physics inputs.
"""
_SOURCE_BINDINGS = (('operation_ownership.py', 'dde04eaf7fccbca6439f6e88617818a01e0f8fc72c13daec6e1f384eb4241e38'), ('operation_source_plans.py', '455163aaff56516db98740f38a16448965d78bf93ef5be84419ef53cd5038548'))
_CONTROL_FIELDS = (('operation_ownership.py', 'OwnershipLedger', ('_authority', '_authority_claim', '_authority_get', '_authority_pop', '_backings', '_budget', '_device', '_live', '_observe', '_pending', '_plan_source', '_seal', '_serial', '_sim')), ('operation_ownership.py', 'Operation', ('_active', '_adoption_old_provider', '_authority_child', '_authority_child_claim', '_authority_child_get', '_authority_child_pop', '_child_incomplete', '_children', '_completion_mark', '_created_fresh', '_created_object_refs', '_created_slots', '_entered', '_exited_successfully', '_finished_children', '_ledger', '_phases', '_plan', '_prepared_adoption', '_root', '_root_reference', '_serial', '_transferred', '_unknown_prefix', '_used', 'edge', 'inputs', 'name', 'parent')), ('operation_ownership.py', '_Construction', ('_scope_exit_result', 'metadata', 'provider', 'scope', 'sim')), ('operation_source_plans.py', 'Original013ConstructorSource', ('_constructor_consumed', '_constructor_empty_fill_mode', '_constructor_source_context', '_metadata', '_original013_binding_witness_state', '_original013_constructor_birth_catalog_state', '_original013_restore_publication', '_pieces', '_staging', '_state_ref', 'owner_ref', 'source_seal')))
_DIRECT_EVENTS = (('operation_ownership.py:OwnershipLedger._register:205:30', 'observe', 'operation_ownership.py:OwnershipLedger._register:entries', ()), ('operation_ownership.py:OwnershipLedger._backing_bytes:188:21', 'live', 'operation_ownership.py:OwnershipLedger._backing_bytes:entries', ('operation_ownership.py:OwnershipLedger._backing_bytes:loop:187:8',)), ('operation_source_plans.py:Original013ConstructorSource._lifecycle_state_scratch_birth:3227:19', 'observe', 'operation_source_plans.py:Original013ConstructorSource._lifecycle_state_scratch_birth:entries', ()), ('operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs.declare:2188:40', 'observe', 'operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs.declare:entries', ()), ('operation_source_plans.py:Original013ConstructorSource._step_source_plan:2652:34', 'observe', 'operation_source_plans.py:Original013ConstructorSource._step_source_plan:entries', ('operation_source_plans.py:Original013ConstructorSource._step_source_plan:loop:2651:8',)), ('operation_source_plans.py:Original013ConstructorSource._host_checkpoint_source_plan:2813:34', 'observe', 'operation_source_plans.py:Original013ConstructorSource._host_checkpoint_source_plan:entries', ('operation_source_plans.py:Original013ConstructorSource._host_checkpoint_source_plan:loop:2812:8',)), ('operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records.tensor_metadata:3880:34', 'observe', 'operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records.tensor_metadata:entries', ()), ('operation_source_plans.py:Original013ConstructorSource._full_restore_forward_record_header_source_terms.tensor:4588:43', 'observe', 'operation_source_plans.py:Original013ConstructorSource._full_restore_forward_record_header_source_terms.tensor:entries', ()), ('operation_source_plans.py:Original013ConstructorSource.prepare_model_adoption:5058:34', 'observe', 'operation_source_plans.py:Original013ConstructorSource.prepare_model_adoption:entries', ('operation_source_plans.py:Original013ConstructorSource.prepare_model_adoption:loop:5057:8',)), ('operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:2223:44', 'observe', 'operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:entries', ('operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:loop:2215:12', 'operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:loop:2210:8')), ('operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:2224:57', 'observe', 'operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:entries', ('operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:loop:2215:12', 'operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:loop:2210:8')), ('operation_source_plans.py:Original013ConstructorSource._owned_query_source_plan:2377:38', 'observe', 'operation_source_plans.py:Original013ConstructorSource._owned_query_source_plan:entries', ('operation_source_plans.py:Original013ConstructorSource._owned_query_source_plan:loop:2376:12',)), ('operation_source_plans.py:Original013ConstructorSource._stage_original013_constructor_binding_witnesses:4292:38', 'observe', 'operation_source_plans.py:Original013ConstructorSource._stage_original013_constructor_binding_witnesses:entries', ('operation_source_plans.py:Original013ConstructorSource._stage_original013_constructor_binding_witnesses:loop:4287:12',)), ('operation_source_plans.py:Original013ConstructorSource.publish_original013_restore_bindings:3175:179', 'observe', 'operation_source_plans.py:Original013ConstructorSource.publish_original013_restore_bindings:entries', ('operation_source_plans.py:Original013ConstructorSource.publish_original013_restore_bindings:loop:3165:8',)), ('operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records:3896:60', 'observe', 'operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records:entries', ('operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records:loop:3888:12', 'operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records:loop:3887:8')), ('operation_source_plans.py:Original013ConstructorSource._check_original013_binding_witnesses:4359:216', 'observe', 'operation_source_plans.py:Original013ConstructorSource._check_original013_binding_witnesses:entries', ('operation_source_plans.py:Original013ConstructorSource._check_original013_binding_witnesses:loop:4344:12',)), ('operation_source_plans.py:Original013ConstructorSource._stage_original013_constructor_binding_witnesses:4306:295', 'observe', 'operation_source_plans.py:Original013ConstructorSource._stage_original013_constructor_binding_witnesses:entries', ('operation_source_plans.py:Original013ConstructorSource._stage_original013_constructor_binding_witnesses:loop:4287:12',)), ('operation_source_plans.py:Original013ConstructorSource._check_original013_binding_witnesses:4363:408', 'observe', 'operation_source_plans.py:Original013ConstructorSource._check_original013_binding_witnesses:entries', ('operation_source_plans.py:Original013ConstructorSource._check_original013_binding_witnesses:loop:4344:12',)))
_BOUND_SYMBOLS = ('operation_ownership.py:OwnershipLedger._backing_bytes:entries', 'operation_ownership.py:OwnershipLedger._backing_bytes:loop:187:8', 'operation_ownership.py:OwnershipLedger._register:entries', 'operation_source_plans.py:Original013ConstructorSource._check_original013_binding_witnesses:entries', 'operation_source_plans.py:Original013ConstructorSource._check_original013_binding_witnesses:loop:4344:12', 'operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records.tensor_metadata:entries', 'operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records:entries', 'operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records:loop:3887:8', 'operation_source_plans.py:Original013ConstructorSource._constructor_catalog_binding_records:loop:3888:12', 'operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs.declare:entries', 'operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:entries', 'operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:loop:2210:8', 'operation_source_plans.py:Original013ConstructorSource._declare_original013_current_source_inputs:loop:2215:12', 'operation_source_plans.py:Original013ConstructorSource._full_restore_forward_record_header_source_terms.tensor:entries', 'operation_source_plans.py:Original013ConstructorSource._host_checkpoint_source_plan:entries', 'operation_source_plans.py:Original013ConstructorSource._host_checkpoint_source_plan:loop:2812:8', 'operation_source_plans.py:Original013ConstructorSource._lifecycle_state_scratch_birth:entries', 'operation_source_plans.py:Original013ConstructorSource._owned_query_source_plan:entries', 'operation_source_plans.py:Original013ConstructorSource._owned_query_source_plan:loop:2376:12', 'operation_source_plans.py:Original013ConstructorSource._stage_original013_constructor_binding_witnesses:entries', 'operation_source_plans.py:Original013ConstructorSource._stage_original013_constructor_binding_witnesses:loop:4287:12', 'operation_source_plans.py:Original013ConstructorSource._step_source_plan:entries', 'operation_source_plans.py:Original013ConstructorSource._step_source_plan:loop:2651:8', 'operation_source_plans.py:Original013ConstructorSource.prepare_model_adoption:entries', 'operation_source_plans.py:Original013ConstructorSource.prepare_model_adoption:loop:5057:8', 'operation_source_plans.py:Original013ConstructorSource.publish_original013_restore_bindings:entries', 'operation_source_plans.py:Original013ConstructorSource.publish_original013_restore_bindings:loop:3165:8')
_RECEIPT_DIRECT_REQUEST = 32

class ControlResourceIncomplete(RuntimeError):
    pass

def receipt_direct_request_upper(source_bounds):
    """Conditional direct-allocation upper only, never complete HOST admission.

    The source plan compiler must supply independent multiplicities for every
    frozen symbol. Values from observed token/backing/row/graph counts are not
    admitted source bounds. This component does not certify bound provenance.
    """
    if type(source_bounds) is not dict or len(source_bounds) != len(_BOUND_SYMBOLS):
        raise ControlResourceIncomplete('independent original source multiplicities unresolved')
    maximum = max((len(name) for name in _BOUND_SYMBOLS), default=0)
    for name in source_bounds:
        if type(name) is not str or len(name) > maximum or name not in _BOUND_SYMBOLS:
            raise ControlResourceIncomplete('source multiplicity symbol differs from frozen grammar')
    for name in _BOUND_SYMBOLS:
        value = source_bounds[name]
        if type(value) is not int or value < 0:
            raise ControlResourceIncomplete('invalid independent source multiplicity')
    observations = live_calls = 0
    for site, kind, entry, loops in _DIRECT_EVENTS:
        count = source_bounds[entry]
        for loop in loops:
            count *= source_bounds[loop]
        if kind == 'observe':
            observations += count
        else:
            live_calls += count
    return dict(effect_scope='frozen direct AST sites only; unresolved hooks/callees are separate',
                source_direct_receipt_allocation_total_upper=observations,
                source_direct_receipt_direct_request_total_upper=_RECEIPT_DIRECT_REQUEST * observations,
                source_direct_weak_acquisition_total_upper=observations,
                source_direct_metadata_strong_lock_total_upper=live_calls,
                counts_are_total_upper_not_retained_peak=True,
                source_bound_provenance_qualified=False,
                callee_or_error_or_allocator_or_retention_complete=False,
                whole_HOST_complete=False, native_eligible=False)

def original013_receipt_control_source_terms(source_seal):
    if type(source_seal) is not str or len(source_seal) != 64 or any(c not in '0123456789abcdef' for c in source_seal):
        raise ControlResourceIncomplete('reviewed producing source seal required')
    return dict(source_seal=source_seal, source_bindings=_SOURCE_BINDINGS,
                control_field_schema=_CONTROL_FIELDS,
                direct_receipt_events=_DIRECT_EVENTS,
                unresolved_independent_bound_symbols=_BOUND_SYMBOLS,
                receipt_direct_request_bytes=_RECEIPT_DIRECT_REQUEST,
                direct_upper_resolver=receipt_direct_request_upper,
                count_every_receipt_even_equal_backing=True,
                retained_peak_is_not_total_or_backing_dedup=True,
                control_custody_is_not_physical_rollback=True,
                unresolved=('source multiplicity provenance and transitive calls/hooks',
                            'all retained old+new scope/witness/catalog/pending/authority/error objects',
                            'observe strong Storage wrapper/tuple/Python helper temporaries',
                            'live metadata strong lock/PyLong/string/tuple and error/finalizer paths',
                            'preledger import/hash/image/module/linker bootstrap and helper cost',
                            'allocator/GC/frame/freelist/monitor/weak counter/PyObjectSlot/global peaks'),
                source_value_rules_complete=False,
                HOST_allocator_error_lifetime_complete=False,
                whole_entry_eligible=False)
