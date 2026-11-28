"""Compose source metadata for the existing static sensor lifecycle selector.

This private candidate is not installed. It reads Tensor layouts and existing
publishing identities, never Tensor contents or device completion. Only the
unchanged original selector may enumerate clone objects after source checks.
"""
import importlib,math,types


def at(owner,path,nullable=False):
    value=owner
    for key in path:
        if value is None and nullable:return None
        if type(value)in(dict,list,tuple):value=value[key]
        else:
            fields=object.__getattribute__(value,'__dict__')
            if key not in fields:
                if nullable:return None
                raise ValueError('missing source object path: '+repr(path))
            value=fields[key]
    return value


def static_live_graph(provider,sim,state,context):
    import mujoco,numpy as np,torch
    from mujoco_metal import operation_source_plans as source
    from mujoco_metal.operation_ownership import TorchBackingAdapter,OwnershipLedger
    from mujoco_metal.simulation import MetalSimulation
    from mujoco_metal.device_state import DeviceState
    from mujoco_metal.capacity import CapacityLimits
    from mujoco_metal.query_cache_sources import (validate_geometry_distance_cache,
                                                check_geometry_distance_publication)
    from mujoco_metal.static_sensor_lifecycle_terms import declare_static_sensor_lifecycle
    from mujoco_metal.static_sensor_graph import (static_host_array_sources,static_container_sources,
                                               validate_static_host_arrays,validate_static_container)
    from mujoco_metal.static_sensor_profile import validate_static_profile_metadata
    from mujoco_metal.static_sensor_program_schema import (static_sensor_program_sources,
                                                        validate_program_field_membership)
    if (type(sim)is not MetalSimulation or type(state)is not DeviceState or sim._state is not state
            or type(sim._mjmodel)is not mujoco.MjModel or sim._coupled_constraints is not None
            or sim._active_contact_link_workspace is not None
            or provider.owner_ref()is not sim or provider._state_ref()is not state):
        raise ValueError('static lifecycle actual source owner differs')
    model=sim._mjmodel;ledger=vars(sim).get('_original013_ownership')
    if (type(ledger)is not OwnershipLedger or ledger._sim()is not sim or ledger._plan_source is not provider
            or context['source_seal']!=provider.source_seal or not provider._constructor_consumed
            or type(state.batch_size)is not int or sim.batch_size!=state.batch_size
            or (sim.limits is not None and type(sim.limits)is not CapacityLimits)
            or state.batch_size>(sim.limits or CapacityLimits()).max_batch
            or context['native_registrations'] or type(sim._native_plugins)is not tuple or sim._native_plugins):
        raise ValueError('static lifecycle source ledger/publication/limits differs')
    # Whole typed selection precedes the narrower metadata components. This
    # scope has no stored sample because only native current-state queries ran;
    # ordinary SensorProgram's existing LOW owner still participates fully.
    if (sim._sensordata is not None or sim._raw_sensordata is not None
            or sim._energy is not None or sim._energy_computed is not None or sim._energy_manual
            or sim._forward_stages._record is not None or sim._accepted_step is not None
            or getattr(sim,'_last_coupled',None)is not None):
        raise ValueError('other static stored-sample/forward lifecycle branch remains uncomposed')
    terms=declare_static_sensor_lifecycle(context,provider._pieces,sensor_sample=False,
        sensor_low=True,raw_sample=False,raw_sensor_low=False,tree_count=int(model.ntree))
    if terms.batch!=state.batch_size or terms.sensor_width!=int(model.nsensordata):
        raise ValueError('static lifecycle source state/sensor dimensions differ')
    # These checks re-use actual constructor/restore origin records. Current
    # metadata observations alone never issue replacement identities.
    provider._check_original013_constructor_birth_catalog(sim)
    provider._check_original013_binding_witnesses(sim)
    callbacks=provider._owned_query_selector_callback_source_terms(sim,state)
    sensor_python=source._original013_sensor_constructor_python_owners(sim)
    if len(sensor_python)!=3:raise ValueError('static sensor source Python owners differ')
    program_sources,aliases=static_sensor_program_sources(context,provider._pieces)
    programs={};paths={}
    for row in program_sources:
        value=at(sim,row.path,row.nullable)
        if value is None and row.nullable:continue
        cls=getattr(importlib.import_module('mujoco_metal.'+row.unit),row.class_name)
        if type(value)is not cls:raise ValueError('source program exact class differs: '+repr(row.path))
        fields=object.__getattribute__(value,'__dict__')
        validate_program_field_membership(row,actual_class_name=cls.__module__+'.'+cls.__qualname__,
                                          actual_fields=tuple(fields))
        prior=programs.get(id(value))
        if prior is not None and prior[1].class_name!=row.class_name:
            raise ValueError('source program object aliases incompatible classes')
        programs[id(value)]=(value,row);paths.setdefault(id(value),row.path)
    for left,right in (*source._ORIGINAL013_RESTORE_PROGRAM_ALIASES,*aliases):
        value=at(sim,tuple(left),True)
        if value is not None and value is not at(sim,tuple(right)):
            raise ValueError('original source program alias differs: '+repr(left))
    if at(sim,('_raw_sensor_program',))is not at(sim,('_sensors',)):
        raise ValueError('static shared raw/ordinary owner alias differs')
    blueprint=provider._constructor_publication_catalog_source_terms(context)
    known={};declared_paths={}
    def tensor(value,shape,dtype,label,payload,offset,owner=None,strides=None):
        if (type(value)is not torch.Tensor or tuple(value.shape)!=shape or str(value.dtype)!='torch.'+dtype
                or value.is_conj()or value.is_neg()or value.storage_offset()!=offset
                or(strides is None and not value.is_contiguous())
                or(strides is not None and tuple(value.stride())!=strides)):
            raise ValueError('static source Tensor shape/dtype/view differs: '+label)
        token,size,domain=TorchBackingAdapter.observe(value,placeholder=True)
        if domain!='mps:0'or size!=payload:
            raise ValueError('static source Tensor full backing differs: '+label)
        record=ledger._backings.get(token)
        if(record is None or record['bytes']!=payload or record['device']!=domain
                or not any(record[k]for k in('resident','created','export','pending','borrows'))):
            raise ValueError('static source Tensor lacks actual live backing custody: '+label)
        if owner is not None and TorchBackingAdapter.observe(owner,placeholder=True)!=(token,size,domain):
            raise ValueError('static source view has foreign owner backing: '+label)
        entry=(value,shape,dtype,label,0)
        if id(value)in known and known[id(value)][1:3]!=(shape,dtype):
            raise ValueError('source Tensor object has conflicting declarations')
        known.setdefault(id(value),entry)
    for group,path,role,shape,dtype,offset,payload,policy,strides in blueprint['published_resident_rows']:
        value=at(sim,path);tensor(value,shape,dtype,role,payload,offset,strides=strides)
        declared_paths[path]=(value,shape,dtype,payload)
    pending=list(blueprint['published_view_rows'])
    while pending:
        ready=[row for row in pending if row[2]in declared_paths]
        if not ready:raise ValueError('static source view owner/cycle is unresolved')
        for row in ready:
            group,path,owner_path,shape,dtype,offset,payload,policy,strides=row
            owner=declared_paths[owner_path][0];value=at(sim,path)
            tensor(value,shape,dtype,'source_view.'+'.'.join(map(str,path)),payload,offset,owner,strides)
            declared_paths[path]=(value,shape,dtype,payload);pending.remove(row)
    pending=list(blueprint['published_exact_alias_rows'])
    while pending:
        ready=[row for row in pending if row[2]in declared_paths]
        if not ready:raise ValueError('static source exact alias owner/cycle is unresolved')
        for group,path,owner_path in ready:
            owner=declared_paths[owner_path]
            if at(sim,path)is not owner[0]:raise ValueError('static source exact Tensor alias differs')
            declared_paths[path]=owner;pending.remove((group,path,owner_path))
    array_sources=static_host_array_sources(model,state.batch_size)
    values={row.path:at(sim,row.path)for row in array_sources}
    array_terms=validate_static_host_arrays(values,array_sources)
    arrays={id(values[row.path]):(values[row.path],('.'.join(row.path),row.shape,row.dtype,
                row.bytes,'original_numpy_copy_C_order',None))for row in array_terms['writable_sources']}
    array_rows=[row[1]for row in arrays.values()]
    profile=validate_static_profile_metadata(sim,state,context)
    profile_objects=profile['existing_metadata_objects']
    cache=validate_geometry_distance_cache(sim,simulation_tensors=(row[0]for row in known.values()))
    if cache is not None:check_geometry_distance_publication(sim,cache)
    cache_reference=None if cache is None else cache['cache_reference']
    containers=static_container_sources(model,context,provider._pieces,program_sources)
    allowed_callbacks={id(getattr(state,name)):getattr(state,name)
                       for name,_,_,_,_ in source._ORIGINAL013_QUERY_SELECTOR_CALLBACK_SCHEMA}
    allowed_methods={MetalSimulation._position_words_for,MetalSimulation._velocity_words_for}
    seen=set();opaque=[];readonly=[]
    def visit(value,path,walk):
        if value is sim:return
        if id(value)in profile_objects and profile_objects[id(value)]is value:return
        if value is cache_reference and cache_reference is not None:return
        if any(value is owner for owner in sensor_python):return
        if type(value)is torch.Tensor:
            if id(value)not in known or known[id(value)][0]is not value:
                raise ValueError('static preselector Tensor lacks typed source: '+repr(path))
            return
        if type(value)is np.ndarray:
            if value.flags.writeable:
                if id(value)not in arrays or arrays[id(value)][0]is not value:
                    raise ValueError('static preselector mutable HOST array lacks source: '+repr(path))
            else:
                if value.dtype.hasobject or not value.dtype.isnative:
                    raise ValueError('static source readonly ndarray hides unsupported objects/dtype')
                readonly.append(path)
            return
        if id(value)in programs and programs[id(value)][0]is value:return
        if type(value)is types.FunctionType:
            if allowed_callbacks.get(id(value))is not value:
                raise ValueError('unknown static source Python callback: '+repr(path))
            return
        if type(value)is types.MethodType:
            if value.__self__ is not sim or value.__func__ not in allowed_methods:
                raise ValueError('unknown static bound-method source owner: '+repr(path))
            return
        if type(value)is frozenset and path==('_history_program','_kinds'):
            if value:raise ValueError('static source zero-history kinds changed')
            return
        if type(value)in(type(None),bool,int,float,complex,str,bytes,object,types.ModuleType,type,torch.device,torch.dtype):return
        if isinstance(value,np.generic):return
        if type(value)in(dict,tuple,list):
            validate_static_container(value,path,containers)
            if id(value)in seen:return
            seen.add(id(value))
            items=value.items()if type(value)is dict else enumerate(value)
            for key,item in items:walk(item,path+(key,),walk)
            return
        if type(value)is mujoco.MjModel:
            if value is not model:raise ValueError('static source compiled model owner differs')
            return
        if type(value) in (torch._C._mps_ShaderLibrary, torch._C._mps_MetalKernel):
            opaque.append(path);return
        raise ValueError('uncomposed static source value: '+repr(path))
    for value,row in programs.values():
        if id(value)in profile_objects:continue
        for name,item in vars(value).items():
            if value is sim and name=='_original013_ownership':continue
            visit(item,paths[id(value)]+(name,),visit)
    return dict(source_complete=False,known_tensors=known,source_arrays=(arrays,array_rows),
        source_program_objects=programs,source_program_sites=program_sources,profile=profile,
        source_query_cache=cache,source_callback_terms=callbacks,
        source_static_terms=terms,source_containers=containers,
        source_container_structure_rules_complete=True,readonly_source_field_paths=tuple(readonly),
        opaque_existing_leaf_paths=tuple(opaque),selector_called=False,numerical_values_read=False,
        backend_allocator_error_lifetime_complete=False,operation_plan_published=False)
