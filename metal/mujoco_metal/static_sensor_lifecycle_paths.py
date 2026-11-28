"""Private full-entry source candidate for static geometry-sensor lifecycle.

All numerical bodies, original lifecycle selector, work, Limits, and existing
storage remain unchanged. This source composition reserves existing MPS data
sites only; opaque framework/SDK and global HOST peak remain separately UNKNOWN.
The grouped change and its producing guard must be reviewed before installation.
"""
import math,platform


def _graph(provider,sim,state,context):
    import torch,torch.utils.deterministic
    from mujoco_metal.static_sensor_live_graph import static_live_graph
    if (torch.version.git_version!='5811a8d7da873dd699ff6687092c225caffcf1bb'
            or torch.are_deterministic_algorithms_enabled()
            or provider._constructor_empty_fill_mode!=(False,bool(torch.utils.deterministic.fill_uninitialized_memory))
            or int(platform.mac_ver()[0].split('.')[0])<15):
        raise ValueError('static lifecycle backend/empty-fill source mode differs')
    return static_live_graph(provider,sim,state,context)


def capture_sources(provider,sim,state,context,graph):
    from mujoco_metal.sensor_lifecycle import _original013_lifecycle_storage_plan
    from mujoco_metal.operation_source_plans import freeze_original013_lifecycle_capture
    from mujoco_metal.operation_ownership import TorchBackingAdapter
    storage_plan=_original013_lifecycle_storage_plan(sim)
    saved,stats=storage_plan;programs=graph['source_program_objects'];seen=set()
    for program,attributes,storage in saved:
        entry=programs.get(id(program))
        if entry is None or entry[0]is not program or id(program)in seen:
            raise ValueError('original selector selected an undeclared/duplicate static program')
        seen.add(id(program));current=vars(program)
        if(type(attributes)is not dict or type(storage)is not dict or set(attributes)!=set(current)
                or any(attributes[key]is not current[key]for key in current)
                or not set(storage)<=set(attributes)):
            raise ValueError('static original selector attribute before-image differs')
    slots=[];layouts=[];clone_payload=0
    widths={'float32':4,'int32':4,'int64':8,'bool':1,'uint8':1}
    for value in stats['tensor_objects']:
        row=graph['known_tensors'].get(id(value))
        if row is None or row[0]is not value:raise ValueError('static selected clone has no source Tensor')
        _,shape,dtype,label,gather=row
        if gather!=0 or not value.is_contiguous():
            raise ValueError('static noncontiguous clone backend source remains uncomposed')
        payload=math.prod(shape)*widths[dtype]
        if math.prod(shape)>=1<<31 or TorchBackingAdapter.canonical_device(value.device)!='mps:0':
            raise ValueError('static clone source ABI/device differs')
        slots.append(('rollback_tensor',payload));layouts.append((shape,dtype,'mps:0'));clone_payload+=payload
    if(type(stats['mps_clone_bytes'])is not int or stats['mps_clone_bytes']!=clone_payload
            or stats['nonMPS_Tensor_clone_bytes']!=0):
        raise ValueError('static selector clone statistics disagree with independent source declarations')
    host=provider._full_restore_HOST_array_source_terms(sim,state,context,storage_plan,
                                                      _source_arrays=graph['source_arrays'])
    if not host['all_selected_arrays_independently_declared']:
        raise ValueError('static HOST array before-image source incomplete')
    return dict(slots=tuple(slots),layouts=tuple(layouts),
        frame=freeze_original013_lifecycle_capture(sim,(),storage_plan,()),HOST_arrays=host,
        clone_payload=clone_payload,extra_MPS_gather_bytes=0)


def checkpoint_plan(provider,inputs,checked,sim,state,context):
    from mujoco_metal.operation_ownership import OperationPlan
    if inputs or checked!={'phase':'checkpoint_before_reconcile'}:
        raise ValueError('static checkpoint exact original phase/inputs required')
    graph=_graph(provider,sim,state,context)
    if state._precision._kernel is None:
        raise ValueError('static checkpoint requires actual native retained-state reconcile')
    # Original RetainedState.synchronize always writes dims[3], even with nq=nv=0.
    # The pinned indexing path owns its existing8B scalar input. All ordinary
    # readbacks here are contiguous source owners/views; no warmstart gather.
    return OperationPlan(source_seal=provider.source_seal,operation='host_checkpoint',
        creations=(),creation_layouts=(),additional_bytes=8,reservation_device='mps:0',
        children=(),completion='deferred')


def reset_plan(provider,inputs,checked,sim,state,context):
    import numpy as np
    from mujoco_metal.operation_ownership import OperationPlan
    if(checked!={'phase':'reset'}or type(inputs)is not dict or set(inputs)!={'env_ids','prepared'}
            or inputs['env_ids']is not None):raise ValueError('static reset exact full input required')
    graph=_graph(provider,sim,state,context);terms=graph['source_static_terms'];b=terms.batch
    prepared=inputs['prepared']
    if type(prepared)is not tuple or len(prepared)!=6 or any(v is not None for v in prepared[3:]):
        raise ValueError('static reset original prepared tuple differs')
    ids,pos,vel=prepared[:3]
    if(type(ids)is not np.ndarray or ids.dtype!=np.dtype('int64')or ids.shape!=(b,)
            or not ids.flags.c_contiguous or not np.array_equal(ids,np.arange(b,dtype=np.int64))):
        raise ValueError('static reset original full world selection differs')
    for value in(pos,vel):
        if(type(value)is not np.ndarray or value.shape!=(b,0)
                or value.dtype not in(np.dtype('float32'),np.dtype('float64'))or not value.flags.c_contiguous):
            raise ValueError('static reset original source state input differs')
    capture=capture_sources(provider,sim,state,context,graph)
    creations=capture['slots']+tuple((row.role,row.bytes)for row in terms.reset_body)
    layouts=capture['layouts']+tuple((row.shape,row.dtype,'mps:0')for row in terms.reset_body)
    state_sources={row.path:row for group,part in provider._pieces if group=='state'for row in part.residents}
    # Same original reset backend families as the positive-coupled route.
    # Contiguous LOW/status zero_ dispatches use ConstantOps fillBuffer with
    # existing storage/offset; they introduce no graph scalar or extra buffer.
    index_fill=sum(8+8*math.prod(state_sources[(name,)].shape)
                   for name in('_warning_number','_warning_lastinfo','_qacc_warmstart'))
    row_epoch=4*b+8;selected_zero=2*(4+8*b);retained_dims=8
    backend=index_fill+row_epoch+selected_zero+retained_dims
    return OperationPlan(source_seal=provider.source_seal,operation='reset',
        creations=creations,creation_layouts=layouts,
        additional_bytes=sum(size for _,size in creations)+backend,reservation_device='mps:0',
        children=(),completion='deferred',transfers=(('restore_current_state','resident'),),
        lifecycle_capture=capture['frame'])


def restore_plan(provider,inputs,checked,sim,state,context):
    import numpy as np
    from mujoco_metal.device_state import StateSnapshot
    from mujoco_metal.operation_ownership import OperationPlan
    from mujoco_metal.operation_source_plans import freeze_original013_restore_checked_staging
    from mujoco_metal.static_sensor_snapshot_schema import validate_static_sensor_snapshot
    from mujoco_metal.static_sensor_validation_sources import StaticValidationSources
    if(checked!={'phase':'restore_entry'}or type(inputs)is not dict
            or set(inputs)!={'snapshot','env_ids'}or inputs['env_ids']is not None):
        raise ValueError('static restore exact original full input required')
    snapshot=inputs['snapshot']
    if type(snapshot)is not dict or type(snapshot.get('device'))is not StateSnapshot:
        raise ValueError('static restore original modern native snapshot required')
    if snapshot.get('schema_version')==1 and(
            snapshot.get('model_fingerprint')!=state._model_fingerprint
            or snapshot.get('profile_fingerprint')!=state._profile_fingerprint
            or snapshot.get('batch_size')!=state.batch_size):
        raise ValueError('snapshot model, profile, or batch size do not match')
    graph=_graph(provider,sim,state,context);terms=graph['source_static_terms'];b=terms.batch
    schema=validate_static_sensor_snapshot(snapshot,terms,model_fingerprint=state._model_fingerprint,
        profile_fingerprint=state._profile_fingerprint,timestep=float(state.profile.timestep),
        nbody=int(sim._mjmodel.nbody))
    # Preserve the original complete-source snapshot object/backing grammar:
    # all independently distinct nonempty arrays are disjoint owned copies.
    from mujoco_metal.static_sensor_live_graph import at
    objects=set();spans=[];rows=[]
    for row in terms.snapshot_arrays:
        value=snapshot
        for key in row.path:value=getattr(value,key)if type(value)is StateSnapshot else value[key]
        if id(value)in objects:raise ValueError('static native snapshot source-distinct arrays alias')
        objects.add(id(value));begin=int(value.ctypes.data);end=begin+row.bytes
        if row.bytes and any(begin<last and first<end for first,last in spans):
            raise ValueError('static native snapshot source-distinct backing overlap')
        if row.bytes:spans.append((begin,end))
        if row.owner_kind=='readonly_state_bytes'and not value.flags.owndata:
            base=value.base
            if(type(base)is not np.ndarray or base.shape!=(math.prod(row.shape),)
                    or base.dtype!=np.dtype(row.dtype)or base.flags.writeable or not base.flags.c_contiguous):
                raise ValueError('static StateSnapshot original immutable base differs')
        label='.'.join(row.path)
        if row.path[0]not in('device','native_state','held','islands'):label='snapshot.'+label
        rows.append((label,row.shape,row.dtype,row.bytes,row.owner_kind))
    schema['input_array_declarations']=tuple(rows)
    validations=StaticValidationSources()
    simple=validations.simple_validation_sources(schema)
    precision=validations.precision_validation_sources(schema,sim,state)
    # Validation tables describe actual original CPU/NumPy source families;
    # they supply no native state values and do not replace any validator.
    if simple['source_complete']or precision['source_complete']:
        raise ValueError('source validation component cannot inherit admission')
    def metadata(path):
        row=next(row for row in terms.snapshot_arrays if row.path==path)
        return(row.shape,row.dtype,row.bytes)
    staging=dict(energy=None,flags=metadata(('energy_computed',)),warmstart=None,
        held={name:metadata(('held',name))for name in('control','wrench','force')},
        native_state={name:metadata(('native_state',name))for name in('history','qacc_warmstart','userdata','plugin_state')},
        sensor_sample=None,sensor_low=metadata(('sensordata_low',)),raw_sensor_low=None,
        diagnostics=(None,metadata(('sensor_plugin_status',))),selection=None,new_energy_storage=False,
        manual_energy=False,delay_checked_present=False,target=(b,0,0,terms.sensor_width))
    capture=capture_sources(provider,sim,state,context,graph)
    sources=terms.restore_prefix+terms.restore_state+terms.restore_body
    # Keep original prefix before before-image, then state/body upload order.
    prefix=tuple((row.role,row.bytes)for row in terms.restore_prefix)
    prefix_layouts=tuple((row.shape,row.dtype,'mps:0')for row in terms.restore_prefix)
    body=terms.restore_state+terms.restore_body
    creations=prefix+capture['slots']+tuple((row.role,row.bytes)for row in body)
    layouts=prefix_layouts+capture['layouts']+tuple((row.shape,row.dtype,'mps:0')for row in body)
    state_terms=dict(provider._pieces)['state'];cpu=[];cpu_layouts=[]
    def cpu_source(role,shape,dtype,payload):
        cpu.append((role,payload));cpu_layouts.append((shape,dtype,'cpu'))
    for field,role in(('_qpos','restore.validation.initial_qpos'),('_qvel','restore.validation.initial_qvel')):
        row=next(row for row in state_terms.residents if row.path==(field,))
        cpu_source(role,row.shape,row.dtype,row.payload_bytes)
    for row in state_terms.residents:
        if row.path[0]=='_precision':cpu_source(row.role,row.shape,row.dtype,row.payload_bytes)
    for row in state_terms.residents:
        if len(row.path)==1:cpu_source('restore.validation.direct_empty.'+row.path[0],row.shape,row.dtype,row.payload_bytes)
    for row in terms.restore_state:cpu_source(row.role,row.shape,row.dtype,row.bytes)
    child=OperationPlan(source_seal=provider.source_seal,operation='restore_validation',
        creations=tuple(cpu),creation_layouts=tuple(cpu_layouts),additional_bytes=0,
        reservation_device='mps:0',completion='deferred')
    return OperationPlan(source_seal=provider.source_seal,operation='restore',
        creations=creations,creation_layouts=layouts,
        additional_bytes=sum(size for _,size in creations)+8,reservation_device='mps:0',
        children=(('restore.validation',(child,)),),completion='deferred',
        transfers=(('restore_current_state','resident'),),lifecycle_capture=capture['frame'],
        lifecycle_births=(),restore_checked_staging=freeze_original013_restore_checked_staging(staging))
