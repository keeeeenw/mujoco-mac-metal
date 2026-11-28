"""Source-IR metadata validator for static integrated sensor lifecycles.

No Model/Simulation/Profile builder, Tensor factory, selector, or numerical
method executes here. This component never publishes an OperationPlan.
"""
import math


def validate_static_profile_metadata(sim,state,context):
    from mujoco_metal import operation_source_plans as source
    from mujoco_metal.stepping import SteppingProfile,ExecutionPlan,PipelineStageSpec
    from mujoco_metal.device_state import _state_fingerprint
    from mujoco_metal.capacity import primal_scratch_floats
    import mujoco
    model=sim._mjmodel
    flags=dict(context['selection_metadata']);counts=dict(context['model_counts'])
    lowering=dict(context['lowering_counts'])
    if (context['profile']!='integrated_euler_v1' or context['device']!='mps'
            or flags['coupled_constraints']is not False or flags['sensor_query']is not True
            or flags['passive_forces']is not True or flags['raw_sensor_replacement']is not False
            or len(flags)!=len(context['selection_metadata'])
            or len(counts)!=len(context['model_counts']) or len(lowering)!=len(context['lowering_counts'])):
        raise ValueError('static profile source selection differs')
    for name in ('actuation','fixed_tendons','fluid_forces','euler_damping','component_mass','flex','sleep'):
        if flags[name]is not False:raise ValueError('other profile feature remains uncomposed')
    for name in ('nu','na','neq','nmocap','ntendon','nflex','nhistory','nuserdata','npluginstate','nq','nv','ntree'):
        if int(getattr(model,name))!=0:raise ValueError('static profile source model feature differs')
    if (any(type(v)is not int or not 0<=v<1<<31 or int(getattr(model,k))!=v for k,v in counts.items())
            or any(type(v)is not int or not 0<=v<1<<31 for v in lowering.values())
            or lowering['nr']!=0 or lowering['nr_joint']!=0 or lowering['neq']!=0):
        raise ValueError('static profile source counts differ')
    if not source._original013_only_contact_overrides(model) or not source._original013_only_collision_disableflags(model):
        raise ValueError('other profile source option flags remain uncomposed')
    dt=float(model.opt.timestep)
    if not math.isfinite(dt)or dt<=0:raise ValueError('source timestep differs')
    debug=primal_scratch_floats(0,0,int(model.opt.solver),0,counts['nbody'])
    symbols=dict(bundled_plugins_present=bool(int(model.nplugin)),nq=0,nv=0,neq=0,
        nsensor=int(model.nsensor),nsensordata=int(model.nsensordata),nr=0,nr_joint=0,
        npairs=lowering['npairs'],ncontacts_max=lowering['ncontacts_max'],
        coupled_debug_stride=debug,timestep=dt,profile='integrated_euler_v1',
        passive_enabled=True,fluid_enabled=False,tendons_enabled=False,
        actuation_enabled=False,coupled_constraints_enabled=False,euler_damping_enabled=False)
    ir=dict(source._ORIGINAL013_PROFILE_METADATA_IR)
    fields=dict(source._ORIGINAL013_PROFILE_METADATA_FIELDS)
    owners={};counts_out={'stage_records':0,'audit_rows':0}
    def retain(value):owners[id(value)]=value
    def render(node):
        tag=node[0]
        if tag=='const':return node[1]
        if tag=='symbol':return symbols[node[1]]
        if tag=='seq':return tuple(render(v)for v in node[1])
        if tag=='concat':return tuple(item for part in node[1]for item in render(part))
        if tag=='if':return render(node[2]if render(node[1])else node[3])
        if tag=='and':return all(render(v)for v in node[1])
        if tag=='or':return any(render(v)for v in node[1])
        if tag=='not':return not render(node[1])
        if tag in ('gt','ne','eq','is_not'):
            a,b=render(node[1]),render(node[2])
            return a>b if tag=='gt'else a!=b if tag=='ne'else a==b if tag=='eq'else a is not b
        if tag=='float':return float(render(node[1]))
        if tag=='bool':return bool(render(node[1]))
        if tag=='max':return max(render(v)for v in node[1])
        if tag=='mul':
            a,b=render(node[1]),render(node[2])
            if any(type(v)is not int or not 0<=v<1<<31 for v in(a,b)):
                raise ValueError('profile source integer expression differs')
            return a*b
        if tag=='decimal':
            v=render(node[1])
            if type(v)is not int or not 0<=v<1<<31:raise ValueError('profile source decimal differs')
            return str(v)
        if tag=='text':return ''.join(render(v)for v in node[1])
        if tag in ('mapping','record'):return(tag,tuple((k,render(v))for k,v in node[1]))
        raise ValueError('unknown original metadata source IR')
    def scalar(actual,expected):
        if type(actual)is not type(expected)or actual!=expected:
            raise ValueError('profile metadata source scalar type/value differs')
    def strings(actual,expected):
        if type(actual)is not tuple or len(actual)!=len(expected):
            raise ValueError('profile metadata source string tuple differs')
        retain(actual)
        for a,b in zip(actual,expected):scalar(a,b)
    def mapping(actual,expected_keys):
        if type(actual)is not dict or set(actual)!=set(expected_keys):
            raise ValueError('profile metadata exact field set differs')
    profile=state.profile
    if type(profile)is not SteppingProfile or sim.profile is not profile:
        raise ValueError('profile original class/owner alias differs')
    attrs=object.__getattribute__(profile,'__dict__');mapping(attrs,fields['SteppingProfile']);retain(profile)
    for name,value in [('name','integrated_euler_v1'),('timestep',dt),('nq',0),('nv',0),
                       ('passive_damping_enabled',True),('implicit_euler_damping',False)]:scalar(attrs[name],value)
    for name,key in [('model_fingerprint','state_model_fingerprint'),('descriptor_fingerprint','descriptor_fingerprint')]:
        expected=context[key]
        if type(expected)is not str or len(expected)!=64 or any(c not in '0123456789abcdef'for c in expected):
            raise ValueError('profile independent source digest schema differs')
        scalar(attrs[name],expected)
    scalar(state._model_fingerprint,context['state_model_fingerprint'])
    scalar(state._profile_fingerprint,context['state_profile_fingerprint'])
    scalar(_state_fingerprint(profile),context['state_profile_fingerprint'])
    strings(attrs['joint_types'],tuple(int(v)for v in model.jnt_type))
    extra=()
    if int(model.opt.enableflags)&int(mujoco.mjtEnableBit.mjENBL_OVERRIDE):
        extra+=('pinned global contact overrides for margin, solref, solimp, and friction',)
    if int(model.nplugin):
        source._original013_stateless_sdf_plugin_source(model,sim._bundled_plugin_model)
        extra+=('MuJoCo 3.10 bundled bolt/bowl/gear/nut/torus SDF geom collision',)
    # Original validate_stepping_profile appends coupled text only when that
    # stage is selected, then query text when nsensor>0. The old positive-CC
    # validator's IR supported tuple includes only its own selected branch.
    # Here passive remains enabled, CC is absent, and query is selected.
    supported=ir['supported'][:3]+extra+(ir['supported'][3],
        'stateless current-state sensor queries')
    strings(attrs['supported'],supported)
    strings(attrs['irrelevant'],render(ir['irrelevant']));strings(attrs['rejected'],render(ir['rejected']))
    plan=attrs['execution_plan']
    if type(plan)is not ExecutionPlan:raise ValueError('execution metadata source class differs')
    pa=object.__getattribute__(plan,'__dict__');mapping(pa,fields['ExecutionPlan']);retain(plan)
    scalar(pa['profile_name'],'integrated_euler_v1');scalar(pa['timestep'],dt)
    distinct=set()
    for name in ('stages','on_demand_queries'):
        actual=pa[name];expected=render(ir[name])
        if type(actual)is not tuple or len(actual)!=len(expected):raise ValueError('execution source tuple cardinality differs')
        retain(actual)
        for record,definition in zip(actual,expected):
            if type(record)is not PipelineStageSpec or id(record)in distinct or definition[0]!='record':
                raise ValueError('execution source record class/identity differs')
            distinct.add(id(record));retain(record);counts_out['stage_records']+=1
            ra=object.__getattribute__(record,'__dict__');mapping(ra,fields['PipelineStageSpec'])
            for field,value in definition[1]:
                if type(value)is tuple:strings(ra[field],value)
                else:scalar(ra[field],value)
    audit=pa['buffer_audit'];expected=render(ir['buffer_audit'])
    if type(audit)is not tuple or len(audit)!=len(expected):raise ValueError('execution source audit cardinality differs')
    retain(audit)
    for row,definition in zip(audit,expected):
        if definition[0]!='mapping'or id(row)in distinct:raise ValueError('execution source audit identity differs')
        distinct.add(id(row));mapping(row,[k for k,v in definition[1]]);retain(row);counts_out['audit_rows']+=1
        for field,value in definition[1]:scalar(row[field],value)
    return dict(source_complete=False,existing_metadata_objects=owners,
        profile_and_execution_metadata_source_validated=True,source_counts=counts_out,
        original_builders_executed=False,observed_graph_counts_as_bounds=False,
        helper_allocator_error_lifetime_complete=False,operation_plan_published=False)
