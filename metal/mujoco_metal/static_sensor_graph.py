"""Source-derived static lifecycle container and writable-array declarations.

No observed object count/array extent supplies an upper. This is a component
until live class/value/alias/callback/storage and selector checks compose.
"""
from dataclasses import dataclass
import ast,importlib,math


@dataclass(frozen=True)
class HostArraySource:
    path: tuple
    shape: tuple
    dtype: str
    readonly_or_writable_default: bool = False

    @property
    def bytes(self):
        return math.prod(self.shape)*{'bool':1,'int32':4,'float32':4}[self.dtype]


def static_host_array_sources(model,batch):
    if (type(batch)is not int or not 1<=batch<1<<31 or int(model.nbody)<1
            or int(model.nq)!=0 or int(model.nv)!=0
            or int(model.ntree)!=0 or any(int(getattr(model,key))for key in
                ('nu','na','neq','nmocap','ntendon','nflex','nhistory','nuserdata','npluginstate'))):
        raise ValueError('static HOST-array source selection differs')
    nb=int(model.nbody);rows=[]
    def add(path,shape,dtype,optional=False):
        if math.prod(shape)>=1<<31:raise ValueError('HOST-array source int32 extent exceeded')
        rows.append(HostArraySource(tuple(path),tuple(shape),dtype,optional))
    for name in ('_history0','_userdata0','_plugin_state0'):
        add(('_state',name),(0,),'float32',True)
    add(('_islands','tree_asleep'),(batch,1),'bool')
    add(('_islands','_stationary_steps'),(batch,1),'int32')
    for name,shape in [('body_tree',(nb,)),('dof_tree',(0,)),('tree_sleep_policy',(0,))]:
        add(('_islands','partition',name),shape,'int32')
    add(('_history_program','entries'),(0,6),'int32')
    add(('_history_program','reset_template'),(0,),'float32')
    for name,shape in [('_tree_dofadr',(0,)),('_tree_dofnum',(0,)),('_tree_mass_offsets',(0,)),
                       ('_dof_treeid',(0,)),('_component_dof_offsets',(1,)),
                       ('_component_dof_ids',(0,)),('_component_dofnum',(0,)),
                       ('_component_mass_offsets',(0,)),('_dof_component',(0,)),
                       ('_dof_local_index',(0,))]:
        add(('_smooth',name),shape,'int32')
    add(('_smooth','_effective_tendon_armature'),(0,),'float32')
    return tuple(rows)


def static_container_sources(model,context,pieces,program_sources):
    from mujoco_metal.operation_source_plans import (
        _ORIGINAL013_RESTORE_VALUE_DICTIONARIES,_ORIGINAL013_RESTORE_VALUE_SEQUENCES)
    from mujoco_metal.sensors import lower_sensors,sensor_workspace_sizes
    from mujoco_metal.sensor_capacity import sensor_owned_workspace_sizes
    from mujoco_metal.capacity import CapacityLimits
    import mujoco,numpy as np
    flags=dict(context['selection_metadata']);batch=flags['batch']
    groups=dict(pieces)
    if (len(flags)!=len(context['selection_metadata']) or len(groups)!=len(pieces)
            or set(groups)!={'state','direct','core','nested','energy','component',
                             'implicit','secondary','sensors','flex'}
            or flags['coupled_constraints']is not False or flags['sensor_query']is not True
            or flags['raw_sensor_replacement']is not False):
        raise ValueError('static container source selection differs')
    static_host_array_sources(model,batch)
    counts=dict(context['model_counts'])
    lowering=dict(context['lowering_counts'])
    if (len(counts)!=len(context['model_counts']) or len(lowering)!=len(context['lowering_counts'])
            or any(type(v)is not int or not 0<=v<1<<31 or int(getattr(model,k))!=v
                   for k,v in counts.items()) or lowering['nr']!=0):
        raise ValueError('static container model/count source differs')
    kinds={int(getattr(mujoco.mjtSensor,'mjSENS_'+name))
           for name in ('GEOMDIST','GEOMNORMAL','GEOMFROMTO')}
    if not int(model.nsensor) or any(int(v)not in kinds for v in model.sensor_type):
        raise ValueError('other sensor lifecycle metadata remains uncomposed')
    dictionary={};sequence={};program_paths={row.path for row in program_sources}
    def add(path,keys):dictionary.setdefault(tuple(path),set()).update(keys)
    for row in program_sources:
        for unit,name,relative,keys in _ORIGINAL013_RESTORE_VALUE_DICTIONARIES:
            if(unit,name)==(row.unit,row.class_name):add(row.path+relative,keys)
        for unit,name,relative,arities in _ORIGINAL013_RESTORE_VALUE_SEQUENCES:
            if(unit,name)==(row.unit,row.class_name):sequence[row.path+relative]=set(arities)
        # Source literal dictionaries, not arbitrary receiver dictionaries.
        module=importlib.import_module('mujoco_metal.'+row.unit)
        with open(module.__file__)as file:tree=ast.parse(file.read())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name==row.class_name)
        for node in ast.walk(cls):
            if not isinstance(node,(ast.Assign,ast.AnnAssign)):continue
            targets=node.targets if isinstance(node,ast.Assign)else[node.target]
            value=node.value
            for target in targets:
                if not(isinstance(target,ast.Attribute)and isinstance(target.value,ast.Name)and target.value.id=='self'):continue
                path=row.path+(target.attr,)
                if isinstance(value,ast.Dict)and all(isinstance(k,ast.Constant)and type(k.value)is str for k in value.keys):
                    add(path,[k.value for k in value.keys])
                if isinstance(value,(ast.Tuple,ast.List))and all(isinstance(v,ast.Constant)for v in value.elts):
                    sequence.setdefault(path,set()).add(('tuple'if isinstance(value,ast.Tuple)else'list',len(value.elts)))
    for group,terms in pieces:
        base=('_state',)if group=='state'else()
        paths=[tuple(t.path)for t in terms.residents]+[tuple(v.path)for v in getattr(terms,'views',())]
        aliases=terms.aliases if group=='core'else getattr(terms,'exact_aliases',())
        for left,right in aliases:paths.extend((tuple(left),tuple(right)))
        for relative in paths:
            path=base+relative
            for index in range(1,len(path)):
                if path[:index]not in program_paths and type(path[index])is str:
                    add(path[:index],[path[index]])
        for view in getattr(terms,'views',()):
            if group=='nested'and view.path[:2]==('_smooth','_position_views'):
                path=('_smooth','_position_shapes',view.path[2])
                sequence[path]={('tuple',len(view.shape))}
                add(('_smooth','_position_shapes'),[view.path[2]])
    for root in('_smooth','_passive'):
        add((root,'_fk','_workspace','outputs'),['ntree'])
    sequence[('_integrator','_velocity_modes')]={('tuple',4)}
    for name in('tree_dofs','tree_bodies','tree_dof_length'):
        sequence[('_islands','partition',name)]={('list',int(model.ntree))}
    # Original pure HOST lowerers determine these metadata dictionaries. No
    # live receiver dictionary/array count determines membership or a bound.
    descriptor=lower_sensors(model)
    owned=sensor_owned_workspace_sizes(model,batch,CapacityLimits())
    add(('_sensors','_workspace_sizes'),sensor_workspace_sizes(descriptor,batch))
    add(('_sensors','_owned_workspace_sizes'),owned)
    tactile=int(mujoco.mjtSensor.mjSENS_TACTILE)
    sequence[('_sensors','_tactile_sensors')]={('list',int(np.count_nonzero(model.sensor_type==tactile)))}
    sensor=groups['sensors'];query_paths=[t.path for t in sensor.residents if t.path[:2]==('_sensors','_geometry_queries')]
    if query_paths:
        # Workspace sizes are source integer counts. Independent constructor
        # roots name all program allocation keys; dimensions never come from
        # actual live storage sizes.
        sizes={name.removeprefix('geometry_query.') for name in owned
               if name.startswith('geometry_query.')}
        add(('_sensors','_geometry_queries','workspace_sizes'),sizes)
        # make_sdf_resource_dims returns the fixed existing five-owner tuple.
        if any(path[2:3]==('_sdf_resource_dims',)for path in query_paths):
            sequence[('_sensors','_geometry_queries','_sdf_resource_owner')]={('tuple',5)}
    return dict(dictionaries={path:tuple(sorted(keys))for path,keys in dictionary.items()},
                sequences={path:tuple(sorted(values))for path,values in sequence.items()},
                source_complete=False,observed_graph_counts_as_bounds=False,
                operation_plan_published=False)


def validate_static_container(value,path,declarations):
    """Check one source-declared container header; never traverse or admit it."""
    if type(path)is not tuple:raise ValueError('container path must be a source tuple')
    if type(value)is dict:
        keys=declarations['dictionaries'].get(path)
        if keys is None or len(value)>len(keys) or any(type(k)is not str or k not in keys for k in value):
            raise ValueError('dictionary is outside the finite source declaration')
    elif type(value)in(tuple,list):
        tag='tuple'if type(value)is tuple else'list'
        if(tag,len(value))not in declarations['sequences'].get(path,()):
            raise ValueError('sequence is outside the source kind/cardinality declaration')
    else:raise ValueError('undeclared container type')
    return dict(header_validated=True,children_validated=False,operation_plan_published=False)


def validate_static_host_arrays(values,sources):
    """Validate independent ndarray extents/custody, without reading contents.

    Readonly constructor defaults and writable adopted defaults have the same
    zero logical extent; only actually writable arrays enter clone declarations.
    This is not a selector, callback, device, or allocator admission.
    """
    import numpy as np
    if type(values)is not dict or set(values)!={row.path for row in sources}:
        raise ValueError('HOST-array source path membership differs')
    if len({row.path for row in sources})!=len(sources):
        raise ValueError('duplicate HOST-array source declaration')
    seen=set();spans=[];writable=[];readonly=[]
    for row in sources:
        value=values[row.path]
        if (type(value)is not np.ndarray or tuple(value.shape)!=row.shape
                or value.dtype!=np.dtype(row.dtype) or not value.dtype.isnative
                or not value.flags.c_contiguous or value.nbytes!=row.bytes
                or id(value)in seen):
            raise ValueError('HOST-array source extent/type/identity differs')
        seen.add(id(value))
        if not value.flags.writeable:
            if not row.readonly_or_writable_default or row.bytes!=0:
                raise ValueError('source writable HOST-array became readonly')
            readonly.append(row.path)
            continue
        begin=int(value.ctypes.data);end=begin+row.bytes
        if row.bytes and any(begin<last and first<end for first,last in spans):
            raise ValueError('source-distinct HOST-array storage overlaps')
        if row.bytes:spans.append((begin,end))
        writable.append(row)
    return dict(writable_sources=tuple(writable),readonly_defaults=tuple(readonly),
                clone_payload_bytes=sum(row.bytes for row in writable),
                contents_read=False,selector_called=False,operation_plan_published=False)
