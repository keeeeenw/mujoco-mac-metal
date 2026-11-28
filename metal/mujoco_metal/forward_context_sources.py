"""Exact selected original forward record Tensor aliases and weak provenance.

Metadata only: no Tensor factories, value reads, completion, or device work.
This component does not issue an OperationPlan.
"""
from dataclasses import dataclass
from math import prod
import weakref

@dataclass(frozen=True)
class ForwardRecordReceipt:
    provider: object
    record: object
    stage: int
    leaves: tuple


def validate_forward_record(provider, sim, record, *, scope=None, prior=None, source_declarations=None, source_containers=None):
    import torch
    import mujoco
    from .forward_stages import ForwardStage, ForwardStageRecord
    from .operation_ownership import TorchBackingAdapter
    from .operation_source_plans import SourcePlanIncomplete
    def require(ok,label):
        if not ok:raise SourcePlanIncomplete('original forward source '+label)
    cc=sim._coupled_constraints;d=cc.descriptor;m=sim._mjmodel;state=sim._state
    b,nv,nr,nc=sim.batch_size,int(d.nv),int(d.nr),int(d.ncontacts_max)
    require(type(record)is ForwardStageRecord and record is sim._forward_stages._record and record.owner is sim,'record owner/type')
    fields={'owner','generation','epoch','token','qpos','mocap_pos','mocap_quat','input_tensors','input_versions','state_bindings','row_epochs','row_valid','stage','values'}
    require(set(vars(record))==fields,'record header fields')
    require(type(record.stage)is ForwardStage and ForwardStage.POS<=record.stage<=ForwardStage.CONSTRAINT,'stage')
    require(type(record.generation)is int and type(record.epoch)is int and type(record.token)is int and record.token>0,'counter types')
    require(record.mocap_pos is None and record.mocap_quat is None,'selected mocap inputs')
    require(type(record.values)is dict and set(record.values)=={s for s in ForwardStage if ForwardStage.POS<=s<=record.stage},'contiguous stage prefix')
    leaves=[];old={} if prior is None else dict(prior.leaves)
    def descriptor(path):
        rows=[]
        for group,terms in provider._pieces:
            if group=='state':continue
            rows.extend(t for t in terms.residents if t.path==path)
            rows.extend(t for t in getattr(terms,'views',()) if t.path==path)
        require(len(rows)==1,'independent constructor descriptor '+repr(path))
        return rows[0]
    source_owners={}
    for group,terms in provider._pieces:
        for term in tuple(terms.residents)+tuple(getattr(terms,'views',())):
            owner=state if group=='state'else sim
            for part in term.path:
                owner=owner[part]if type(owner)in(dict,list,tuple)else vars(owner)[part]
            existing=source_owners.get(id(owner))
            offset=getattr(term,'storage_offset',0)
            full=getattr(term,'backing_bytes',getattr(term,'payload_bytes',None))
            row=(weakref.ref(owner),term.shape,term.dtype,offset,full)
            if existing is not None:require(existing[1:]==row[1:],'constructor exact aliases disagree on source layout')
            source_owners[id(owner)]=row
    def owner_offset(owner,label):
        row=source_owners.get(id(owner))
        if row is None:
            require(owner is sim._passive._force or owner is sim._passive._damping_derivative,label+' source owner not constructor or declared lazy passive birth')
            require(tuple(owner.shape)==(b,nv)and owner.dtype==torch.float32 and owner.storage_offset()==0 and TorchBackingAdapter.observe(owner,placeholder=True)[1]==4*b*nv,label+' exact original lazy passive allocation')
            return 0
        ref,shape,dtype,offset,full=row
        require(ref()is owner and tuple(owner.shape)==shape and str(owner.dtype)=='torch.'+dtype and owner.storage_offset()==offset and TorchBackingAdapter.observe(owner,placeholder=True)[1]==full,label+' constructor owner source layout/extent')
        return offset
    def constructor_view(value,target,path,label):
        term=descriptor(path)
        tensor(value,term.shape,term.dtype,label,owner=target,exact=target,
               offset=getattr(term,'storage_offset',0),strides=None)

    ledger=vars(sim)['_original013_ownership']
    def keys(value,names,path):
        require(type(value)is dict and set(value)==set(names),path+' dictionary keys')
        if source_containers is not None:source_containers.append((value,tuple(names),path))
    def tensor(value,shape,dtype,path,*,owner=None,exact=None,offset=0,strides=None,fresh=None):
        require(isinstance(value,torch.Tensor)and tuple(value.shape)==tuple(shape)and str(value.dtype)=='torch.'+dtype and TorchBackingAdapter.canonical_device(value.device)=='mps:0',path+' dtype/shape/domain')
        require(not value.is_conj()and not value.is_neg(),path+' view flags')
        if exact is not None:require(value is exact,path+' exact Tensor alias')
        if strides is None:
            stride=1;compact=[]
            for size in reversed(shape):compact.append(stride);stride*=max(size,1)
            strides=tuple(reversed(compact))
        require(value.storage_offset()==offset and tuple(value.stride())==tuple(strides),path+' source view offset/strides')
        token,size,device=TorchBackingAdapter.observe(value,placeholder=True)
        custody=ledger._backings.get(token)
        require(custody is not None and custody['bytes']==size and custody['device']==device and (custody['resident']or custody['created']or custody['export']or custody['pending']or custody['borrows']),path+' backing custody')
        if owner is not None:require((token,size,device)==TorchBackingAdapter.observe(owner,placeholder=True),path+' exact source backing')
        if fresh is not None:
            if scope is not None:
                candidates=[scope.created_object(role)for role in fresh if any(r==role and index in scope._used for index,(r,_)in enumerate(scope._plan.creations))]
                if not any(v is value for v in candidates):
                    require(path in old and old[path]()is value,path+' prior fresh origin')
            else:require(path in old and old[path]()is value,path+' weak published fresh origin')
            require(size==prod(shape)*{'float32':4,'int32':4,'bool':1}[dtype],path+' exact fresh backing extent')
        if scope is None:require(path in old and old[path]()is value,path+' exact weak-published Tensor identity')
        if source_declarations is not None:
            compact=True;expected=1
            if prod(shape):
                for extent,stride in zip(reversed(shape),reversed(strides)):
                    if extent>1 and stride!=expected:compact=False
                    expected*=max(extent,1)
            gather=0 if compact else 8*len(shape)+4
            if not compact:require(len(shape)<=3,path+' source noncompact copy rank remains uncomposed')
            source_declarations.append((value,tuple(shape),dtype,'forward.'+path,gather))
        leaves.append((path,weakref.ref(value)))
    def compact(value,owner,shape,path,dtype='float32',exact=False):
        tensor(value,shape,dtype,path,owner=owner,exact=owner if exact else None,offset=owner_offset(owner,path))
    def poses(value,path):
        expected={}
        for kind,count in [('body',int(m.nbody)),('geom',int(m.ngeom)),('site',int(m.nsite)),('inertial',int(m.nbody))]:
            for quantity,width in [('pos',3),('quat',4)]:
                for residual in ['', '_low','_tail']:expected[kind+'_'+quantity+residual]=(b,count,width)
        for name in ['geom_xmat','geom_xmat_low','geom_xmat_tail']:expected[name]=(b,int(m.ngeom),9)
        for name in ['joint_anchor','joint_axis','joint_anchor_low','joint_anchor_tail','joint_axis_low','joint_axis_tail']:expected[name]=(b,int(m.njnt),3)
        keys(value,expected,path);out=sim._smooth._fk._workspace['outputs']
        for name,shape in expected.items():compact(value[name],out[name],shape,path+'.'+name)
    def cached_smooth(value,path):
        view=sim._smooth._position_views
        # Constructor source views are already independently typed and bounded.
        # Actual source position_context has exactly these selected fields.
        names={'poses','root_com','cdof','pose_status','source_rigid','mass_matrix','mass_matrix_low','_local_inertia','_capture','_owner','_epoch'}
        keys(value,names,path);require(value['_owner']is sim._smooth and type(value['_capture'])is int and type(value['_epoch'])is int,path+' source owner/epochs')
        pk={term.path[2].split('.',1)[1]for group,terms in provider._pieces if group!='state'for term in getattr(terms,'views',())if term.path[:2]==('_smooth','_position_views')and term.path[2].startswith('poses.')};keys(value['poses'],pk,path+'.poses')
        for name in pk:
            target=view['poses.'+name];constructor_view(value['poses'][name],target,('_smooth','_position_views','poses.'+name),path+'.poses.'+name)
        for name in ['root_com','cdof','pose_status','source_rigid','mass_matrix','mass_matrix_low','_local_inertia']:
            source='local_inertia'if name=='_local_inertia'else name;target=view[source];constructor_view(value[name],target,('_smooth','_position_views',source),path+'.'+name)
    def cached_coupled(value,path):
        keys(value,['_owner','_epoch','_eq_jdot_inputs_valid','position_context','surface_velocity','extra_aref'],path)
        require(value['_owner']is cc and type(value['_epoch'])is int and type(value['_eq_jdot_inputs_valid'])is bool,path+' owner/epochs')
        for name,source,shape in [('position_context','position_context',(b,nr,5)),('surface_velocity','position_surface_velocity',(b,nr)),('extra_aref','position_extra_aref',(b,nr))]:compact(value[name],cc._workspace[source],shape,path+'.'+name)
    def context(value,path):
        keys(value,['smooth','coupled','_owner','_epoch','_generation'],path);require(value['_owner']is sim and type(value['_epoch'])is int and type(value['_generation'])is int,path+' owner/epochs');cached_smooth(value['smooth'],path+'.smooth');cached_coupled(value['coupled'],path+'.coupled')
    def dynamics(value,path,*,velocity=False):
        names=['source_rigid','qfrc_bias','qfrc_bias_low','pose_status','poses','cvel','root_com','cdof','cdof_dot','mass_matrix','mass_matrix_low']
        keys(value,names,path);poses(value['poses'],path+'.poses');w=sim._smooth._workspace
        for name,source,shape in [('qfrc_bias','bias',(b,nv)),('qfrc_bias_low','bias_low',(b,nv)),('cvel','cvel',(b,int(m.nbody),6)),('cdof_dot','cdof_dot',(b,nv,6))]:compact(value[name],w[source],shape,path+'.'+name)
        if velocity:
            cached=sim._smooth._position_views
            for name in ['root_com','cdof','pose_status','source_rigid','mass_matrix','mass_matrix_low']:
                target=cached[name];constructor_view(value[name],target,('_smooth','_position_views',name),path+'.'+name)
        else:
            for name,source,shape in [('root_com','root_com',(b,int(m.nbody),3)),('cdof','cdof',(b,nv,6)),('mass_matrix','mass',(b,nv,nv)),('mass_matrix_low','mass_low',(b,nv,nv))]:compact(value[name],w[source],shape,path+'.'+name)
            compact(value['pose_status'],w['pose_status'],(b,),path+'.pose_status','int32',True)
            target=sim._smooth._source_rigid.position_packet
            constructor_view(value['source_rigid'],target,('_smooth','_source_rigid','position_packet'),path+'.source_rigid')
    compact(record.qpos,state._qpos,(b,int(m.nq)),'record.qpos',exact=True)
    tensor(record.row_epochs,(b,),'int32','record.row_epochs',fresh=['forward.record.row_epochs'])
    tensor(record.row_valid,(b,),'bool','record.row_valid',fresh=['forward.record.row_valid'])
    input_names=['qpos']+(['qvel']if record.stage>=ForwardStage.VEL else[])
    keys(record.input_tensors,input_names,'record.input_tensors');keys(record.input_versions,input_names,'record.input_versions');keys(record.state_bindings,input_names,'record.state_bindings')
    for name in input_names:
        target=getattr(state,'_'+name);require(record.input_tensors[name]is target and record.state_bindings[name]=='_'+name and type(record.input_versions[name])is int,'captured '+name+' header')
    for stage,payload in record.values.items():
        path='record.'+stage.name
        require(payload.get('row_valid')is record.row_valid,path+' row mask alias')
        if stage==ForwardStage.POS:
            keys(payload,['dynamics','poses','context','awake_lists','energy_pos','exact_impedance_status','row_valid'],path);dynamics(payload['dynamics'],path+'.dynamics');require(payload['poses']is payload['dynamics']['poses'],path+' pose dictionary alias');context(payload['context'],path+'.context');require(all(payload[k]is None for k in ['awake_lists','energy_pos','exact_impedance_status']),path+' selected optional values')
        elif stage==ForwardStage.VEL:
            keys(payload,['dynamics','qfrc_bias','qfrc_passive','passive_damping','tendon_damping','spatial_damping','qvel','position_context','status','energy_vel','row_valid'],path);dynamics(payload['dynamics'],path+'.dynamics',velocity=True);require(payload['qfrc_bias']is payload['dynamics']['qfrc_bias']and payload['position_context']is record.values[ForwardStage.POS]['context'],path+' exact reused dictionaries')
            compact(payload['qfrc_passive'],sim._forward_stage_passive_force,(b,nv),path+'.qfrc_passive',exact=True)
            compact(payload['passive_damping'],sim._passive._damping_derivative,(b,nv),path+'.passive_damping',exact=True)
            compact(payload['qvel'],state._qvel,(b,nv),path+'.qvel',exact=True)
            require(all(payload[k]is None for k in ['tendon_damping','spatial_damping','energy_vel']),path+' selected optional values');tensor(payload['status'],(b,),'int32',path+'.status',fresh=['forward.velocity.status'])
        elif stage==ForwardStage.ACT:
            keys(payload,['qfrc_actuator','status','actuator_result','native_actuator_output','act_dot','control','time','row_valid'],path)
            for name,target,shape in [('qfrc_actuator',sim._forward_stage_actuator_force,(b,nv)),('time',state._time,(b,))]:compact(payload[name],target,shape,path+'.'+name,exact=True)
            require(int(m.nu)==0,path+' selected empty-control source')
            tensor(payload['control'],(b,0),'float32',path+'.control',fresh=['forward.actuation.control'])
            require(all(payload[k]is None for k in ['status','actuator_result','native_actuator_output','act_dot']),path+' selected optional values')
        elif stage==ForwardStage.ACC:
            keys(payload,['qfrc_smooth','qacc_smooth','qacc_low','status','row_valid'],path)
            compact(payload['qfrc_smooth'],sim._rhs,(b,nv),path+'.qfrc_smooth',exact=True)
            compact(payload['qacc_smooth'],sim._solver._solution,(b,nv),path+'.qacc_smooth')
            compact(payload['qacc_low'],sim._solver._solution_low,(b,nv),path+'.qacc_low')
            tensor(payload['status'],(b,),'int32',path+'.status',fresh=['forward.acceleration.status'])
        else:
            from .operation_source_plans import _original013_query_field_schema
            schema=_original013_query_field_schema(b,nv,nr,nc,int(m.nbody),int(m.ntree),int(d.nr_joint),int(d.cone_type))
            rule={name:(shape,dtype)for name,shape,dtype,role,gather in schema if name not in ('mass_matrix','mass_matrix_low')}
            keys(payload,set(rule)|{'position_context','canonical_rows','canonical_descriptor','row_valid'},path)
            require(payload['position_context']is record.values[ForwardStage.POS]['context']['coupled']and payload['canonical_descriptor']is d,path+' exact context/descriptor alias')
            views=provider._original013_forward_return_view_sources(m,d,b,nv,nr,nc)
            def field(value,name,label,*,canonical=False):
                shape,dtype=rule[name]
                fresh_roles={'W_regularized':['coupled.return.W_regularized'], 'J':['forward.constraint.canonical_J']if canonical else['coupled.return.J'], 'status':['forward.constraint.status']}
                if name=='contact_wrench'and int(d.cone_type)!=int(mujoco.mjtCone.mjCONE_ELLIPTIC):fresh_roles[name]=['coupled.return.contact_wrench']
                if name in fresh_roles:
                    tensor(value,shape,dtype,label,fresh=fresh_roles[name]);return
                if name in views:
                    src,owner_shape,owner_dtype,owner_bytes,_,_,offset,strides=views[name];owner=sim
                    for part in src:owner=owner[part]if type(owner)in(dict,list,tuple)else vars(owner)[part]
                    require(TorchBackingAdapter.observe(owner,placeholder=True)[1]==owner_bytes,label+' declared whole backing')
                    tensor(value,shape,dtype,label,owner=owner,offset=offset,strides=strides);return
                direct={'qacc':(cc._workspace['out_acc'],0),'qacc_low':(cc._workspace['out_acc'],b*nv),'qfrc_constraint':(cc._workspace['out_force'],0),'contact_jacobian':(cc._workspace['contact_jacobian'],0),'contact_friction':(cc._constants['contact_friction'],0),'contact_condim':(cc._constants['contact_condim'],0)}
                require(name in direct,label+' source field rule absent')
                owner,offset=direct[name];tensor(value,shape,dtype,label,owner=owner,offset=owner_offset(owner,label)+offset)
            for name in rule:field(payload[name],name,path+'.'+name)
            canonical=payload['canonical_rows'];names={'J_packed','jacobian_layout','jacobian_pattern','R','ar','ar_low','rhs','row_impedance','lambda','lo','hi','active','J','contact_friction','contact_condim','contact_mask','contact_distance','contact_velocity','contact_reference','contact_impedance','contact_normal','contact_tangent1','contact_tangent2','contact_position','contact_jacobian'}
            keys(canonical,names,path+'.canonical_rows')
            require(canonical['J_packed']is cc._workspace['workspace_J']and canonical['jacobian_layout']is cc._jacobian_layout and canonical['jacobian_pattern']is cc._jacobian_pattern,path+' exact canonical packed descriptor aliases')
            constructor_view(canonical['J_packed'],cc._workspace['workspace_J'],('_coupled_constraints','_workspace','workspace_J'),path+'.canonical_rows.J_packed')
            for name in names-{'J_packed','jacobian_layout','jacobian_pattern','active','row_impedance'}:field(canonical[name],name,path+'.canonical_rows.'+name,canonical=True)
            field(canonical['row_impedance'],'rhs',path+'.canonical_rows.row_impedance',canonical=True)
            tensor(canonical['active'],(b,nr),'float32',path+'.canonical_rows.active',owner=cc._workspace['workspace_debug'],offset=nr*nr+6*nr,strides=(cc._debug_stride,1))
    if prior is not None:
        require(type(prior)is ForwardRecordReceipt and prior.provider()is provider and prior.record()is record,'weak receipt owner/record')
    return tuple(leaves)
