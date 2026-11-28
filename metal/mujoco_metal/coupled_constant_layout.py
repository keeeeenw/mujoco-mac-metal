"""Uninstalled coupled constant metadata component, not an admission hook.

Only source counts, dtypes and allocation groups are described here. Geometry
upload and the complete pair-cache retain their separate source-owned charges.
Constructor/queued replacement temporaries and all other owners remain open.
"""
from mujoco_metal.capacity import cp4_writer_trace_suffix_words


class ConstantChargeError(ValueError):
    pass

def coupled_constant_charge_plan(model, d, batch):
    limit=(1<<31)-1
    def count(name,value,minimum=0):
        # Do not silently truncate fractional metadata or accept booleans.
        if isinstance(value,bool)or int(value)!=value or int(value)<minimum:
            raise ConstantChargeError('invalid count: '+name)
        return int(value)
    b=count('batch',batch,1)
    counts={name:count(name,getattr(d,name))for name in
            ['nq','nv','njnt','neq','nr','nbody','ngeom','nsite','npairs','ncontacts_max','ntendon']}
    nq,nv,nj,ne,nr,nb,ng,ns,npair,nc,nt=(counts[n]for n in
            ['nq','nv','njnt','neq','nr','nbody','ngeom','nsite','npairs','ncontacts_max','ntendon'])
    for name in ['nq','nv','njnt','neq','nbody','ngeom','nsite','ntendon']:
        if count('model.'+name,getattr(model,name))!=counts[name]:
            raise ConstantChargeError('descriptor/model count mismatch: '+name)
    flex=getattr(d,'flex_contact_descriptor',None)
    nf=0 if flex is None else count('flex.slot_count',flex.slot_count)
    rows=[];new={};existing={};fields=set()
    def add(name,elements,dtype='float32',charges=None):
        elements=count(name,elements)
        if elements>limit:raise ConstantChargeError(name+' complete backing exceeds int32')
        if name in fields:raise ConstantChargeError('duplicate constant field')
        fields.add(name);width={'float32':4,'int32':4,'uint8':1}[dtype]
        if charges is None:charges=[('model.coupled.'+name,elements*width,'new')]
        if sum(size for _,size,_ in charges)!=elements*width:
            raise ConstantChargeError('charge components do not match backing: '+name)
        for charge,size,kind in charges:
            target=new if kind=='new'else existing
            if charge in new or charge in existing:raise ConstantChargeError('duplicate constant charge')
            target[charge]=size
        rows.append(dict(field=name,dtype=dtype,elements=elements,element_size=width,
                         bytes=elements*width,allocation=name,
                         charges=[dict(name=n,bytes=s,kind=k)for n,s,k in charges]))
    def old(name,elements,charge,dtype='float32'):
        add(name,elements,dtype,[(charge,elements*{'float32':4,'int32':4,'uint8':1}[dtype],'existing')])
    def size(name,expected,dtype):
        value=getattr(d,name)
        if int(value.size)!=expected or str(value.dtype)!=dtype:
            raise ConstantChargeError('descriptor upload shape/dtype drift: '+name)
        return expected
    add('joint_qposadr',max(nj,1),'int32');add('qpos0',max(nq,1))
    add('joint_dofadr',max(nj,1),'int32');add('joint_limited',max(nj,1),'uint8')
    add('joint_limit_params',3*max(nj,1))
    add('joint_sol_params',size('joint_sol_params',7*max(nj,1),'float32'))
    add('dof_frictionloss',max(nv,1))
    add('dof_invweight0',2*max(nv,1),charges=[
        ('model.coupled.dof_invweight0_high',4*max(nv,1),'new'),
        ('model.coupled.dof_invweight0_low',4*max(nv,1),'existing')])
    add('dof_sol_params',size('dof_sol_params',7*max(nv,1),'float32'))
    add('eq_obj',2*max(ne,1),'int32');add('eq_data',11*max(ne,1))
    old('eq_sol_params',14*max(ne,1),'model.coupled.eq_sol_params')
    for name in ['eq_type','eq_objtype','eq_rowadr']:add(name,max(ne,1),'int32')
    old('eq_rownum',max(ne,1),'model.coupled.eq_rownum','int32')
    add('row_velocity_scales',max(nr,1))
    old('row_velocity_scale_low',max(nr,1),'model.coupled.row_velocity_scale_low')
    add('geom_size',3*max(ng,1))
    # Exact constructor predicate; this only selects the source upload shape.
    from mujoco import mjtGeom
    plane, capsule, box = (int(mjtGeom.mjGEOM_PLANE),
                           int(mjtGeom.mjGEOM_CAPSULE), int(mjtGeom.mjGEOM_BOX))
    analytic=any({int(d.geom_type[a]),int(d.geom_type[c])}in({capsule,box},{plane,box})
                 for a,c in zip(d.geom1,d.geom2))
    old('geom_size_source',9*ng if analytic else 3,'model.coupled.geom_size_source')
    old('pair_margin_source',3*max(npair,1),'model.coupled.pair_margin_source')
    add('geom_type',max(ng,1),'int32');add('geom_rbound',max(ng,1))
    add('geom_bodyid',max(ng,1),'int32')
    for name in ['body_parentid','body_jntadr','body_jntnum']:add(name,size(name,nb,'int32'),'int32')
    add('jnt_type',max(nj,1),'int32');add('jnt_dofadr',max(nj,1),'int32')
    add('body_invweight0',4*nb,charges=[
        ('model.coupled.body_invweight0_high',8*nb,'new'),
        ('model.coupled.body_invweight0_low',8*nb,'existing')])
    add('site_bodyid',max(ns,1),'int32')
    for name in ['body_rootid','body_weldid','body_dofadr','body_dofnum']:add(name,nb,'int32')
    for name in ['dof_parentid','dof_bodyid','dof_jntid']:add(name,max(nv,1),'int32')
    add('pair_geoms',2*max(npair,1),'int32');add('pair_margin_gap',2*max(npair,1))
    add('pair_solref',2*max(npair,1));add('pair_solimp',5*max(npair,1))
    old('pair_const_lo',46*max(npair,1)+cp4_writer_trace_suffix_words(),'pair_const_lo')
    add('pair_condim',max(npair,1),'int32');add('pair_friction',5*max(npair,1))
    add('pair_solreffriction',2*max(npair,1))
    add('contact_friction',5*(nc+nf)if nf else 5*max(nc,1),charges=[
        ('model.coupled.contact_friction',20*(nc if nf else max(nc,1)),'new'),
        ('model.solver_flex_contact_friction',20*nf,'existing')])
    add('contact_solreffriction',2*max(nc,1))
    add('contact_condim',3*(nc+nf)if nf else 3*max(nc,1),'int32',charges=[
        ('model.coupled.contact_condim',12*(nc if nf else max(nc,1)),'new'),
        ('model.solver_flex_contact_condim',12*nf,'existing')])
    for name,width in [('ten_limited',1),('ten_range',2),('ten_margin',1),('ten_length0',1),
                       ('ten_invweight0',1),('ten_solref_lim',2),('ten_solimp_lim',5),
                       ('ten_frictionloss',1),('ten_solref_fri',2),('ten_solimp_fri',5)]:
        add(name,width*max(nt,1),'int32'if name=='ten_limited'else'float32')
    add('ten_length_map',size('ten_length_map',max(nt,1)*max(nq,1),'float32'))
    add('ten_moment_map',size('ten_moment_map',max(nt,1)*max(nv,1),'float32'))
    old('body_dims',6+b,'contact.body_dims','int32')
    old('solver_dims',22+6+max(nv,1)+10*nr+22+b,'solver_dims','int32')
    add('solver_params',7)
    prefix=10+(npair+1)+nc
    add('pair_contact_offsets_dims',prefix+1+b,'int32',[
        ('contact.pair_contact_offsets_prefix',4*prefix,'new'),
        ('pair_contact_world_mask_suffix',4*(1+b),'existing')])
    # These two fields alias the preceding complete backing and consume no
    # additional charge. Their independently addressed view ranges are explicit.
    views=[dict(field='c_dims',allocation='pair_contact_offsets_dims',dtype='int32',element_size=4,elements=10,offset=0),
           dict(field='pair_contact_offset',allocation='pair_contact_offsets_dims',dtype='int32',element_size=4,elements=npair+1,offset=10)]
    external=[dict(field='mesh_hull',dtype='float32',charge='collision_geometry_upload',scope='complete external geometry upload group'),
              dict(field='mesh_hull_info',dtype='int32',charge='collision_geometry_upload',scope='complete external geometry upload group'),
              dict(field='sdf_resource_dims',dtype='int32',elements=2,charge='persistent_pair_contact_cache',scope='component of complete cache group')]
    return dict(allocations=rows,views=views,externally_charged=external,
                new_named_charges=list(new.items()),existing_charge_components=list(existing.items()),
                new_bytes=sum(new.values()),packed_complete_elements=prefix+1+b,
                constructor_temporary_and_queue_lifetimes_covered=False,
                full_admission_eligible=False,native_launch_allowed=False)
