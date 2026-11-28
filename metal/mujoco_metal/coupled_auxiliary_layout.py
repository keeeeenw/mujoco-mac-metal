"""Uninstalled source counts for previously omitted coupled auxiliary owners.

This is resident metadata only. It does not admit replacement overlap,
constructor temporaries, pending backend/error owners or whole operations.
"""
class AuxiliaryChargeError(ValueError):
    pass

def coupled_auxiliary_charge_plan(model, d, batch):
    import operator
    import numpy as np
    from mujoco_metal.active_contact_links import equality_tree_links
    limit=(1<<31)-1
    def count(name,value,minimum=0):
        if isinstance(value,(bool,np.bool_)):
            raise AuxiliaryChargeError('invalid integer count: '+name)
        try:value=operator.index(value)
        except TypeError:raise AuxiliaryChargeError('invalid integer count: '+name)from None
        if value<minimum or value>limit:
            raise AuxiliaryChargeError('count outside Metal int32 range: '+name)
        return int(value)
    b=count('batch',batch,1);npair=count('npairs',d.npairs)
    nc=count('ncontacts_max',d.ncontacts_max);neq=count('neq',d.neq)
    if neq!=count('model.neq',model.neq):
        raise AuxiliaryChargeError('descriptor/model neq mismatch')
    eq_trees,eq_ids=equality_tree_links(model)
    L=count('equality_links',eq_trees.shape[0])
    if eq_trees.shape!=(L,2)or eq_ids.shape!=(L,):
        raise AuxiliaryChargeError('equality link metadata shape drift')
    eq0=np.asarray(d.eq_active0,dtype=np.int32)
    if eq0.ndim!=1:
        raise AuxiliaryChargeError('equality_active0 must have shape [neq]')
    # Exactly the ActiveContactLinkWorkspace constructor sentinel rule.
    if eq0.size==1 and eq0[0]==0 and L==0:eq0=eq0[:0]
    E=count('effective_equality_count',eq0.size)
    if eq_ids.size and (np.any(eq_ids<0)or np.any(eq_ids>=E)):
        raise AuxiliaryChargeError('equality activity ids reference absent equality')
    flex=getattr(d,'flex_contact_descriptor',None)
    F=0 if flex is None else count('flex.link_capacity',flex.link_capacity)
    C=count('active_link_capacity',max(npair+L+F,1),1)
    rows=[];names=set()
    def add(name,elements,path,formula):
        n=count(name,elements)
        charge='coupled.auxiliary.'+name
        if charge in names:raise AuxiliaryChargeError('duplicate auxiliary charge')
        names.add(charge)
        rows.append(dict(name=name,charge=charge,dtype='int32',element_size=4,
                         elements=n,bytes=4*n,path=path,source_formula=formula))
    add('pair_contact_status_dims',2+b,['_pair_contact_status_dims'],'2+B')
    add('pair_contact_jclear_dims',4+b,['_pair_contact_jclear_dims'],'4+B')
    add('empty_compaction_map',1,['_empty_compaction_map'],'1')
    add('empty_eq_active',0,['_empty_eq_active'],'B*0')
    add('position_cache_eq_active',max(b*max(neq,1),1),['_workspace','position_cache_eq_active'],'max(B*max(neq,1),1)')
    for field,n,formula in [
        ('packed_to_logical',b*nc,'B*ncontacts'),
        ('logical_to_packed',b*nc,'B*ncontacts'),
        ('active_count',b,'B'),('overflow',b,'B')]:
        add('empty_slot_map_'+field,n,['_empty_slot_map',field],formula)
    for field,n,formula in [
        ('pair_contact_offset',npair+1,'npairs+1'),
        ('pair_trees',2*npair,'2*npairs'),
        ('equality_trees',2*L,'2*equality_links'),
        ('equality_activity_ids',L,'equality_links'),
        ('equality_active0',E,'effective_neq after source sentinel trim'),
        ('equality_active_default',b*E,'B*effective_neq'),
        ('links',b*C*2,'B*max(npairs+equality_links+flex_link_capacity,1)*2'),
        ('overflow',b,'B'),('dims',7+b,'7+B'),('_world_mask',b,'B')]:
        add('active_links_'+field,n,['_active_contact_link_workspace',field],formula)
    return dict(allocations=rows,new_named_charges=[(r['charge'],r['bytes'])for r in rows],
                new_bytes=sum(r['bytes']for r in rows),
                source_counts=dict(batch=b,npairs=npair,ncontacts=nc,neq=neq,
                                   equality_links=L,effective_neq=E,
                                   flex_link_capacity=F,active_link_capacity=C),
                replacement_overlap_constructor_queue_error_external_lifetimes_covered=False,
                full_admission_eligible=False,native_launch_allowed=False)
