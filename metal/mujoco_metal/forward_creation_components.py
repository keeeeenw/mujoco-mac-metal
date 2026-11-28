"""Source-derived fresh returned/backing slots for selected original forward stages.

Pure HOST metadata. This component is not a whole Plan or native eligibility.
"""
from math import prod

def forward_creation_rows(operation, *, batch, nv, nr, ncontacts, sdf_stage_controls, elliptic, passive_cold):
    counts=(batch,nv,nr,ncontacts)
    if any(type(x)is not int or x<=0 for x in counts):
        raise ValueError('positive original dense stage capacities required')
    if type(sdf_stage_controls)is not int or sdf_stage_controls<0 or type(elliptic)is not bool or type(passive_cold)is not bool:
        raise ValueError('source route flags required')
    rows=[]
    def add(role,shape,dtype):
        width={'float32':4,'int32':4,'bool':1}[dtype]
        elements=prod(shape)
        if elements>(1<<31)-1 or width*elements>(1<<31)-1:
            raise ValueError('source layout exceeds signed int32')
        rows.append((role,width*elements,(shape,dtype,'mps:0')))
    if operation=='forward_position':
        for _ in range(sdf_stage_controls):add('sdf.stage.control',(5,),'int32')
        add('forward.position.J',(batch,nr,nv),'float32')
        add('forward.record.row_epochs',(batch,),'int32')
        add('forward.record.row_valid',(batch,),'bool')
    elif operation=='forward_velocity':
        if passive_cold:
            add('passive.lazy._force',(batch,nv),'float32')
            add('passive.lazy._damping_derivative',(batch,nv),'float32')
        add('forward.velocity.status',(batch,),'int32')
    elif operation=='forward_actuation':
        # Original selected model nu=0 still returns a fresh clone Tensor.
        add('forward.actuation.control',(batch,0),'float32')
    elif operation=='forward_acceleration':
        add('forward.acceleration.status',(batch,),'int32')
    elif operation=='forward_constraint':
        add('coupled.return.W_regularized',(batch,nr,nr),'float32')
        add('coupled.return.J',(batch,nr,nv),'float32')
        if not elliptic:add('coupled.return.contact_wrench',(batch,ncontacts,6),'float32')
        add('forward.constraint.canonical_J',(batch,nr,nv),'float32')
        add('forward.constraint.status',(batch,),'int32')
    else:raise ValueError('unknown original forward source stage')
    return tuple(rows)
