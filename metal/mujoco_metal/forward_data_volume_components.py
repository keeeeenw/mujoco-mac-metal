"""Pure source output-volume component; allocator/SDK peak is separate.

All quantities use immutable constructor capacities. This emits no Plan.
"""
def forward_data_volume(operation,*,batch,nv,nr,ncontacts,sdf_stage_controls,elliptic,passive_cold):
    for name,value in [('batch',batch),('nv',nv),('nr',nr),('ncontacts',ncontacts)]:
        if type(value)is not int or value<=0:raise ValueError(name)
    if type(sdf_stage_controls)is not int or sdf_stage_controls<0:raise ValueError('stage controls')
    b,nc=batch,ncontacts
    # int32 full + two casts + two int32 products + bool inversion + add.
    invalid_status_volume=(4+4+4+4+1+4+4)*b
    if operation=='forward_position':
        rows=[('original assembly-only materialized J: unused zeros plus stack',8*b*nr*nv),('original row epoch clone and bool ones',5*b),('original slot flag contiguous copy',4*b*nc),('original staged SDF five-int control outputs',20*sdf_stage_controls)]
    elif operation=='forward_velocity':
        rows=[('original invalid_row_status seven output intermediates',invalid_status_volume)]
        if passive_cold:rows.append(('original passive lazy force and damping derivative',8*b*nv))
    elif operation=='forward_actuation':rows=[]
    elif operation=='forward_acceleration':
        rows=[('original incoming velocity status comparison and where',5*b),('original invalid_row_status seven output intermediates',invalid_status_volume)]
    elif operation=='forward_constraint':
        rows=[('original W_regularized plus diagonal temporary',8*b*nr*nr),('original optimizer J unused zeros plus stack',8*b*nr*nv),('original independently materialized canonical J unused zeros plus stack',8*b*nr*nv),('original wrench binary outputs and stack',0 if elliptic else 64*b*nc),('original acceleration status comparison and where',5*b),('original invalid_row_status seven output intermediates',invalid_status_volume)]
    else:raise ValueError('unknown original forward operation')
    if any(type(v)is not int or v<0 or v>(1<<31)-1 for _,v in rows):raise ValueError('source extent')
    return tuple(rows)
