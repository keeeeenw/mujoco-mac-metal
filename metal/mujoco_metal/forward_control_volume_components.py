"""Generated from frozen original source CFG/control-site upper envelopes.

Source output/control volume only; not an allocator/SDK peak certificate.
"""
COEFFICIENTS = {'position': (10692, 28), 'velocity': (4308, 0), 'actuation': (1112, 0), 'acceleration': (2964, 0), 'constraint': (4556, 0)}

def forward_control_volume(operation,*,cache_rule_count,elliptic,paired_rows):
    if type(cache_rule_count)is not int or cache_rule_count<0 or type(elliptic)is not bool or type(paired_rows)is not bool:
        raise ValueError('independent source shape families/route flags required')
    phase=operation.removeprefix('forward_')
    constant,per_rule=COEFFICIENTS[phase]
    rows=[('original transitive indexed/fill/rank<=3 copy helper envelope',constant+per_rule*cache_rule_count)]
    if phase=='position':rows.append(('original bool ones factory scalar source upper',8))
    if phase in ('velocity','acceleration','constraint'):rows.append(('original new_full int32 status scalar source upper',8))
    if phase in ('acceleration','constraint'):rows.append(('original scalar status equality operand',8))
    if phase=='acceleration':rows.append(('three original masked TwoSum scalar comparison operands',3*8))
    if phase=='constraint'and not elliptic:rows.append(('five original strided wrench difference/product controls',10*(4*8*2+4*4)))
    return tuple(rows)
