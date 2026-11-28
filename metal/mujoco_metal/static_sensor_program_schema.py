"""Independent finite program-field upper for lifecycle source composition.

This emits declarations, not an admissible selector. Exact values, source
bindings, aliases, containers and writable HOST arrays remain separate proofs.
"""
from dataclasses import dataclass
import ast, dataclasses, importlib


@dataclass(frozen=True)
class ProgramSource:
    path: tuple
    unit: str
    class_name: str
    nullable: bool
    field_upper: tuple


def _source_fields(unit, class_name, constructor_paths):
    module = importlib.import_module('mujoco_metal.' + unit)
    cls = getattr(module, class_name)
    with open(module.__file__) as file:
        tree = ast.parse(file.read())
    source = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    names = {n.attr for n in ast.walk(source) if isinstance(n, ast.Attribute)
             and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)
             and n.value.id == 'self'}
    for n in ast.walk(source):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'setattr'
                and len(n.args) >= 2 and isinstance(n.args[0], ast.Name)
                and n.args[0].id == 'self' and isinstance(n.args[1], ast.Constant)
                and type(n.args[1].value) is str):
            names.add(n.args[1].value)
    if dataclasses.is_dataclass(cls):
        names.update(field.name for field in dataclasses.fields(cls))
    # Dynamic setattr tensor/view fields are independently named by the
    # constructor source terms; receiver vars/observed volumes never size this.
    names.update(path[0] for path in constructor_paths if path and type(path[0]) is str)
    return tuple(sorted(names))


def static_sensor_program_sources(context, pieces):
    from mujoco_metal.operation_source_plans import (
        _ORIGINAL013_RESTORE_PROGRAM_SITES, _ORIGINAL013_RESTORE_PROGRAM_FIELDS)
    if type(context) is not dict:
        raise ValueError('program source context must be a mapping')
    flags = dict(context['selection_metadata'])
    counts = dict(context['model_counts'])
    lowering = dict(context['lowering_counts'])
    if (flags.get('coupled_constraints') is not False or counts['nq'] != 0 or
            counts['nv'] != 0 or lowering['nr'] != 0 or flags.get('sensor_query') is not True or
            flags.get('raw_sensor_replacement') is not False):
        raise ValueError('static geometry sensor source selection differs')
    declarations = {(unit, name): tuple(fields)
                    for unit, name, fields in _ORIGINAL013_RESTORE_PROGRAM_FIELDS}
    sites = [ProgramSource(tuple(path), unit, name, nullable, declarations[unit, name])
             for path, unit, name, nullable in _ORIGINAL013_RESTORE_PROGRAM_SITES
             if path[:1] not in (('_coupled_constraints',), ('_active_contact_link_workspace',))]
    sensor = dict(pieces)['sensors']
    paths = [tuple(term.path) for term in sensor.residents]
    paths += [tuple(view.path) for view in sensor.views]
    for left, right in sensor.exact_aliases:
        paths.extend((tuple(left), tuple(right)))
    additions = [(('_sensors',), 'sensors', 'SensorProgram'),
                 (('_sensors', 'descriptor'), 'sensors', 'SensorDescriptor')]
    if any(path[:2] == ('_sensors', '_geometry_queries') for path in paths):
        additions.append((('_sensors', '_geometry_queries'), 'geometry_queries', 'GeometryQueryProgram'))
    for prefix, unit, name in additions:
        relative = [path[len(prefix):] for path in paths if path[:len(prefix)] == prefix]
        fields = _source_fields(unit, name, relative)
        if not fields:
            raise ValueError('missing independent source class fields')
        sites.append(ProgramSource(prefix, unit, name, False, fields))
    # One object is retained through both original names; the later graph
    # validator must verify this identity before selector traversal.
    return tuple(sites), ((('_raw_sensor_program',), ('_sensors',)),)


def validate_program_field_membership(source, *, actual_class_name, actual_fields):
    expected = 'mujoco_metal.' + source.unit + '.' + source.class_name
    if actual_class_name != expected or type(actual_fields) is not tuple:
        raise ValueError('static program source class/field schema differs')
    if (len(actual_fields) > len(source.field_upper) or len(set(actual_fields)) != len(actual_fields)
            or any(type(key) is not str or key not in source.field_upper for key in actual_fields)):
        raise ValueError('static program fields exceed independent source upper')
    return dict(source_complete=False, exact_field_name_upper_checked=True,
                source_attribute_upper=len(source.field_upper),
                field_values_containers_callbacks_and_aliases_validated=False,
                operation_plan_published=False)
