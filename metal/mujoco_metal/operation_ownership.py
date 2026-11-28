"""Private original013 operation ownership implementation; NOT activated.

The source plan provider is deliberately separate: it must supply reviewed
complete source plans before this module may be bound to a producing package.
No operation infers coverage, a new budget, or completion from Python return.
"""
from dataclasses import dataclass, replace, field
from types import MappingProxyType
import weakref

_ORIGINAL013_AUTHORITY_KEY = "original013_current_authority"
hash(_ORIGINAL013_AUTHORITY_KEY)

class OwnershipError(RuntimeError):
    pass

@dataclass(frozen=True)
class OperationPlan:
    source_seal: str
    operation: str
    creations: tuple
    additional_bytes: int
    reservation_device: str
    children: tuple = ()
    completion: str = 'deferred'
    transfers: tuple = ()
    lifecycle_capture: object = field(default=None, compare=False, repr=False, hash=False)
    lifecycle_births: tuple = ()
    creation_layouts: tuple = ()
    restore_checked_staging: object = None

    def __post_init__(self):
        if not isinstance(self.operation, str) or not self.operation:
            raise OwnershipError('source operation name required')
        if type(self.creations) is not tuple or type(self.children) is not tuple:
            raise OwnershipError('source plans must be immutable tuples')
        if any((type(row) is not tuple or len(row) != 2 for row in self.creations + self.children)):
            raise OwnershipError('invalid immutable plan row')
        if not isinstance(self.source_seal, str) or len(self.source_seal) != 64:
            raise OwnershipError('operation requires producing-source seal')
        if any((c not in '0123456789abcdef' for c in self.source_seal)):
            raise OwnershipError('invalid producing-source seal')
        if type(self.reservation_device) is not str or self.reservation_device not in ('cpu', 'mps:0'):
            raise OwnershipError('exact original source reservation device required')
        if type(self.additional_bytes) is not int or self.additional_bytes < 0:
            raise OwnershipError('invalid complete source reservation')
        for role, size in self.creations:
            if not isinstance(role, str) or not role or type(size) is not int or (size < 0):
                raise OwnershipError('invalid source creation slot')
        if type(self.creation_layouts) is not tuple or len(self.creation_layouts) != len(self.creations):
            raise OwnershipError('every source creation requires its original layout/domain')
        widths = {'bool': 1, 'uint8': 1, 'int32': 4, 'float32': 4, 'int64': 8, 'float64': 8}
        for (_, size), layout in zip(self.creations, self.creation_layouts):
            if type(layout) is not tuple or len(layout) != 3:
                raise OwnershipError('invalid immutable source creation layout')
            shape, dtype, device = layout
            if type(shape) is not tuple or any(type(n) is not int or n < 0 for n in shape) or type(dtype) is not str or dtype not in widths or type(device) is not str or device not in ('cpu', 'mps:0'):
                raise OwnershipError('invalid source creation shape/dtype/domain')
            elements = 1
            for n in shape:
                elements *= n
            if elements * widths[dtype] != size:
                raise OwnershipError('source creation layout differs from reserved payload')
        # HOST/other-domain slots retain exact payload/layout ownership;
        # the unchanged device budget follows only this source ledger domain.
        creation_device_bytes = sum(size for (_, size), (_, _, device) in zip(self.creations, self.creation_layouts) if device == self.reservation_device)
        if creation_device_bytes > self.additional_bytes:
            raise OwnershipError('creation slots exceed complete reservation')
        if self.restore_checked_staging is not None:
            frame = self.restore_checked_staging
            if self.operation != 'restore' or type(frame) is not tuple or len(frame) != 2 or frame[0] != 'original013-restore-checked-staging-v1' or type(frame[1]) is not tuple:
                raise OwnershipError('restore checked certificate requires exact source tuple')
            def primitive(value):
                if type(value) is tuple:
                    for item in value:primitive(item)
                elif type(value) not in (str,int,bool,type(None)):
                    raise OwnershipError('restore checked certificate is not immutable metadata')
            primitive(frame[1])
        if self.operation == 'restore' and self.restore_checked_staging is None:
            raise OwnershipError('complete restore requires prior checked-stage source certificate')
        if self.lifecycle_capture is not None:
            frame = self.lifecycle_capture
            if self.operation not in ('reset', 'restore') or type(frame) is not tuple or len(frame) != 3 or type(frame[0]) is not str or frame[0] != 'original013-lifecycle-capture-v3' or type(frame[1]) is not tuple or type(frame[2]) is not tuple:
                raise OwnershipError('invalid operation-owned lifecycle source frame')
            def check_signature(value):
                if type(value) is tuple:
                    for item in value:
                        check_signature(item)
                elif type(value) not in (str, int, bool, type(None)):
                    raise OwnershipError('lifecycle source signature is not immutable primitive data')
            check_signature(frame[2])
        if type(self.lifecycle_births) is not tuple or self.lifecycle_births and self.operation != 'restore':
            raise OwnershipError('lifecycle source births require original restore')
        birth_fields, birth_roles = set(), set()
        for row in self.lifecycle_births:
            if type(row) is not tuple or len(row) not in (3, 7) or type(row[0]) is not str or type(row[1]) is not str or not row[1].startswith('_energy') or row[1] in birth_fields:
                raise OwnershipError('invalid or duplicate lifecycle energy birth field')
            birth_fields.add(row[1])
            if row[0] == 'literal':
                if len(row) != 3 or row[1] != '_energy_flex_row_count' or type(row[2]) is not int or not 0 <= row[2] <= (1 << 31) - 1:
                    raise OwnershipError('invalid lifecycle source literal')
            elif row[0] == 'tensor':
                if len(row) != 7:
                    raise OwnershipError('invalid lifecycle Tensor declaration')
                _, name, role, shape, dtype, device, size = row
                if type(role) is not str or role != 'constructor.energy.' + name or role in birth_roles or type(shape) is not tuple or any(type(n) is not int or n < 0 for n in shape) or dtype not in ('float32', 'int32') or device not in ('mps', 'cpu'):
                    raise OwnershipError('invalid lifecycle source role/layout')
                birth_roles.add(role)
                elements = 1
                for n in shape:
                    elements *= n
                if elements > (1 << 31) - 1 or type(size) is not int or size != 4 * elements or sum(1 for r, n in self.creations if r == role and n == size) != 1 or sum(1 for r, n in self.creations if r == role) != 1:
                    raise OwnershipError('lifecycle birth lacks exact prior creation reservation')
                birth_index = next(i for i, (r, _) in enumerate(self.creations) if r == role)
                birth_domain = 'cpu' if device == 'cpu' else 'mps:0'
                if self.creation_layouts[birth_index] != (shape, dtype, birth_domain):
                    raise OwnershipError('lifecycle birth differs from prior source creation layout/domain')
            else:
                raise OwnershipError('unknown lifecycle source birth kind')
        if self.operation in ('reset', 'restore') and self.lifecycle_capture is None:
            raise OwnershipError('complete lifecycle source selection required before admission')
        if self.lifecycle_capture is not None and (len(self.lifecycle_capture[2]) != 6 or self.lifecycle_capture[2][-1] != ()):
            raise OwnershipError('original lifecycle frame must retain complete root before-image')
        if self.completion not in ('deferred', 'query_final_sync'):
            raise OwnershipError('unknown original source completion policy')
        if type(self.transfers) is not tuple or any((type(v) is not tuple or len(v) != 2 or (not isinstance(v[0], str)) or (not v[0]) or (v[1] not in ('resident', 'export')) for v in self.transfers)):
            raise OwnershipError('invalid original source transfer obligations')
        if len({v[0] for v in self.transfers}) != len(self.transfers):
            raise OwnershipError('duplicate original source transfer site')
        edges = [edge for edge, child in self.children]
        if len(edges) != len(set(edges)):
            raise OwnershipError('duplicate source child edge')
        if any((not isinstance(plans, tuple) or not plans or any((not isinstance(child, OperationPlan) or child.source_seal != self.source_seal or child.reservation_device != self.reservation_device for child in plans)) for _, plans in self.children)):
            raise OwnershipError('child plan has a different producing source')
        child_bytes = sum((child.additional_bytes for _, plans in self.children for child in plans))
        if creation_device_bytes + child_bytes > self.additional_bytes:
            raise OwnershipError('parent does not reserve all original child invocations')

@dataclass(frozen=True)
class PreparedAdoption:
    source_seal: str
    provider: object
    owner_ref: object
    mappings: tuple = ()
    resident_roots: tuple = ()

    def __post_init__(self):
        if not callable(self.provider) or not isinstance(self.owner_ref, weakref.ReferenceType) or type(self.mappings) is not tuple or (type(self.resident_roots) is not tuple) or any((type(x) is not tuple or len(x) != 2 or (not isinstance(x[0], str)) or (not x[0]) for x in self.mappings)):
            raise OwnershipError('invalid immutable source adoption receipt')

class OwnershipLedger:
    """Per-simulation reservations and stable weak backing extents.

    `observe` returns (owned weak-storage handle, full extent, device).
    It may inspect metadata only; no numerical values, clones, sync or GC.
    `live` resolves a weak-storage handle to (extent,device), or None.
    The exact implementations and source-plan provider need producing review.
    """

    def __init__(self, sim, *, source_seal, budget_bytes, device, plan_source, observe, live):
        if type(budget_bytes) is not int or budget_bytes < 0:
            raise OwnershipError('invalid unchanged Limits budget')
        self._sim = weakref.ref(sim)
        self._seal = source_seal
        if not isinstance(device, str) or not device:
            raise OwnershipError('canonical accounting device required')
        self._device = device
        self._budget = budget_bytes
        self._plan_source = plan_source
        self._observe = observe
        self._live = live
        self._backings = {}
        self._pending = {}
        self._serial = 0
        self._authority = {}
        self._authority_get = self._authority.get
        self._authority_claim = self._authority.setdefault
        self._authority_pop = self._authority.pop

    def operation(self, sim, name, *, inputs, parent=None, parent_edge=None):
        if self._sim() is not sim:
            raise OwnershipError('operation belongs to a different simulation')
        return Operation(self, name, inputs, parent, parent_edge)

    def _backing_bytes(self):
        total = 0
        for token, saved in tuple(self._backings.items()):
            actual = self._live(token)
            if actual is not None and actual != (saved['bytes'], saved['device']):
                raise OwnershipError('backing extent/device changed during ownership')
            saved['borrows'] = [r for r in saved['borrows'] if r() is not None]
            pending = bool(saved['pending'])
            if actual is None:
                if pending:
                    total += saved['bytes'] if saved['device'] == self._device else 0
                else:
                    del self._backings[token]
            elif saved['resident'] or saved['export'] or saved['created'] or saved['borrows'] or pending:
                total += saved['bytes'] if saved['device'] == self._device else 0
            else:
                del self._backings[token]
        return total

    def _register(self, tensor, *, operation=None, role, details=False):
        token, size, device = self._observe(tensor)
        if isinstance(token, int) or not callable(getattr(token, 'expired', None)):
            raise OwnershipError('backing identity requires an owned weak handle')
        if type(size) is not int or size < 0:
            raise OwnershipError('invalid backing extent')
        old = self._backings.get(token)
        if old is not None and (old['bytes'], old['device']) != (size, device):
            raise OwnershipError('backing identity reused with changed extent/device')
        row = old or dict(bytes=size, device=device, resident=False, export=False, borrows=[], pending=set(), created=False)
        if role == 'resident':
            row['resident'] = True
        elif role == 'export':
            row['export'] = True
        elif role == 'borrow':
            row['borrows'].append(weakref.ref(operation))
        elif role == 'created':
            row['created'] = row['created'] or old is None
        else:
            raise OwnershipError('unknown backing ownership role')
        self._backings[token] = row
        return (token, row, old is not None) if details else (token, row)

    def register_resident(self, tensor):
        self._register(tensor, role='resident')

    def reserved_bytes(self):
        return self._backing_bytes() + sum((row['remaining'] for row in self._pending.values()))

    def _retire_completed_success_prefix(self, cutoff, candidates):
        """Retire only closed successes captured BEFORE an original global wait.

    This is queue custody, not release of resident/export/created backing.
    Failed/unknown/active scopes and operations completed after ticket capture
    stay reserved. A later source boundary must resolve those domains.
    """
        if type(cutoff) is not int or cutoff < 0 or cutoff > self._serial or (type(candidates) is not tuple) or any((type(n) is not int or n <= 0 or n > cutoff for n in candidates)) or (tuple(sorted(set(candidates))) != candidates):
            raise OwnershipError('invalid original completion-prefix selection')
        selected = []
        for serial in candidates:
            pending = self._pending.get(serial)
            if pending is None:
                continue
            if pending.get('closed_success') is not True:
                raise OwnershipError('source completion candidate is not a closed success')
            rows = []
            for token in pending['tokens']:
                row = self._backings.get(token)
                if row is None or serial not in row['pending']:
                    raise OwnershipError('completed prefix lost its backing custody')
                rows.append(row)
            selected.append((serial, pending, tuple(rows)))
        for serial, pending, rows in selected:
            for row in rows:
                row['pending'].discard(serial)
                refs = pending['borrows']
                row['borrows'] = [r for r in row['borrows'] if r not in refs]
            pending['tokens'].clear()
            del self._pending[serial]
        return tuple((serial for serial, pending, rows in selected))

class _UnboundOperation:

    def __init__(self, name='', inputs=None):
        self._ledger = None
        self.name = name
        self.inputs = inputs
        self._completion_mark = [False]

    def __enter__(self):
        return self

    def __exit__(self, typ, value, traceback):
        self.inputs = None
        return False

    def finish_entry_authority(self):
        self.inputs = None

    def preflight(self, **metadata):
        return None

    def extend_phase(self, phase, **metadata):
        return None

    def preflight_original013_checkpoint_before_reconcile(self):
        return None

    def preflight_original013_restore_entry(self):
        return None

    def preflight_original013_restore_validation(self):
        return None

    def preflight_original013_restore(self, *, checked_staging):
        return None

    def preflight_original013_reset(self):
        return None

    def preflight_original013_replace_model(self):
        return None

    def admit_original013_replacement_before_device(self, construction):
        return None

    def preflight_original013_step_before_held_inputs(self):
        return None

    def publish_original013_step_exchange(self, sim):
        return None

    def preflight_or_consume_exact_parent_assembly_reservation(self):
        return None

    def preflight_original013_borrowed_recompute_fallthrough(self):
        return None

    def preflight_original013_accepted_visibility(self, *, record_mask_present):
        return None

    def preflight_original013_accepted_export(self):
        return None

    def before_model_adoption(self, fresh):
        return None

    def commit_model_adoption(self):
        return None

    def borrow(self, tensor):
        return None

    def created(self, role, tensor):
        return tensor

    def export(self, tensor):
        return tensor

    @property
    def query_completion_mark(self):
        return self._completion_mark

    @property
    def query_entry_completion(self):
        return None

    def scalar_entry_completion(self, value, role):
        return lambda: ()

    def transfer(self, site, tensors):
        return None

class Operation:

    @property
    def _root(self):
        reference=self._root_reference
        return None if reference is None else reference()

    @_root.setter
    def _root(self, value):
        self._root_reference=None if value is None else weakref.ref(value)

    def __init__(self, ledger, name, inputs, parent, edge):
        self._ledger = ledger
        self.name = name
        self.inputs = inputs
        self.parent = parent
        self.edge = edge
        self._completion_mark = [False]
        self._plan = None
        self._root = None
        self._used = set()
        self._phases = set()
        self._children = {}
        self._finished_children = {}
        self._child_incomplete = False
        self._transferred = set()
        self._unknown_prefix = False
        self._exited_successfully = False
        self._active = False
        self._entered = False
        self._serial = None
        self._prepared_adoption = None
        self._adoption_old_provider = None
        self._replacement_source = None
        self._step_exchange_before = None
        self._created_slots = {}
        self._created_object_refs = {}
        self._created_fresh = {}
        self._authority_child = {}
        self._authority_child_get = self._authority_child.get
        self._authority_child_claim = self._authority_child.setdefault
        self._authority_child_pop = self._authority_child.pop

    def _detach_incomplete(self):
        ledger = self._ledger
        if ledger is None:
            return
        sim = ledger._sim()
        self._active = False
        self._step_exchange_before = None
        self._plan = None
        if self._serial is not None:
            pending = ledger._pending.pop(self._serial, None)
            if pending is not None:
                for token in list(pending.get('tokens', ())):
                    row = ledger._backings.get(token)
                    if row is not None:
                        row['pending'].discard(self._serial)
        for token, row in tuple(ledger._backings.items()):
            row['borrows'] = [r for r in row['borrows'] if r() is not self]
        if ledger._authority_get(_ORIGINAL013_AUTHORITY_KEY) is self:
            ledger._authority_pop(_ORIGINAL013_AUTHORITY_KEY, None)
        if self.parent is not None and getattr(self.parent, '_ledger', None) is not None:
            if self.parent._authority_child_get(_ORIGINAL013_AUTHORITY_KEY) is self:
                self.parent._authority_child_pop(_ORIGINAL013_AUTHORITY_KEY, None)
            self.parent._detach_incomplete()
        if sim is not None and vars(sim).get('_original013_ownership') is ledger:
            vars(sim).pop('_original013_ownership', None)
        self._ledger = None

    def __enter__(self):
        if self._ledger is None:
            return self
        if self._entered:
            raise OwnershipError('source operation cannot be reentered or reused')
        self._entered = True
        from .operation_source_plans import SourcePlanIncomplete
        try:
            if self.parent is None:
                owner = self._ledger._authority_claim(_ORIGINAL013_AUTHORITY_KEY, self)
            else:
                if type(self.parent) is not Operation or self.parent._ledger is not self._ledger or not self.parent._active or self.parent._plan is None:
                    raise OwnershipError('child entry has no exact active admitted parent')
                self.parent._assert_current_authority()
                owner = self.parent._authority_child_claim(_ORIGINAL013_AUTHORITY_KEY, self)
            if owner is not self:
                raise OwnershipError('another source operation owns this simulation path')
            self._assert_current_authority()
            self._active = True
            if self.parent is None and self.name != 'construct':
                ready = getattr(self._ledger._plan_source, 'assert_operation_entry_ready', None)
                if not callable(ready):
                    raise OwnershipError('source operation has no constructor readiness gate')
                ready(self, self._ledger._sim())
            if self.name == 'history_publish_consume_precommit_parent':
                self.preflight(phase='history_consume')
            return self
        except SourcePlanIncomplete:
            if self.name == 'construct':
                raise
            self._detach_incomplete()
            return self
        except BaseException as entry_error:
            self._active = False
            try:
                self.finish_entry_authority()
            except BaseException as cleanup_error:
                if entry_error is cleanup_error:
                    raise
                raise entry_error from cleanup_error
            raise

    def _assert_current_authority(self):
        root = self if self.parent is None else self.parent._root
        if root is None or self._ledger._authority_get(_ORIGINAL013_AUTHORITY_KEY) is not root:
            raise OwnershipError('source root authority is not current')
        if self.parent is not None and self.parent._authority_child_get(_ORIGINAL013_AUTHORITY_KEY) is not self:
            raise OwnershipError('source child authority is not current')
        if self._authority_child_get(_ORIGINAL013_AUTHORITY_KEY) is not None:
            raise OwnershipError('source scope is suspended by its active child')

    def finish_entry_authority(self):
        # Called by the retained public handle outside BEFORE_WITH / __exit__.
        # Actual own-cell identity is authoritative even if CALL lost its result.
        if self._ledger is None:
            self._active = False
            self._step_exchange_before = None
            return
        self._active = False
        self._step_exchange_before = None
        import sys
        primary = sys.exception()
        try:
            if self._plan is None and self._serial is None:
                # Before admission the original body cannot have issued
                # held-input copies or numerical work. A rejected source or
                # budget must drop only this never-submitted borrow, even if
                # the caller retains the exception/entry frame. Issued and
                # unknown prefixes retain their independent pending custody.
                for token, row in tuple(self._ledger._backings.items()):
                    row['borrows'] = [reference for reference in row['borrows']
                                      if reference() is not self]
                    if not (row['resident'] or row['export'] or row['created'] or
                            row['pending'] or any(reference() is not None for reference in row['borrows'])):
                        del self._ledger._backings[token]
            if self.parent is None:
                get, pop = self._ledger._authority_get, self._ledger._authority_pop
            else:
                get, pop = self.parent._authority_child_get, self.parent._authority_child_pop
            if get(_ORIGINAL013_AUTHORITY_KEY) is not self:
                return
            if self._authority_child_get(_ORIGINAL013_AUTHORITY_KEY) is not None:
                raise OwnershipError('cannot release authority with a live source child')
            removed = pop(_ORIGINAL013_AUTHORITY_KEY, None)
            if removed is not self:
                raise OwnershipError('source authority removal lost exact owner')
        except BaseException as cleanup_error:
            if primary is not None:
                if primary is cleanup_error:
                    raise
                raise primary from cleanup_error
            raise

    def preflight(self, **metadata):
        if self._ledger is None:
            return
        if not self._active or self._plan is not None:
            raise OwnershipError('preflight must occur exactly once in active source scope')
        self._assert_current_authority()
        ledger = self._ledger
        if self.parent is not None:
            parent = self.parent
            if parent._ledger is not ledger or not parent._active or parent._plan is None or (self.edge is None):
                raise OwnershipError('unmatched, inactive or already consumed parent reservation')
            children = dict(parent._plan.children)
            plans = children.get(self.edge, ())
            index = parent._children.get(self.edge, 0)
            plan = plans[index] if index < len(plans) else None
            if plan is None or plan.operation != self.name:
                raise OwnershipError('unreserved source child operation')
            root = parent._root
        else:
            if self.edge is not None or self.name == 'history_publish_consume_precommit_parent':
                raise OwnershipError('history publication requires exact precommit parent')
            from .operation_source_plans import SourcePlanIncomplete
            try:
                plan = ledger._plan_source(self.name, self.inputs, MappingProxyType(metadata))
            except SourcePlanIncomplete:
                if self.name == 'construct':
                    raise
                self._detach_incomplete()
                return
            root = self
        if not isinstance(plan, OperationPlan) or plan.source_seal != ledger._seal or plan.operation != self.name or plan.reservation_device != ledger._device:
            raise OwnershipError('missing exact source-bound operation plan')
        if self.parent is None:
            if ledger.reserved_bytes() + plan.additional_bytes > ledger._budget:
                raise OwnershipError('operation exceeds unchanged Limits before mutation')
            ledger._serial += 1
            serial = ledger._serial
            ledger._pending[serial] = dict(remaining=plan.additional_bytes, tokens=set(), borrows=[], closed_success=False)
            self._serial = serial
        else:
            self._serial = root._serial
            self.parent._children[self.edge] = index + 1
        self._root, self._plan = (root, plan)
        self._phases.add(metadata.get('phase', 'full'))
        pending = ledger._pending[self._serial]
        for token, row in ledger._backings.items():
            refs = [r for r in row['borrows'] if r() is self]
            if refs:
                pending['tokens'].add(token)
                pending['borrows'].extend(refs)
                row['pending'].add(self._serial)

    def extend_phase(self, phase, **metadata):
        if self._ledger is None:
            return
        allowed = ((self.name == 'accepted_export' and phase == 'accepted_output' and
                    self._phases == {'accepted_visibility'}) or
                   (self.name == 'borrowed_assembly' and phase == 'borrowed_recompute' and
                    self._phases == {'borrowed_assembly'}))
        if self._plan is None or not self._active or self.parent is not None or not allowed:
            raise OwnershipError('invalid source admission phase transition')
        self._assert_current_authority()
        ledger = self._ledger
        from .operation_source_plans import SourcePlanIncomplete
        try:
            extra = ledger._plan_source(self.name, self.inputs, MappingProxyType(dict(metadata, phase=phase)))
        except SourcePlanIncomplete:
            self._detach_incomplete()
            return
        if not isinstance(extra, OperationPlan) or extra.source_seal != ledger._seal or extra.operation != self.name or extra.reservation_device != ledger._device:
            raise OwnershipError('missing exact second-phase source plan')
        child_rows = dict(self._plan.children)
        for edge, rows in extra.children:
            child_rows[edge] = child_rows.get(edge, ()) + rows
        combined = replace(self._plan, creations=self._plan.creations + extra.creations, creation_layouts=self._plan.creation_layouts + extra.creation_layouts, additional_bytes=self._plan.additional_bytes + extra.additional_bytes, children=tuple(child_rows.items()), completion=extra.completion, transfers=self._plan.transfers + extra.transfers)
        if ledger.reserved_bytes() + extra.additional_bytes > ledger._budget:
            raise OwnershipError('second source phase exceeds unchanged Limits before clones')
        ledger._pending[self._serial]['remaining'] += extra.additional_bytes
        self._plan = combined
        self._phases.add(phase)

    def preflight_original013_checkpoint_before_reconcile(self):
        self.preflight(phase='checkpoint_before_reconcile')

    def preflight_original013_restore_entry(self):
        self.preflight(phase='restore_entry')

    def preflight_original013_restore_validation(self):
        if self._ledger is None:
            return
        parent = self.parent
        sim = self._ledger._sim()
        if self.name != 'restore_validation' or parent is None or parent.name != 'restore' or parent._ledger is not self._ledger or not parent._active or parent._root is not parent or parent._phases != {'restore_entry'} or self.edge != 'restore.validation' or type(self.inputs) is not dict or set(self.inputs) != {'state','snapshot','env_ids'} or self.inputs['state'] is not sim._state or self.inputs['snapshot'] is not parent.inputs['snapshot']['device'] or self.inputs['env_ids'] is not None or parent.inputs['env_ids'] is not None:
            raise OwnershipError('restore CPU validation has no exact reserved parent/input edge')
        self.preflight(phase='restore_validation')

    def preflight_original013_restore(self, *, checked_staging):
        # Consume a complete entry reservation; this is not another preflight
        # and may neither extend a budget nor approve observed buffer sizes.
        if self._ledger is None:
            return
        if not self._active or self.name != 'restore' or self.parent is not None or self._root is not self or self._plan is None or self._plan.operation != 'restore' or self._phases != {'restore_entry'} or self._unknown_prefix or self._child_incomplete or self._children != self._finished_children:
            raise OwnershipError('restore checked handoff has no healthy original entry phase')
        validate = getattr(self._ledger._plan_source,'validate_restore_checked_handoff',None)
        if not callable(validate):
            raise OwnershipError('restore checked source handoff validator missing')
        from .operation_source_plans import SourcePlanIncomplete
        try:
            validate(self,self._ledger._sim(),checked_staging)
        except SourcePlanIncomplete:
            self._detach_incomplete()
            return
        except BaseException:
            self._unknown_prefix = True
            raise
        self._phases.add('restore_checked')

    def preflight_original013_reset(self):
        self.preflight(phase='reset')

    def preflight_original013_replace_model(self):
        # The original fresh constructor first prepares only HOST metadata.
        # Its actual complete Plan is available at before_state_allocation;
        # the old+FULL_NEW reservation must pass there before any device
        # factory. Do not duplicate the constructor or alter its work policy.
        if self._ledger is None:
            return
        import sys
        import mujoco
        from .simulation import MetalSimulation
        self._assert_current_authority()
        sim = self._ledger._sim()
        frame = sys._getframe(1)
        if (not self._active or self.name != 'replace_model' or self.parent is not None or
                self._plan is not None or self._phases or type(sim) is not MetalSimulation or
                frame.f_code is not MetalSimulation.apply_lifecycle.__code__ or
                frame.f_locals.get('self') is not sim or frame.f_locals.get('_r013') is not self or
                type(self.inputs) is not dict or set(self.inputs) != {'new_model'} or
                type(self.inputs['new_model']) is not mujoco.MjModel or
                frame.f_locals.get('new_model') is not self.inputs['new_model']):
            raise OwnershipError('replacement HOST preparation has no exact original caller/input')
        self._phases.add('replace_model_host_preparation')

    def admit_original013_replacement_before_device(self, construction):
        if self._ledger is None:
            return
        import sys
        caller = sys._getframe(1)
        self._assert_current_authority()
        if (not self._active or self.name != 'replace_model' or self.parent is not None or
                self._plan is not None or self._phases != {'replace_model_host_preparation'} or
                type(construction) is not _Construction or construction.replacement_parent is not self or
                construction.scope is None or construction.provider is None or
                caller.f_code is not _Construction.before_state_allocation.__code__ or
                caller.f_locals.get('self') is not construction or
                caller.f_locals.get('state') is not construction.provider._state_ref() or
                caller.f_locals.get('staging') is not construction.provider._staging):
            raise OwnershipError('replacement has no original fresh before-first-device source boundary')
        self.preflight(phase='replace_model', construction=construction)
        if self._ledger is None:
            return
        self._replacement_source = weakref.ref(construction.provider)
        self._phases.remove('replace_model_host_preparation')

    def preflight_original013_step_before_held_inputs(self):
        if self._ledger is None:
            return
        self.preflight(phase='step_before_held_inputs')
        if self._ledger is None:
            return
        from .operation_source_plans import SourcePlanIncomplete
        sim = self._ledger._sim()
        try:
            self._step_exchange_before = self._ledger._plan_source.stage_original013_step_exchange(self, sim)
        except SourcePlanIncomplete:
            self._detach_incomplete()

    def publish_original013_step_exchange(self, sim):
        if self._ledger is None:
            return
        from .operation_source_plans import SourcePlanIncomplete
        try:
            self._ledger._plan_source.publish_original013_step_exchange(self, sim)
        except SourcePlanIncomplete:
            self._detach_incomplete()

    def preflight_or_consume_exact_parent_assembly_reservation(self):
        if self._ledger is None:
            return
        if self.parent is not None:
            if self.name != 'borrowed_assembly' or self.parent.name != 'owned_query' or self.edge != 'owned_query.assembled_system' or type(self.inputs) is not dict or set(self.inputs) != {'ctrl', 'force', 'recompute'} or self.inputs['ctrl'] is not None or self.inputs['force'] is not None or self.inputs['recompute'] is not True:
                raise OwnershipError('original query child input/edge source differs before staging')
        self.preflight(phase='borrowed_assembly')

    def preflight_original013_borrowed_recompute_fallthrough(self):
        """Admit original fallback before its first held/physics mutation.

        A default cached query may first perform its original generation
        equality/truth conversion. The fallback extent is independent source
        work, admitted only if the unchanged original branch reaches it.
        No cached condition is reread and no earlier source phase is retired.
        """
        if self._ledger is None:
            return
        import sys
        from .simulation import MetalSimulation
        caller = sys._getframe(1)
        self._assert_current_authority()
        sim = self._ledger._sim()
        if (not self._active or self.name != 'borrowed_assembly' or self._plan is None or
                self._unknown_prefix or self._phases != {'borrowed_assembly'} or
                caller.f_code is not MetalSimulation.assembled_system.__code__ or
                caller.f_locals.get('self') is not sim or caller.f_locals.get('_r013') is not self or
                caller.f_locals.get('_original013_entry') is not self or
                type(self.inputs) is not dict or type(self.inputs.get('recompute')) is not bool):
            raise OwnershipError('borrowed recompute fallthrough has no exact original caller/source')
        if self.inputs['recompute'] is True:
            return
        if self.parent is not None or self.inputs['ctrl'] is not None or self.inputs['force'] is not None:
            raise OwnershipError('uncomposed borrowed fallback input/parent source')
        if self._used != set(range(len(self._plan.creations))):
            raise OwnershipError('borrowed cached prefix did not consume its exact source births')
        self.extend_phase('borrowed_recompute')

    def preflight_original013_accepted_visibility(self, *, record_mask_present):
        self.preflight(phase='accepted_visibility', record_mask_present=record_mask_present)

    def preflight_original013_accepted_export(self):
        self.extend_phase('accepted_output')

    def before_model_adoption(self, fresh):
        if self._ledger is None:
            return
        if self._plan is None or not self._active or self.name != 'replace_model' or (self._prepared_adoption is not None):
            raise OwnershipError('model adoption has no fresh pre-mutation source reservation')
        ledger = self._ledger
        source = ledger._plan_source
        prepare = getattr(source, 'prepare_model_adoption', None)
        if not callable(prepare):
            raise OwnershipError('complete old+new source ownership transfer missing')
        from .operation_source_plans import SourcePlanIncomplete
        try:
            receipt = prepare(self, ledger._sim(), fresh)
        except SourcePlanIncomplete:
            self._detach_incomplete()
            return
        if not isinstance(receipt, PreparedAdoption) or receipt.source_seal != ledger._seal or receipt.owner_ref() is not ledger._sim() or (ledger._plan_source is not source) or (getattr(receipt.provider, 'source_seal', None) != ledger._seal) or (not isinstance(getattr(receipt.provider, 'owner_ref', None), weakref.ReferenceType)) or (receipt.provider.owner_ref() is not ledger._sim()):
            raise OwnershipError('new-model source provider seal/owner/prepare mismatch')
        for role, tensor in receipt.mappings:
            self.created(role, tensor)
        for tensor in receipt.resident_roots:
            token, row, existed = ledger._register(tensor, role='created', details=True)
            if not existed:
                self._root._unknown_prefix = True
                ledger._pending[self._serial]['tokens'].add(token)
                row['pending'].add(self._serial)
                raise OwnershipError('adopted resident absent from reserved source mappings')
            row['resident'] = True
        self._adoption_old_provider = source
        self._prepared_adoption = receipt

    def commit_model_adoption(self):
        if self._ledger is None:
            return
        if not self._active or self.name != 'replace_model' or self._prepared_adoption is None or (self._ledger._plan_source is not self._adoption_old_provider):
            raise OwnershipError('model provider commit has no prepared source transfer')
        provider = self._prepared_adoption.provider
        provider._commit_original013_adoption_binding_witnesses(self, self._ledger._sim())
        provider._commit_model_adoption_catalog(self, self._ledger._sim())
        self._ledger._plan_source = provider
        self._prepared_adoption = self._adoption_old_provider = None

    def borrow(self, tensor):
        if self._ledger is None:
            return
        if self._plan is not None:
            raise OwnershipError('borrowed input must join entry union before admission')
        self._ledger._register(tensor, operation=self, role='borrow')

    def _validate_creation_layout(self, index, tensor, token, row):
        # These are source expectations, not observed metadata approving itself.
        # Keep actual failed backing in the unknown prefix before propagating.
        try:
            shape, dtype, device = self._plan.creation_layouts[index]
            if tuple(tensor.shape) != shape or str(tensor.dtype) != 'torch.' + dtype or TorchBackingAdapter.canonical_device(tensor.device) != device or row['device'] != device or row['bytes'] != self._plan.creations[index][1]:
                raise OwnershipError('actual creation differs from source shape/dtype/domain/backing')
        except BaseException:
            self._root._unknown_prefix = True
            pending = self._ledger._pending[self._root._serial]
            pending['tokens'].add(token)
            row['pending'].add(self._root._serial)
            raise

    def created(self, role, tensor):
        if self._ledger is None:
            return tensor
        if self._plan is None or not self._active:
            raise OwnershipError('creation has no pre-mutation reservation')
        slots = self._plan.creations
        index = next((i for i, (r, _) in enumerate(slots) if r == role and i not in self._used), None)
        try:
            token, row, existed = self._ledger._register(tensor, role='created', details=True)
        except BaseException:
            self._root._unknown_prefix = True
            raise
        pending = self._ledger._pending[self._root._serial]
        if index is None or (row['device'] == self._ledger._device and row['bytes'] > slots[index][1]):
            self._root._unknown_prefix = True
            pending['tokens'].add(token)
            row['pending'].add(self._root._serial)
            raise OwnershipError('creation absent from plan or exceeds admitted extent')
        self._validate_creation_layout(index, tensor, token, row)
        try:
            object_ref = weakref.ref(tensor)
        except BaseException:
            self._root._unknown_prefix = True
            pending['tokens'].add(token)
            row['pending'].add(self._root._serial)
            raise
        self._used.add(index)
        self._created_slots[index] = (token, row['bytes'], row['device'])
        self._created_object_refs[index] = object_ref
        self._created_fresh[index] = not existed
        if token not in pending['tokens']:
            charged = row['bytes'] if row['device'] == self._ledger._device else 0
            if charged > pending['remaining']:
                self._root._unknown_prefix = True
                pending['tokens'].add(token)
                row['pending'].add(self._root._serial)
                raise OwnershipError('materialized prefix exceeds reservation')
            already_charged = row['resident'] or row['export'] or row['borrows'] or row['pending'] or (existed and row['created'])
            if not already_charged:
                pending['remaining'] -= charged
            pending['tokens'].add(token)
            row['pending'].add(self._root._serial)
        return tensor

    def created_object(self, role):
        if self._plan is None or not self._active or self._root is None or self._root._serial not in self._ledger._pending or self._root._unknown_prefix:
            raise OwnershipError('source birth has no healthy active reservation')
        indices = [i for i, (r, n) in enumerate(self._plan.creations) if r == role and i in self._used]
        reference = self._created_object_refs.get(indices[0]) if len(indices) == 1 else None
        tensor = reference() if type(reference) is weakref.ReferenceType else None
        if tensor is None:
            self._root._unknown_prefix = True
            raise OwnershipError('source birth object missing, ambiguous or expired')
        self.verify_created(role, tensor)
        return tensor

    def verify_created(self, role, tensor):
        if self._plan is None or not self._active:
            raise OwnershipError('creation identity has no active source reservation')
        indices = [i for i, (r, size) in enumerate(self._plan.creations) if r == role and i in self._used]
        try:
            token, row, existed = self._ledger._register(tensor, role='created', details=True)
        except BaseException:
            self._root._unknown_prefix = True
            raise
        identity = (token, row['bytes'], row['device'])
        if len(indices) != 1 or self._created_slots.get(indices[0]) != identity:
            self._root._unknown_prefix = True
            pending = self._ledger._pending[self._root._serial]
            pending['tokens'].add(token)
            row['pending'].add(self._root._serial)
            raise OwnershipError('source field differs from its recorded creation backing')
        self._validate_creation_layout(indices[0], tensor, token, row)
        return tensor

    def export(self, tensor):
        if self._ledger is None:
            return tensor
        if self._plan is None or not self._active:
            raise OwnershipError('export outside admitted operation')
        try:
            self._ledger._register(tensor, role='export')
        except BaseException:
            self._root._unknown_prefix = True
            raise
        return tensor

    @property
    def query_completion_mark(self):
        return self._completion_mark

    def transfer(self, site, tensors):
        """Bind actual source-owned outputs/current roots before retirement.

        Site names and roles come from the producer-sealed semantic plan;
        they are not caller assertions of source coverage. Concrete tree
        selection and error-prefix completeness still need source review.
        """
        if self._ledger is None:
            return
        if self._plan is None or not self._active or site in self._transferred:
            raise OwnershipError('invalid or repeated source transfer')
        if (self.name == 'geometry_distance_query' and site == 'geometry_distance_query.output' and
                self._used != set(range(len(self._plan.creations)))):
            self._root._unknown_prefix = True
            raise OwnershipError('query output has unconsumed source creation slots')
        roles = dict(self._plan.transfers)
        if site not in roles or type(tensors) is not tuple:
            raise OwnershipError('unplanned source transfer site')
        try:
            # Constructor roots may only publish backing identities already
            # validated at an admitted source birth. Match the SAME observed
            # identity before marking it resident; no second observation or
            # final-owner discovery may silently add an unplanned backing.
            constructor_births = frozenset(self._created_slots.values()) if self.name == 'construct' and site == 'constructor_resident' else None
            if self.name == 'geometry_distance_query' and site in ('geometry_distance_query.cache_miss', 'geometry_distance_query.output'):
                prefix = 'constructor.' if site.endswith('cache_miss') else 'geometry_distance_query.'
                constructor_births = frozenset(binding for index, binding in self._created_slots.items()
                                                if ((site.endswith('cache_miss') and self._plan.creations[index][0].startswith(prefix)) or
                                                (site == 'geometry_distance_query.output' and self._plan.creations[index][0] in ('geometry_distance_query.result', 'geometry_distance_query.status'))) or
                                                (site.endswith('cache_miss') and self._plan.creations[index][0] == 'geometry_distance_query.mask'))
            if constructor_births is not None and roles[site] != ('export' if site == 'geometry_distance_query.output' else 'resident'):
                raise OwnershipError('constructor transfer role differs from its source')
            for tensor in tensors:
                if self.name == 'geometry_distance_query' and site == 'geometry_distance_query.cache_hit':
                    token, size, device = self._ledger._observe(tensor)
                    existing = self._ledger._backings.get(token)
                    if existing is None or not existing['resident'] or (existing['bytes'], existing['device']) != (size, device):
                        raise OwnershipError('query cache hit cannot adopt an unregistered backing')
                if constructor_births is None:
                    self._ledger._register(tensor, role=roles[site])
                    continue
                token, row, _ = self._ledger._register(tensor, role='created', details=True)
                if (token, row['bytes'], row['device']) not in constructor_births:
                    self._root._unknown_prefix = True
                    pending = self._ledger._pending[self._root._serial]
                    pending['tokens'].add(token)
                    row['pending'].add(self._root._serial)
                    raise OwnershipError('constructor root has no admitted source birth backing')
                row['export' if site == 'geometry_distance_query.output' else 'resident'] = True
        except BaseException:
            self._root._unknown_prefix = True
            raise
        self._transferred.add(site)

    def retire_completed(self, *, error):
        """Retire only source-complete, already completed query prefixes.

        Partial errors retain all unmaterialized/unknown source reserves.
        Created/error/returned backing ownership persists by weak storage
        lifetime independently of pending GPU ownership.
        """
        if self._ledger is None or self._root is not self or self._active or self._plan is None or (self._plan.completion != 'query_final_sync') or (self._completion_mark[0] is not True) or self._child_incomplete or self._unknown_prefix or (self._children != self._finished_children):
            return False
        if not error and self._transferred != set(dict(self._plan.transfers)):
            return False
        ledger = self._ledger
        pending = ledger._pending.get(self._serial)
        if pending is None:
            return False
        for token in pending['tokens']:
            row = ledger._backings.get(token)
            if row is not None:
                row['pending'].discard(self._serial)
                if not error:
                    refs = pending['borrows']
                    row['borrows'] = [r for r in row['borrows'] if r not in refs]
        pending['tokens'].clear()
        if error:
            if pending['remaining'] == 0:
                del ledger._pending[self._serial]
        else:
            del ledger._pending[self._serial]
        return True

    def __exit__(self, typ, value, traceback):
        if self._ledger is None:
            self._active = False
            self.inputs = None
            return False
        self._active = False
        self._exited_successfully = typ is None
        transfers_closed = self._plan is not None and self._transferred == set(dict(self._plan.transfers))
        if self.parent is not None and self._plan is not None:
            self.parent._finished_children[self.edge] = self.parent._finished_children.get(self.edge, 0) + 1
            if typ is not None or not transfers_closed or self._children != self._finished_children:
                self.parent._child_incomplete = True
        if self._root is self:
            pending = self._ledger._pending.get(self._serial)
            if pending is not None:
                pending['closed_success'] = typ is None and self._plan is not None and transfers_closed and (not self._child_incomplete) and (not self._unknown_prefix) and (self._children == self._finished_children)
            self.retire_completed(error=typ is not None)
        if typ is None:
            self.inputs = None
            self._prepared_adoption = self._adoption_old_provider = None
        return False

    def scalar_entry_completion(self, value, role):
        """Ticket for one original accepted-export scalar read, not a fence.

        Only the frozen scalar helper in the actual public property may issue
        and consume this ticket. It retires identities already closed before
        the original item() call; an active/current or failed prefix is never
        inferred complete from a serial number or from elapsed time.
        """
        if self._ledger is None:
            return lambda: ()
        import sys
        import torch
        from .simulation import MetalSimulation, _original013_scalar_item
        self._assert_current_authority()
        sim = self._ledger._sim()
        caller = sys._getframe(1)
        if (not self._active or self.name != 'accepted_export' or
                self.parent is not None or self._root is not self or
                self._plan is None or self._unknown_prefix or
                caller.f_code is not _original013_scalar_item.__code__ or
                caller.f_back.f_code is not MetalSimulation.accepted_step.fget.__code__ or
                caller.f_locals.get('scope') is not self or
                caller.f_locals.get('value') is not value or
                type(value) is not torch.Tensor or
                TorchBackingAdapter.canonical_device(value.device) != 'mps:0' or
                tuple(value.shape) != () or not value.is_contiguous() or
                value.is_conj() or value.is_neg() or
                torch.Tensor.item is not torch._C.TensorBase.item):
            raise OwnershipError('scalar wait has no exact original accepted-export source')
        if role == 'accepted_visibility':
            if self._phases != {'accepted_visibility'} or value.dtype is not torch.bool:
                raise OwnershipError('accepted visibility scalar source differs')
            if not any(self._created_object_refs[index]() is value and
                       self._plan.creations[index][0] == 'accepted_export_tail_tensor_result'
                       for index in self._used):
                raise OwnershipError('visibility result has no admitted original reduction birth')
        else:
            fields = {'accepted_generation': 'generation',
                      'accepted_input_generation': 'input_generation'}
            field = fields.get(role)
            if (field is None or self._phases != {'accepted_visibility', 'accepted_output'} or
                    value.dtype is not torch.int64 or sim._accepted_step[field] is not value):
                raise OwnershipError('accepted generation scalar source differs')
        ledger = self._ledger
        cutoff = ledger._serial
        candidates = tuple(sorted(serial for serial, pending in tuple(ledger._pending.items())
                                  if pending.get('closed_success') is True))
        consumed = False

        def after_original_scalar_item():
            nonlocal consumed
            frame = sys._getframe(1)
            if (consumed or not self._active or self._ledger is not ledger or
                    ledger._sim() is not sim or vars(sim).get('_original013_ownership') is not ledger or
                    frame.f_code is not _original013_scalar_item.__code__ or
                    frame.f_locals.get('value') is not value or
                    frame.f_locals.get('scope') is not self or
                    frame.f_locals.get('role') != role or 'result' not in frame.f_locals):
                raise OwnershipError('original scalar completion lost its source/caller/owner')
            consumed = True
            retired = ledger._retire_completed_success_prefix(cutoff, candidates)
            # The visibility-only false-return phase has no later GPU work.
            # Output extension uses deferred completion because its tail clones
            # are enqueued after the original generation scalar reads.
            self._completion_mark[0] = True
            return retired
        return after_original_scalar_item

    @property
    def query_entry_completion(self):
        """Bound source callback for the EXISTING query-entry MPS synchronize.

    Capture closed-success identities before the wait. A serial cutoff alone
    cannot cover a scope still active when the barrier started.
    """
        if self._ledger is None:
            return None
        if not self._active or self.name not in ('owned_query', 'sensor_observation', 'geometry_distance_query') or self._ledger._device.split(':')[0] != 'mps':
            raise OwnershipError('query completion callback has no active MPS owner')
        ledger = self._ledger
        cutoff = ledger._serial
        candidates = tuple(sorted((serial for serial, pending in tuple(ledger._pending.items()) if pending.get('closed_success') is True)))
        consumed = False

        def after_existing_mps_sync(sim):
            nonlocal consumed
            if consumed or not self._active or self._ledger is not ledger or (ledger._sim() is not sim) or (vars(sim).get('_original013_ownership') is not ledger):
                raise OwnershipError('query completion callback owner/source changed')
            consumed = True
            return ledger._retire_completed_success_prefix(cutoff, candidates)
        return after_existing_mps_sync

class TorchBackingAdapter:
    """Metadata-only binding to Torch storage; no values, copies or sync.

    Individual address validation follows full backing and strided endpoint
    bounds. It never caps an aggregate reservation at one int32 array.
    """
    I32 = (1 << 31) - 1

    @staticmethod
    def canonical_device(device):
        import torch
        d = torch.device(device)
        return d.type if d.type == 'cpu' else d.type + ':' + str(0 if d.index is None else d.index)

    @staticmethod
    def validate_view_metadata(*, shape, strides, offset, item_bytes, storage_bytes, mps):
        if type(shape) is not tuple or type(strides) is not tuple or len(shape) != len(strides) or (type(offset) is not int) or (type(item_bytes) is not int) or (item_bytes <= 0) or (type(storage_bytes) is not int) or (storage_bytes < 0) or any((type(d) is not int or d < 0 for d in shape)) or any((type(v) is not int for v in strides)):
            raise OwnershipError('invalid individual view metadata')
        if mps and storage_bytes // item_bytes > TorchBackingAdapter.I32:
            raise OwnershipError('MPS full backing exceeds original int32 element domain')
        if any((d == 0 for d in shape)):
            return
        lo = hi = offset
        for d, step in zip(shape, strides):
            delta = (d - 1) * step
            lo += min(delta, 0)
            hi += max(delta, 0)
        if lo < 0 or (hi + 1) * item_bytes > storage_bytes:
            raise OwnershipError('strided view exceeds actual backing extent')
        if mps and (lo > TorchBackingAdapter.I32 or hi > TorchBackingAdapter.I32):
            raise OwnershipError('individual MPS endpoint exceeds original int32 domain')

    @classmethod
    def observe(cls, tensor, *, placeholder=False):
        import torch
        from .owned_storage_binding import create_storage_key
        storage = None
        try:
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                raise OwnershipError('source-bound strided Tensor required')
            storage = tensor.untyped_storage()
            size = int(storage.nbytes())
            cls.validate_view_metadata(shape=tuple(tensor.shape), strides=tuple(tensor.stride()), offset=int(tensor.storage_offset()), item_bytes=int(tensor.element_size()), storage_bytes=size, mps=placeholder and tensor.device.type == 'mps')
            return (create_storage_key(storage), size, cls.canonical_device(storage.device))
        finally:
            tensor = storage = None

    @classmethod
    def live(cls, token):
        from .owned_storage_binding import OwnedStorageKey
        try:
            if type(token) is not OwnedStorageKey:
                raise OwnershipError('owned Torch weak storage handle required')
            return token.metadata()
        finally:
            token = None

def install(sim, *, source_seal, plan_source, device):
    """Private bootstrap, only after whole producing/source-plan review.

    The constructor integration must call this before its first device factory;
    replacement/adoption must preserve old+new ownership rather than swap it
    blindly. Those source bindings remain required; no automatic fallback.
    """
    if '_original013_ownership' in vars(sim):
        raise OwnershipError('source ownership engine already installed')
    limits = sim.limits
    if limits is None:
        from mujoco_metal.capacity import CapacityLimits
        limits = CapacityLimits()
    ledger = OwnershipLedger(sim, source_seal=source_seal, budget_bytes=limits.memory_budget_bytes, device=TorchBackingAdapter.canonical_device(device), plan_source=plan_source, observe=TorchBackingAdapter.observe, live=TorchBackingAdapter.live)
    sim._original013_ownership = ledger
    return ledger

def operation(sim, name, *, inputs, parent=None, parent_edge=None):
    ledger = vars(sim).get('_original013_ownership') if hasattr(sim, '__dict__') else None
    if not isinstance(ledger, OwnershipLedger) or (parent is not None and getattr(parent, '_ledger', None) is None):
        return _UnboundOperation(name, inputs)
    return ledger.operation(sim, name, inputs=inputs, parent=parent, parent_edge=parent_edge)

def created(scope, role, tensor):
    if isinstance(scope, _UnboundOperation) or (isinstance(scope, Operation) and scope._ledger is None):
        return tensor
    if not isinstance(scope, Operation):
        raise OwnershipError('source creation has no operation owner')
    return scope.created(role, tensor)

def before_query_capture(scope, sim, planned, bookkeeping, component, stats, *, plugin_bindings):
    if isinstance(scope, _UnboundOperation) or (isinstance(scope, Operation) and scope._ledger is None):
        return
    if not isinstance(scope, Operation) or scope._ledger._sim() is not sim or scope.name not in ('owned_query', 'sensor_observation'):
        raise OwnershipError('query capture has no matched original caller')
    scope.preflight(phase='query_capture', planned=planned, bookkeeping=bookkeeping, component=component, stats=stats, plugin_bindings=plugin_bindings)

def before_lifecycle_capture(scope, sim, plugins, storage_plan, *, plugin_bindings, pending_energy=None):
    if isinstance(scope, _UnboundOperation) or (isinstance(scope, Operation) and scope._ledger is None):
        return
    if not isinstance(scope, Operation) or not scope._active or scope._ledger._sim() is not sim or scope.name not in ('restore', 'reset') or scope._plan is None or scope._plan.operation != scope.name or scope._plan.source_seal != scope._ledger._seal:
        raise OwnershipError('lifecycle capture has no exact active prior full admission')
    root = scope._root
    if root is None or not root._active or root._ledger is not scope._ledger or root._serial not in scope._ledger._pending or root._unknown_prefix:
        raise OwnershipError('lifecycle capture has no healthy admitted source prefix')
    validate = getattr(scope._ledger._plan_source, 'validate_lifecycle_capture', None)
    if not callable(validate):
        raise OwnershipError('source lifecycle selection validator missing')
    from .operation_source_plans import SourcePlanIncomplete
    try:
        validate(scope, sim, plugins, storage_plan, plugin_bindings, pending_energy=pending_energy)
    except SourcePlanIncomplete:
        scope._detach_incomplete()
_construction_plan_factory = None

def _configure_construction_source(factory):
    """Private frozen-producer bootstrap; configuring is not source acceptance."""
    global _construction_plan_factory
    if not callable(factory) or _construction_plan_factory is not None:
        raise OwnershipError('construction source factory missing or already configured')
    _construction_plan_factory = factory

class _Construction:

    def __init__(self, sim, metadata, replacement_parent=None):
        self.sim = sim
        self.metadata = metadata
        self.scope = None
        self.provider = None
        self._scope_exit_result = None
        self.replacement_parent = replacement_parent

    def __enter__(self):
        return self

    def before_state_allocation(self, state, *, staging):
        if self.scope is not None:
            raise OwnershipError('constructor source plan already entered')
        from .operation_source_plans import SourcePlanIncomplete
        try:
            factory = _construction_plan_factory
            if factory is None:
                from .source_identity import construction_source
                factory = construction_source()
            seal, provider = factory(self.sim, self.metadata, state, staging)
            if getattr(provider, 'source_seal', None) != seal or not isinstance(getattr(provider, 'owner_ref', None), weakref.ReferenceType) or provider.owner_ref() is not self.sim:
                raise OwnershipError('constructor source provider has wrong owner/seal')
            self.provider = provider
            ledger = install(self.sim, source_seal=seal, plan_source=provider, device=state._device)
            self.scope = ledger.operation(self.sim, 'construct', inputs={})
            self.scope.__enter__()
            self.scope.preflight(phase='construct_before_first_device', metadata=self.metadata, staging=staging)
            if self.replacement_parent is not None:
                self.replacement_parent.admit_original013_replacement_before_device(self)
                if getattr(self.replacement_parent, '_ledger', None) is None:
                    raise SourcePlanIncomplete('replacement parent detached')
            admitted = getattr(provider, 'mark_constructor_admitted', None)
            if not callable(admitted):
                raise OwnershipError('complete source constructor admission transition missing')
            admitted(self.scope, self.sim, state, metadata=self.metadata, staging=staging)
            return self.scope.created
        except SourcePlanIncomplete:
            if self.scope is not None and getattr(self.scope, '_ledger', None) is not None:
                self.scope._detach_incomplete()
            elif self.sim is not None and hasattr(self.sim, '__dict__'):
                vars(self.sim).pop('_original013_ownership', None)
            if self.replacement_parent is not None and getattr(self.replacement_parent, '_ledger', None) is not None:
                self.replacement_parent._detach_incomplete()
            self.replacement_parent = None
            self.provider = None
            self.scope = _UnboundOperation('construct', {})
            return None

    def __exit__(self, typ, value, traceback):
        if self.scope is None or isinstance(self.scope, _UnboundOperation) or getattr(self.scope, '_ledger', None) is None:
            return False
        try:
            if typ is None:
                try:
                    publish = getattr(self.provider, 'publish_constructor_owners', None)
                    if not callable(publish):
                        raise OwnershipError('complete constructor source owner publication missing')
                    publish(self.scope, self.sim)
                except BaseException:
                    import sys
                    self.scope.__exit__(*sys.exc_info())
                    raise
            result = self.scope.__exit__(typ, value, traceback)
            if typ is None:
                self._scope_exit_result = result
            return result
        except BaseException as publication_error:
            try:
                abort = getattr(self.provider, 'abort_constructor_publication', None)
                if callable(abort):
                    abort(self.scope, self.sim)
            except BaseException as abort_error:
                if publication_error is abort_error:
                    raise
                raise publication_error from abort_error
            raise

    def finish_entry_authority(self):
        if self.scope is None or isinstance(self.scope, _UnboundOperation) or getattr(self.scope, '_ledger', None) is None:
            self.metadata = self.sim = self.provider = self.replacement_parent = None
            return
        import sys
        primary = sys.exception()
        try:
            try:
                try:
                    if primary is None and self.scope is not None:
                        finalize = getattr(self.provider, 'finalize_constructor_publication', None)
                        if not callable(finalize):
                            raise OwnershipError('constructor final publication receipt missing')
                        finalize(self.scope, self.sim, exit_result=self._scope_exit_result)
                    elif primary is not None and self.provider is not None:
                        self.provider.abort_constructor_publication(self.scope, self.sim)
                except BaseException as transition_error:
                    try:
                        if self.provider is not None:
                            self.provider.abort_constructor_publication(self.scope, self.sim)
                    except BaseException as abort_error:
                        if primary is not None:
                            if primary is abort_error:
                                raise
                            raise primary from abort_error
                        if transition_error is abort_error:
                            raise
                        raise transition_error from abort_error
                    if primary is not None:
                        if primary is transition_error:
                            raise
                        raise primary from transition_error
                    raise
                finally:
                    if self.scope is not None:
                        self.scope.finish_entry_authority()
            except BaseException as cleanup_error:
                try:
                    if self.provider is not None:
                        self.provider.abort_constructor_publication(self.scope, self.sim)
                except BaseException as abort_error:
                    if primary is not None:
                        if primary is abort_error:
                            raise
                        raise primary from abort_error
                    if cleanup_error is abort_error:
                        raise
                    raise cleanup_error from abort_error
                if primary is not None:
                    if primary is cleanup_error:
                        raise
                    raise primary from cleanup_error
                raise
        finally:
            self.metadata = self.sim = self.provider = self.replacement_parent = None

def construction(sim, *, metadata):
    import sys
    from .simulation import MetalSimulation
    frame = sys._getframe(1)
    parent = None
    if (frame.f_code is MetalSimulation.__init__.__code__ and frame.f_back is not None and
            frame.f_back.f_code is MetalSimulation.apply_lifecycle.__code__):
        caller = frame.f_back
        parent = caller.f_locals.get('_r013')
        if isinstance(parent, _UnboundOperation) or getattr(parent, '_ledger', None) is None:
            return _Construction(sim, metadata, replacement_parent=None)
        if (type(parent) is not Operation or parent._ledger._sim() is not caller.f_locals.get('self') or
                parent._ledger._sim() is sim or not parent._active or parent.name != 'replace_model' or
                parent._plan is not None or parent._phases != {'replace_model_host_preparation'} or
                frame.f_locals.get('self') is not sim or frame.f_locals.get('qpos') is not None or
                frame.f_locals.get('qvel') is not None or
                caller.f_locals.get('new_model') is not parent.inputs['new_model'] or
                metadata['model'] is not frame.f_locals.get('model') or
                metadata['profile'] is not frame.f_locals.get('profile') or
                metadata['batch_size'] != parent._ledger._sim().batch_size or
                metadata['limits'] is not parent._ledger._sim().limits):
            raise OwnershipError('fresh replacement constructor has no exact original parent edge')
    return _Construction(sim, metadata, replacement_parent=parent)
