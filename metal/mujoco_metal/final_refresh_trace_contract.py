"""Milestone-013 final-refresh diagnostic trace: single-source contract.

NON-PRIMARY diagnostic infrastructure for the first-divergence investigation.
This module is the single definition of the trace schema constants, the
armed-mode environment gate, the frozen TARGET CASE identity, and the
diagnostic layout/ownership/accounting contract that the real
Original013ConstructorSource plan and the coupled-constraints host must
agree on. It imports nothing from torch/numpy/mujoco so that plan
compilation, host admission and offline readers can all share it.

Default OFF: an unset or '0' MUJOCO_METAL_FINAL_REFRESH_TRACE environment
means none of this module's armed paths run; layout, sizes, dims words and
behaviour stay exactly as before the diagnostic existed. Any value other
than unset/'0'/'1' raises at every consumer (fail closed).

Schema note: the shader mirrors these constants in the DTR_* block of
shaders/coupled_constraints.metal (device memory, NO new kernel arguments;
cfg lives at word DTR_CFG_BASE of the already-bound out_diagnostics
allocation). scripts/validate_final_refresh_trace_patch.py proves the
shader #define block, this module and the offline reader agree, numerically
and at runtime.
"""

FINAL_REFRESH_TRACE_ENV = 'MUJOCO_METAL_FINAL_REFRESH_TRACE'

DTR_MAGIC = 0x44545231      # 'DTR1' config gate word (cfg[0])
DTR_SCHEMA_VERSION = 2
DTR_WORDS = 48              # words per record
DTR_SLOTS_PER_WORLD = 4     # accepted-iteration slots retained per world
DTR_CFG_WORDS = 16          # config words in the suffix
DTR_UNWRITTEN = 0xD7ACE1D7  # host transaction-prefill word (slot never written)
DTR_END = 0x454E4431        # 'END1' record-complete sentinel (word 47)
DTR_ARM_BIT = 1024          # dims[7] bit 10; free in every current shader
DTR_CFG_BASE = 32768        # out_diagnostics word offset of the suffix
DTR_EXPECTED_NV_MAX = 6     # payload slices are sized for nv <= 6
DTR_TARGET_ISLAND = 0
DTR_TARGET_STAGE = 1        # 1 = accepted-candidate refresh
DTR_TARGET_DOF = 3          # site 3993 writes gradient_low[3] at this dof
DTR_EXPECTED_NV = 6
DTR_REQUIRED_ITERATION = 2  # accepted iteration 2: the observed divergence

# Workspace-creation role builder. The ACTUAL compiled resident/creation
# role carries the constructor owner root between the prefix and the field
# path (simulation.py passes _original013_owner='_coupled_constraints';
# compile_constructor_coupled_terms builds the role from the full path
# root + ('_workspace', 'out_diagnostics')). The contract role is therefore
# always DERIVED from the verified recipe root at compile time and compared
# EXACTLY during binding; this constant only names the suffix invariant.
FINAL_REFRESH_TRACE_ROLE_PREFIX = 'constructor.coupled.'
FINAL_REFRESH_TRACE_ROLE_SUFFIX = '_workspace.out_diagnostics'


def final_refresh_trace_role(owner_root):
    if not isinstance(owner_root, str) or not owner_root or any(
            c not in 'abcdefghijklmnopqrstuvwxyz_0123456789' for c in owner_root):
        raise RuntimeError('diagnostic contract needs a verified owner root string')
    return (FINAL_REFRESH_TRACE_ROLE_PREFIX + owner_root + '.'
            + FINAL_REFRESH_TRACE_ROLE_SUFFIX)

# Frozen target case (verified byte-for-byte against the frozen evidence on
# 2026-11-11): the original whole-static-matrix ordinary run, dispatch_000,
# which the witness journal pairs with CPU_reference_events[0] =
# {kind sphere, x 0.0, y 0.0, depth 0.001, cfg shallow}. Everything below is
# an EXACT expectation; any mismatch refuses arming.
FINAL_REFRESH_TRACE_TARGET_CASE = {
    'case': 'sphere-central-shallow (spot [0.0, 0.0], depth 0.001)',
    'kind': 'sphere', 'spot': [0.0, 0.0], 'depth': 0.001, 'cfg': 'shallow',
    'dispatch_index': 0,
    'required_world': 0, 'required_island': DTR_TARGET_ISLAND,
    'required_accepted_iteration': DTR_REQUIRED_ITERATION,
    'required_dof': DTR_TARGET_DOF,
    'model_sha256': ('f03ca0ae56b6aac7579c9049c0e725280c2754e8085f166ba1f3'
                     '9d7481c2062f'),
    'matrix_test_function': 'test_pair_matrix_sdf_gpu',
    'capture_mode': 'ordinary',
    'model_counts': {'nq': 7, 'nv': 6, 'nbody': 2, 'ngeom': 2, 'njnt': 1,
                     'nsite': 0, 'neq': 0},
    'solver_options': {'iterations': 100, 'cone': 0, 'solver': 2,
                       'noslip_iterations': 0, 'ls_iterations': 50},
    # Exact expected descriptor signature at arming. The frozen static
    # matrix runs press AND shallow cases through the SAME lowered
    # descriptor (same model, same route); press cannot be refused at the
    # kernel gate for that reason. Press/shallow separation is done
    # OUTSIDE the kernel: run identity is enforced launcher-side against
    # this frozen case set, and each record is attributed to its exact
    # dispatch by the per-transaction generation plus the witness journal
    # dispatch->case mapping; the required observation is only ever read
    # from the dispatch_000 (shallow-central) checkpoint.
    'descriptor_signature_expected': {
        'nq': 7, 'nv': DTR_EXPECTED_NV, 'nr': 24, 'neq': 0, 'nbody': 2,
        'ngeom': 2, 'njnt': 1, 'nsite': 0, 'solver_type': 2, 'cone_type': 0,
        'iterations': 100, 'line_search_iterations': 50, 'dense_path': True,
        'noslip_iterations': 0, 'workspace_batch': 1},
}


# Binding field literals (single source): the armed arming step stores these
# verbatim in _final_refresh_trace_binding and the lifecycle/reset preselector
# re-derives them independently from here; neither side may drift silently.
FINAL_REFRESH_TRACE_BINDING_SELECTOR_SOURCE = (
    'live prepared solver_dims[20] read back at arming')
FINAL_REFRESH_TRACE_BINDING_OWNER_NOTE = (
    'diagnostic suffix is the appended tail of the single '
    '_workspace.out_diagnostics owner created via the '
    'workspace provenance hook; declared by the armed '
    'constructor source plan at the same birth role; no '
    'separate owner, no second allocation; original '
    'acceptance gates unchanged and never claimed here')


def final_refresh_trace_requested():
    raw = __import__('os').environ.get(FINAL_REFRESH_TRACE_ENV, '')
    if raw in ('', '0'):
        return False
    if raw == '1':
        return True
    raise RuntimeError(f'{FINAL_REFRESH_TRACE_ENV} must be unset/0 (off) or '
                       f'exactly 1 (NON-PRIMARY diagnostic arming); got {raw!r}')


def final_refresh_trace_suffix_words(world_capacity):
    """Total out_diagnostics words hosting the base plane plus the suffix."""
    if not isinstance(world_capacity, int) or isinstance(world_capacity, bool) \
            or world_capacity < 1:
        raise RuntimeError('diagnostic trace world capacity must be a positive int')
    base_words = 10 * world_capacity
    if DTR_CFG_BASE < base_words:
        raise RuntimeError('diagnostic suffix would overlap the base diagnostics '
                           f'plane ({base_words} words); capacity too large for DTR_CFG_BASE')
    words = (DTR_CFG_BASE + DTR_CFG_WORDS
             + world_capacity * DTR_SLOTS_PER_WORLD * DTR_WORDS)
    if words > 2 ** 31 - 1:
        raise RuntimeError('diagnostic trace suffix exceeds Metal int32 addressing')
    return words


def final_refresh_trace_cfg_values(world_capacity, generation, route_value):
    """cfg words mirroring the shader cfg word map (int32 domain)."""
    if not isinstance(world_capacity, int) or isinstance(world_capacity, bool) \
            or world_capacity < 1:
        raise RuntimeError('diagnostic trace world capacity must be a positive int')
    if not isinstance(generation, int) or isinstance(generation, bool) \
            or not 1 <= generation < 2 ** 30:
        raise RuntimeError('diagnostic trace generation must stay in [1, 2**30)')
    if DTR_WORDS != 48 or DTR_SLOTS_PER_WORLD != 4 or DTR_CFG_WORDS != 16:
        raise RuntimeError('diagnostic trace schema constants are inconsistent')
    return [DTR_MAGIC, DTR_TARGET_ISLAND, DTR_TARGET_STAGE, DTR_TARGET_DOF,
            DTR_WORDS, DTR_SLOTS_PER_WORLD,
            world_capacity * DTR_SLOTS_PER_WORLD * DTR_WORDS, world_capacity,
            DTR_EXPECTED_NV, generation, int(route_value), 0, 0, 0, 0, 0]


def final_refresh_trace_descriptor_signature(descriptor, workspace_batch):
    """The signature admitted builds are compared against, exactly."""
    d = descriptor
    return {'nq': int(d.nq), 'nv': int(d.nv), 'nr': int(d.nr),
            'neq': int(d.neq), 'nbody': int(d.nbody), 'ngeom': int(d.ngeom),
            'njnt': int(d.njnt), 'nsite': int(d.nsite),
            'solver_type': int(d.solver_type), 'cone_type': int(d.cone_type),
            'iterations': int(d.iterations),
            'line_search_iterations': int(getattr(d, 'line_search_iterations', -1)),
            'dense_path': bool(getattr(d, 'dense_path', False)),
            'noslip_iterations': int(getattr(d, 'noslip_iterations', -1)),
            'workspace_batch': int(workspace_batch)}


def final_refresh_trace_descriptor_refusals(descriptor, workspace_batch):
    """Exact per-field refusals against the frozen target signature."""
    expected = FINAL_REFRESH_TRACE_TARGET_CASE['descriptor_signature_expected']
    observed = final_refresh_trace_descriptor_signature(descriptor, workspace_batch)
    problems = []
    for field in sorted(expected):
        if observed[field] != expected[field]:
            problems.append(f'{field}={observed[field]!r} != approved '
                            f'{expected[field]!r}')
    return problems


def final_refresh_trace_plan_contract(world_capacity, owner_root):
    """Frozen layout/ownership/accounting contract row for the armed plan.

    Compiled into ConstructorCoupledTerms.diagnostic_contract while armed
    and INDEPENDENTLY re-verified inside bind_constructor_coupled_creations
    against the freshly compiled resident term. The role is DERIVED from the
    verified recipe owner root (never a bare guess): the real compiled
    resident role is 'constructor.coupled.<root>._workspace.out_diagnostics'
    (recipe root '_coupled_constraints', matching the runtime
    _original013_owner passed by simulation.py). The contract never relaxes
    anything: the base data plane stays the first 10*world words and the
    suffix starts strictly past it; a plan/term/contract disagreement raises
    SourcePlanIncomplete through the real binding path.
    """
    total = final_refresh_trace_suffix_words(world_capacity)
    base_words = 10 * world_capacity
    record_words = world_capacity * DTR_SLOTS_PER_WORLD * DTR_WORDS
    return {
        'kind': 'milestone-013-final-refresh-trace-layout-contract',
        'primary_acceptance': False,
        'role': final_refresh_trace_role(owner_root),
        'base_plane_words': base_words,
        'suffix_cfg_base_word': DTR_CFG_BASE,
        'suffix_cfg_words': DTR_CFG_WORDS,
        'record_words': record_words,
        'total_words': total,
        'base_bytes': 4 * base_words,
        'diagnostic_bytes': 4 * (total - base_words),
        'schema_version': DTR_SCHEMA_VERSION,
        'arm_bit': DTR_ARM_BIT,
        'disjoint': DTR_CFG_BASE >= base_words,
        'int32_safe': total <= 2 ** 31 - 1,
        'owner_note': ('diagnostic suffix is the appended tail of the single '
                       'existing _workspace.out_diagnostics owner/birth row; '
                       'no separate owner, no second allocation; original '
                       'first-10*world data plane offsets preserved'),
    }


def final_refresh_trace_contract_issues(contract, resident_payload_bytes):
    """Independent re-derivation used by the real bind path (armed only).

    Returns a list of refusal strings; empty list means the contract, the
    compiled resident term and the constants independently agree.

    The role is NOT re-derived from a guessed root here; the caller (the real
    bind path) compares contract['role'] against the ACTUAL compiled resident
    role. This helper only re-derives the numeric layout/accounting from the
    contract's own total and checks the role carries the exact diagnostic
    prefix/suffix grammar, so a tampered contract cannot slip a foreign owner.
    """
    problems = []
    role = contract.get('role')
    if not isinstance(role, str) or not role.startswith(
            FINAL_REFRESH_TRACE_ROLE_PREFIX) or not role.endswith(
            '.' + FINAL_REFRESH_TRACE_ROLE_SUFFIX):
        problems.append('contract role is not a constructor.coupled.*.'
                        '_workspace.out_diagnostics owner role')
    try:
        rederived = final_refresh_trace_plan_contract(
            (contract['total_words'] - DTR_CFG_BASE - DTR_CFG_WORDS)
            // (DTR_SLOTS_PER_WORLD * DTR_WORDS),
            role[len(FINAL_REFRESH_TRACE_ROLE_PREFIX):
                 -len('.' + FINAL_REFRESH_TRACE_ROLE_SUFFIX)]
            if isinstance(role, str) and role.startswith(
                    FINAL_REFRESH_TRACE_ROLE_PREFIX) and role.endswith(
                    '.' + FINAL_REFRESH_TRACE_ROLE_SUFFIX) else '\u0000')
    except RuntimeError as exc:
        return [f'contract world capacity does not re-derive: {exc}']
    for field in ('base_plane_words', 'suffix_cfg_base_word', 'suffix_cfg_words',
                  'record_words', 'total_words', 'base_bytes', 'diagnostic_bytes',
                  'schema_version', 'arm_bit', 'role'):
        if contract.get(field) != rederived[field]:
            problems.append(f'contract {field}={contract.get(field)!r} differs '
                            f'from re-derived {rederived[field]!r}')
    if contract.get('disjoint') is not True:
        problems.append('contract suffix is not disjoint from the base plane')
    if contract.get('int32_safe') is not True:
        problems.append('contract total words exceeds int32 addressing')
    if resident_payload_bytes != 4 * rederived['total_words']:
        problems.append(f'compiled resident payload {resident_payload_bytes} != '
                        f'4*contract total_words {4 * rederived["total_words"]}')
    return problems
