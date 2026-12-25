"""Local-only checkpoint promotion against the frozen mixed omission cases."""

import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path

from .bridge_contract import Answer, Case
from .bridge_prefix import verifier_contract
from .bridge_runner import _claim_index, _mixed_proof, _partition_score, _view
from .bridge_suite import load_cases
from .evidence import read_bytes

GATE_FILE = 'checkpoint-gate.json'
GATE_FAMILY = 'stub-ledger'
GATE_MODE = 'mixed-remainder'
_EXPECTED = {
    'stub-ledger.missing-first': {'mixed_paths': 6, 'known': 6, 'unknown': 48},
    'stub-ledger.missing-middle': {'mixed_paths': 4, 'known': 4, 'unknown': 8},
    'stub-ledger.missing-final': {'mixed_paths': 4, 'known': 6, 'unknown': 6},
}
_BUDGET = {'context_length': 4096, 'max_output_tokens': 768, 'temperature': 0.0,
           'timeout_seconds': 180.0, 'seed': 42, 'decoding_protocol': 'evidence-first-v4',
           'request_bytes': 12 * 1024, 'claims_per_request': 10,
           'context_enforced_by': 'local server'}
_MINIMUM = {'known_exact': 12, 'unknown_exact': 60, 'mixed_exact_paths': 7,
            'exact_paths_per_omission': 1, 'citation_precision_percent': 95}


def _projection(case: Case):
    view, _ = _view(case.task, GATE_MODE, None)
    if view is None:
        raise ValueError(f'{case.task.id}: no withheld view for the checkpoint gate.')
    visible = {e.id for e in view.evidence}
    contract = verifier_contract(case.task, visible)
    if contract is None:
        raise ValueError(f'{case.task.id}: no supported local continuation contract.')
    proof, probes = _mixed_proof(contract, view)
    if proof is None:
        raise ValueError(f'{case.task.id}: no mixed probes on the reached omission paths.')
    prefix = _claim_index(proof)
    remaining = {}
    unknown = 0
    for path in case.reference.paths:
        unresolved = [c for c in path.claims if c.slot not in prefix[path.input]]
        if unresolved:
            remaining[path.input] = {c.slot for c in unresolved}
            known = {c.slot for c in unresolved if c.mode != 'unknown'}
            if known != probes.get(path.input) or len(known) == len(unresolved):
                raise ValueError(f'{case.task.id}: the remainder is no longer mixed.')
            unknown += len(unresolved) - len(known)
    shape = {'mixed_paths': len(remaining), 'known': sum(map(len, probes.values())),
             'unknown': unknown}
    if shape != _EXPECTED[case.task.id]:
        raise ValueError(f'{case.task.id}: the checkpoint gate shape changed.')
    return visible, prefix, probes, remaining


def checkpoint_plan(challenge: str, validation: list[Case]) -> dict:
    cases = {c.task.id: c for c in validation if c.family == GATE_FAMILY and c.task.id in _EXPECTED}
    if set(cases) != _EXPECTED.keys():
        raise ValueError('The frozen validation split is missing one or more mixed gate cases.')
    for case in cases.values():
        _projection(case)
    return {'version': 1, 'suite_challenge': challenge, 'split': 'validation',
            'excluded_family': GATE_FAMILY, 'mode': GATE_MODE, 'tasks': _EXPECTED,
            'budget': _BUDGET, 'minimum': _MINIMUM}


def _threshold_failures(totals: Counter, cases: dict[str, dict], minimum: dict) -> list[str]:
    reasons = []
    for metric in ('known_exact', 'unknown_exact', 'mixed_exact_paths'):
        if totals[metric] < minimum[metric]:
            reasons.append(f'{metric}: {totals[metric]} < {minimum[metric]}')
    precision = minimum['citation_precision_percent']
    if (not totals['citations_submitted']
            or 100 * totals['citations_supported'] < precision * totals['citations_submitted']):
        reasons.append(f'Model citation precision is below {precision}%.')
    for task, counts in cases.items():
        if counts.get('mixed_exact_paths', 0) < minimum['exact_paths_per_omission']:
            reasons.append(f'{task}: no exact mixed path.')
    return reasons


def _row_score(case: Case, row: dict) -> tuple[dict, list[str]]:
    visible, prefix, probes, remaining = _projection(case)
    submission = row['assisted']
    statuses = submission['request_statuses']
    issues = []
    if (submission['status'] != 'ok' or not statuses or any(s != 'ok' for s in statuses)
            or len(statuses) != submission['requests_planned']):
        issues.append(f'{case.task.id}: incomplete or ungrounded model requests.')
    if submission['answer'] is None:
        return {}, issues + [f'{case.task.id}: no saved answer.']
    answer = Answer.model_validate(submission['answer'])
    slots = [s.id for s in case.task.slots]
    if ([p.input for p in answer.paths] != case.task.inputs
            or any([c.slot for c in p.claims] != slots for p in answer.paths)):
        return {}, issues + [f'{case.task.id}: saved answer shape does not match the frozen task.']
    actual = _claim_index(answer)
    if any(actual[x].get(slot) != claim for x, claims in prefix.items()
           for slot, claim in claims.items()):
        issues.append(f'{case.task.id}: a verifier-owned claim was modified.')
    mixed = _partition_score(case, remaining, actual, visible)
    known = _partition_score(case, probes, actual, visible)['partial'].get('slots_exact', 0)
    partial = mixed['partial']
    return {
        'known_exact': known, 'unknown_exact': partial.get('slots_exact', 0) - known,
        'mixed_exact_paths': mixed['exact_paths'],
        'citations_supported': partial.get('citations_supported', 0),
        'citations_submitted': partial.get('citations_submitted', 0),
        'citations_expected': partial.get('citations_expected', 0),
    }, issues


def check_checkpoint(suite: Path, plan: dict, report: Path, adapter: Path | None) -> dict:
    """Rescore saved local answers; never accept model or report summary metrics on trust."""
    manifest, validation = load_cases(suite, 'validation')
    if plan != checkpoint_plan(manifest['challenge'], validation):
        raise ValueError('Checkpoint plan does not match the canonical frozen gate.')
    data = json.loads(read_bytes(report))
    evaluation = data.get('evaluation') or {}
    modes = evaluation.get('modes') or {}
    budget = evaluation.get('budget') or {}
    tasks = data.get('tasks') or []
    if (data.get('suite_challenge') != plan['suite_challenge'] or data.get('split') != plan['split']
            or len(tasks) != len(plan['tasks']) or set(tasks) != plan['tasks'].keys()
            or set(modes) != {GATE_MODE} or evaluation.get('provider') != 'openai'
            or evaluation.get('model') != 'veyra-v7'
            or data.get('device') != 'Radeon Vulkan0; 33/33 layers'
            or any(budget.get(k) != v for k, v in plan['budget'].items())):
        raise ValueError('Expected the pinned local Vulkan mixed-remainder report with no examples.')
    rows = modes[GATE_MODE].get('details') or []
    by_id = {r['id']: r for r in rows}
    if len(rows) != len(plan['tasks']) or set(by_id) != plan['tasks'].keys():
        raise ValueError('The saved evaluation must contain each gate case exactly once.')
    reasons = []
    reported_digest = data.get('adapter_sha256')
    if adapter is None:
        reasons.append('Supply the exact local adapter GGUF to verify checkpoint identity.')
    else:
        with adapter.open('rb') as file:
            digest = file_digest(file, 'sha256').hexdigest()
        if digest != reported_digest:
            reasons.append('The report is not bound to the supplied adapter SHA-256.')
    totals = Counter({key: 0 for key in ('known_exact', 'unknown_exact', 'mixed_exact_paths',
                                        'citations_supported', 'citations_submitted')})
    cases = {}
    for case in validation:
        if case.task.id not in by_id:
            continue
        metrics, issues = _row_score(case, by_id[case.task.id])
        totals.update(metrics)
        cases[case.task.id] = metrics
        reasons.extend(issues)
    reasons.extend(_threshold_failures(totals, cases, plan['minimum']))
    return {'pass': not reasons, 'suite_challenge': plan['suite_challenge'],
            'mode': GATE_MODE, 'adapter_sha256': reported_digest, 'totals': dict(totals),
            'cases': cases, 'minimum': plan['minimum'], 'reasons': reasons}
