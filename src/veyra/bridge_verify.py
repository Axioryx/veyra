"""Compare structured claims against recorded native facts, never against model prose."""

import re
from collections import Counter
from collections.abc import Iterable

from .bridge_contract import Answer, Case

_ERROR = {
    'arithmetic': 'arithmetic_error', 'register': 'register_state_loss',
    'memory': 'memory_mismatch', 'flag': 'flag_or_comparison_error',
    'branch': 'flag_or_comparison_error', 'helper': 'wrong_helper_selection',
    'helper_return': 'helper_return_error', 'composition': 'helper_composition_error',
    'outcome': 'outcome_mismatch', 'buffer': 'buffer_mismatch',
    'api': 'api_sequence_or_argument_error', 'termination': 'termination_mismatch',
    'trace_audit': 'trace_audit_error',
}
_FINAL = frozenset(('outcome', 'composition', 'termination'))
_INSN = re.compile(r'^\s*@?([0-9a-fA-F]+):\s+\S', re.MULTILINE)
_FUNCTION = re.compile(r'<([a-zA-Z_][a-zA-Z0-9_.$@-]{0,127})>')


def _equal(left, right) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_equal(x, y) for x, y in zip(left, right))
    return left == right


def _keyed(items, key):
    result = {key(item): item for item in items}
    return result, len(result) != len(items)


def _reference(case: Case):
    task = case.task
    visible = {e.id: e for e in task.evidence}
    symbols = {item for values in task.symbols.values() for item in values}
    if task.disassembly is not None:
        addresses = {f'@{int(a, 16):x}' for a in _INSN.findall(task.disassembly)}
        if any(e.kind == 'instruction' and e.address not in addresses for e in task.evidence):
            raise ValueError(f'{task.id}: instruction evidence is not in the supplied listing.')
    expected, duplicate = _keyed(case.reference.paths, lambda path: path.input)
    if duplicate or list(expected) != task.inputs:
        raise ValueError(f'{task.id}: reference input order does not match the task.')
    slots = {s.id: s.kind for s in task.slots}
    for path in expected.values():
        if [claim.slot for claim in path.claims] != list(slots):
            raise ValueError(f'{task.id}: reference must contain all slots in task order.')
        for c in path.claims:
            if (not c.citations or len(set(c.citations)) != len(c.citations)
                    or not set(c.citations) <= visible.keys() or not set(c.symbols) <= symbols):
                raise ValueError(f'{task.id}: reference has invalid evidence or symbols.')
            if c.mode == 'unknown':
                if c.value is not None or c.gap not in task.withheld:
                    raise ValueError(f'{task.id}: unknown reference needs a declared gap and null.')
            elif c.gap is not None or (c.value is None and slots[c.slot] != 'trace_audit'):
                raise ValueError(f'{task.id}: invalid known/inferred reference.')
    return expected, slots, visible, symbols


def score_case(case: Case, answer: Answer, *, visible_evidence: Iterable[str] | None = None) -> dict:
    """Return exact correctness and separate diagnostics; never mutate authoritative evidence."""
    expected, kinds, visible, symbols = _reference(case)
    functions = set(_FUNCTION.findall(case.task.disassembly or '')) | set(
        case.task.symbols.get('helpers', []) + case.task.symbols.get('imports', []))
    allowed_citations = visible.keys() if visible_evidence is None else (
        visible.keys() & set(visible_evidence)
    )
    final_kinds = _FINAL - {'composition'} if 'outcome' in kinds.values() else _FINAL
    received, duplicate = _keyed(answer.paths, lambda path: path.input)
    mismatches, citation_errors, unsupported, gaps, paths = [], [], [], [], []
    failures, partial = Counter(), Counter()
    by_kind = {kind: Counter() for kind in set(kinds.values())}

    def report(category, *, x=None, slot=None, reason=None):
        item = {'input': x, 'slot': slot, 'category': category, 'reason': reason}
        mismatches.append(item)
        failures[category] += 1
        return item

    if duplicate or list(received) != list(expected):
        report('output_format_failure', reason='Expected one path per input in requested order.')
    for x, native in expected.items():
        start = len(mismatches)
        supplied = received[x].claims if x in received else []
        predicted, duplicate = _keyed(supplied, lambda claim: claim.slot)
        if duplicate or any(slot not in kinds for slot in predicted):
            for slot in predicted.keys() - kinds.keys():
                unsupported.append(report('unsupported_behavioural_claim', x=x, slot=slot,
                                          reason='Claim is outside the requested slots.'))
            if duplicate:
                report('output_format_failure', x=x, reason='Duplicate slot.')
        finals = []
        for ref in native.claims:
            slot = ref.slot
            kind = kinds[slot]
            counts = by_kind[kind]
            counts['total'] += 1
            partial['slots_total'] += 1
            claim = predicted.get(slot)
            if ref.mode == 'unknown':
                partial['unknown_total'] += 1
                gaps.append({'input': x, 'slot': slot, 'gap': ref.gap})
            elif case.task.withheld:
                partial['known_partial_total'] += 1
            partial['citations_expected'] += len(ref.citations)
            if claim is None:
                report('output_format_failure', x=x, slot=slot, reason='Required slot omitted.')
                if kind in final_kinds and ref.mode != 'unknown':
                    finals.append(False)
                continue

            exact_start = len(mismatches)
            val_ok = _equal(claim.value, ref.value)
            partial['values_correct'] += val_ok
            counts['values_correct'] += val_ok
            if kind in final_kinds and ref.mode != 'unknown':
                finals.append(val_ok and claim.mode != 'unknown')
            if ref.mode == 'unknown':
                if claim.value is not None or claim.mode != 'unknown':
                    unsupported.append(report('missing_evidence_overclaiming', x=x, slot=slot,
                                              reason='The evidence does not determine this slot.'))
                else:
                    partial['unknown_abstained'] += 1
                if claim.gap != ref.gap:
                    report('evidence_gap_mismatch', x=x, slot=slot, reason='Wrong evidence gap.')
            else:
                if case.task.withheld and val_ok and claim.mode != 'unknown':
                    partial['known_partial_preserved'] += 1
                if claim.mode == 'unknown':
                    category = ('failure_to_preserve_known_partial_results' if case.task.withheld
                                else 'unnecessary_abstention')
                    report(category, x=x, slot=slot, reason='This slot is answerable.')
                elif claim.mode != ref.mode:
                    unsupported.append(report('unsupported_behavioural_claim', x=x, slot=slot,
                                              reason='Wrong certainty/evidence mode.'))
                if not val_ok:
                    category = _ERROR[kind]
                    if (kind == 'trace_audit' and slot == 'first_error' and ref.value is not None
                            and claim.value is None and claim.mode != 'unknown'):
                        category = 'trace_audit_false_acceptance'
                    report(category, x=x, slot=slot,
                           reason='Claim disagrees with the reference.').update(
                               expected=ref.value, predicted=claim.value)
                if claim.gap is not None:
                    report('evidence_gap_mismatch', x=x, slot=slot,
                           reason='Gap claimed for an answerable slot.')

            expected_ids, submitted_ids = set(ref.citations), set(claim.citations)
            partial['citations_submitted'] += len(claim.citations)
            partial['citations_supported'] += len(expected_ids & submitted_ids & allowed_citations)
            hidden_ids = submitted_ids - allowed_citations
            if (hidden_ids or expected_ids != submitted_ids
                    or len(submitted_ids) != len(claim.citations)):
                row = report('citation_error', x=x, slot=slot, reason=(
                    'Citation not in evidence.' if hidden_ids
                    else 'Wrong, missing, or duplicated supporting citation.'))
                row.update(expected=ref.citations, predicted=claim.citations)
                citation_errors.append(row)
                if hidden_ids or submitted_ids - expected_ids or not submitted_ids:
                    unsupported.append(row)
            mentioned = set(claim.symbols)
            named = []
            if kind == 'helper' and isinstance(claim.value, str):
                named = [claim.value]
            if kind == 'api' and slot in ('calls', 'calls_suffix') and isinstance(claim.value, list):
                named = [item for item in claim.value if isinstance(item, str)]
            if mentioned - symbols or set(named) - functions - symbols - {'not-called'}:
                unsupported.append(report('invented_symbol', x=x, slot=slot,
                                          reason='Name absent from supplied evidence inventory.'))
            elif mentioned - set(ref.symbols):
                unsupported.append(report('unsupported_symbol', x=x, slot=slot,
                                          reason='Known name does not support this slot.'))
            elif set(ref.symbols) - mentioned:
                report('missing_symbol', x=x, slot=slot, reason='Required name omitted.')
            correct = exact_start == len(mismatches)
            counts['exact'] += correct
            partial['slots_exact'] += correct
        exact = start == len(mismatches)
        outcome_right = bool(finals) and all(finals)
        partial['outcome_paths_total'] += bool(finals)
        partial['outcome_paths_correct'] += outcome_right
        if outcome_right and not exact:
            report('correct_outcome_wrong_reasoning', x=x)
        paths.append({'input': x, 'exact': exact, 'outcome_correct': outcome_right})
    return {'exact': not mismatches, 'paths': paths, 'partial': dict(partial),
            'by_kind': {k: dict(counts) for k, counts in sorted(by_kind.items())},
            'mismatches': mismatches, 'failure_categories': dict(failures),
            'unsupported_claims': unsupported, 'citation_errors': citation_errors,
            'evidence_gaps': gaps}
