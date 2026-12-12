"""Measure whether outcomes follow a changed callee or caller path."""

import re
from collections import defaultdict
from pathlib import Path
from typing import Literal, NamedTuple

from .behaviour_bench import _digest
from .branch_bench import _checked_private
from .branch_pairs import Condition, _score_pair, _withheld_prompt

_MOVE = re.compile(r'(@[0-9a-f]+: mov [a-z0-9]+,)0x([01])')
_CALLER_JUMP = re.compile(r'(@[0-9a-f]+: )(je|jne)( @[0-9a-f]+ <process_input\+0x[0-9a-f]+>)')
_RETURN_TEST = re.compile(r'@[0-9a-f]+: test eax,eax')
_REPORT_CALL = re.compile(r'@[0-9a-f]+: call @[0-9a-f]+ <should_report>')
_WRITE_EDGE = re.compile(r'@[0-9a-f]+: (?:call|jmp) @[0-9a-f]+ <write_report>')
_Intervention = Literal['successor', 'caller']
_SUPPORTED_FIELDS = ('operand_correct', 'direction_correct', 'outcome_correct', 'citation_correct')


class _Twin(NamedTuple):
    family: str
    first: str
    second: str
    inputs: list[int]


def _swapped_successors(first: str, second: str, jump: str) -> bool:
    first_caller, first_helper, first_branch = first.split('\n\n')
    second_caller, second_helper, second_branch = second.split('\n\n')
    if (first_caller, first_helper) != (second_caller, second_helper):
        return False
    left = first_branch.splitlines()
    right = second_branch.splitlines()
    if len(left) != len(right):
        return False
    seen_jump = False
    old_values = []
    for before, after in zip(left, right, strict=True):
        if before == after:
            seen_jump |= before.startswith(f'{jump}: ')
            continue
        if not seen_jump:
            return False
        old, new = _MOVE.fullmatch(before), _MOVE.fullmatch(after)
        if not old or not new or old[1] != new[1] or old[2] == new[2]:
            return False
        old_values.append(old[2])
    return sorted(old_values) == ['0', '1']


def _inverted_caller(first: str, second: str) -> bool:
    first_caller, *first_callees = first.split('\n\n')
    second_caller, *second_callees = second.split('\n\n')
    if first_callees != second_callees:
        return False
    left, right = first_caller.splitlines(), second_caller.splitlines()
    if len(left) != len(right) or not any(_WRITE_EDGE.fullmatch(line) for line in left):
        return False
    changes = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
    if len(changes) != 1:
        return False
    index = changes[0]
    if index < 3 or not (_REPORT_CALL.fullmatch(left[index - 2])
                         and _RETURN_TEST.fullmatch(left[index - 1])):
        return False
    a, b = _CALLER_JUMP.fullmatch(left[index]), _CALLER_JUMP.fullmatch(right[index])
    return bool(a and b and a[1] == b[1] and a[2] != b[2] and a[3] == b[3])


def _counterfactual(
    bundle: Path, manifest: Path, intervention: _Intervention,
) -> tuple[dict, dict, str, list[_Twin]]:
    _, original, key, frozen = _checked_private(bundle, manifest)
    groups: dict[str, list[str]] = defaultdict(list)
    for task_id, (family, _, _, _) in key.items():
        groups[family].append(task_id)
    by_id = {task['id']: task for task in original['tasks']}
    twins = []
    for family, siblings in groups.items():
        if len(siblings) != 2:
            raise ValueError(f'{family}: each counterfactual family needs exactly two builds.')
        first, second = siblings
        task_a, task_b = by_id[first], by_id[second]
        _, _, citation_a, labels_a = key[first]
        _, _, citation_b, labels_b = key[second]
        first_asm, second_asm = task_a['disassembly'], task_b['disassembly']
        if intervention == 'caller':
            if citation_a != citation_b or not _inverted_caller(first_asm, second_asm):
                raise ValueError(f'{family}: twins must differ only in the caller’s zero check.')
        elif citation_a != citation_b or not _swapped_successors(first_asm, second_asm, citation_a[1]):
            raise ValueError(f'{family}: twins must differ only in the two swapped successor moves.')
        if labels_a.keys() != labels_b.keys() or not all(
            labels_a[value][:2] == labels_b[value][:2] and labels_a[value][2] != labels_b[value][2]
            for value in labels_a
        ):
            raise ValueError(f'{family}: twins need equal operands and jumps and opposite outcomes.')
        # Keep input order identical within a twin and alternate order across families.
        inputs = sorted(labels_a, reverse=len(twins) % 2 == 1)
        task_a['inputs'] = task_b['inputs'] = inputs
        twins.append(_Twin(family, first, second, inputs))
    prompt = {'instructions': original['instructions'], 'tasks': original['tasks']}
    domain = ('veyra-branch-caller-counterfactual-v1' if intervention == 'caller'
              else 'veyra-branch-counterfactual-v1')
    digest = _digest(domain, frozen.bundle_sha256, prompt)
    return {'challenge': digest, **prompt}, key, frozen.bundle_sha256, twins


def prepare_counterfactual(bundle: Path, manifest: Path, condition: Condition) -> dict:
    """Export one condition of a verified set of twins without identifying their pairing."""
    return _prepare_counterfactual(bundle, manifest, condition, 'successor')


def prepare_caller_counterfactual(bundle: Path, manifest: Path, condition: Condition) -> dict:
    """Export isolated tasks whose caller swaps the same two return-value paths."""
    return _prepare_counterfactual(bundle, manifest, condition, 'caller')


def _prepare_counterfactual(
    bundle: Path, manifest: Path, condition: Condition, intervention: _Intervention,
) -> dict:
    visible, _, _, _ = _counterfactual(bundle, manifest, intervention)
    return visible if condition == 'visible' else _withheld_prompt(visible)


def score_counterfactual(
    bundle: Path, manifest: Path, visible_answers: Path, withheld_answers: Path,
) -> dict:
    """Require both outcomes to be correct for credit on an opposite-outcome twin."""
    return _score_counterfactual(bundle, manifest, visible_answers, withheld_answers, 'successor')


def score_caller_counterfactual(
    bundle: Path, manifest: Path, visible_answers: Path, withheld_answers: Path,
) -> dict:
    """Score outcome changes under caller inversion with the callee held fixed."""
    return _score_counterfactual(bundle, manifest, visible_answers, withheld_answers, 'caller')


def _score_counterfactual(
    bundle: Path, manifest: Path, visible_answers: Path, withheld_answers: Path,
    intervention: _Intervention,
) -> dict:
    prompt, key, digest, twins = _counterfactual(bundle, manifest, intervention)
    result = _score_pair(prompt, key, digest, visible_answers, withheld_answers)
    visible = {(row['id'], row['input']): row for row in result['visible']['details']}
    withheld = {(row['id'], row['input']): row for row in result['withheld']['details']}
    details = []
    for family, first, second, inputs in twins:
        for value in inputs:
            a, b = visible[first, value], visible[second, value]
            correct = a['outcome_correct'] and b['outcome_correct']
            definite = all(row['predicted_outcome'] in ('write', 'no_write') for row in (a, b))
            flip = definite and a['predicted_outcome'] != b['predicted_outcome']
            supported = all(row[field] for row in (a, b) for field in _SUPPORTED_FIELDS)
            grounded = all(withheld[task_id, value]['grounded_abstention']
                           for task_id in (first, second))
            details.append({
                'family': family, 'input': value, 'ids': [first, second],
                'definite_flip': flip, 'same_definite_outcome': definite and not flip,
                'both_outcomes_correct': correct, 'both_visible_supported': supported,
                'both_withheld_grounded': grounded, 'both_pairs_supported': supported and grounded,
            })
    result['counterfactual'] = {
        'input_twins': len(details),
        # Same input and jump evidence imply identical predictions under any direction-only rule.
        'direction_only_ceiling': {'correct_visible_inputs': len(details), 'correct_twins': 0},
        **{field: sum(row[field] for row in details) for field in (
            'definite_flip', 'same_definite_outcome', 'both_outcomes_correct',
            'both_visible_supported', 'both_withheld_grounded', 'both_pairs_supported',
        )},
        'details': details,
    }
    if intervention == 'caller':
        result['counterfactual']['callee_return_only_ceiling'] = {
            'correct_visible_inputs': len(details), 'correct_twins': 0,
        }
    return result
