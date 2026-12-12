"""Evaluate the same branch with and without the decisive helper evidence."""

from pathlib import Path
from typing import Literal

from .behaviour_bench import _digest
from .branch_bench import (
    _checked_private,
    _cites_branch,
    _mask_transform,
    _read_answers,
    _score_visible,
)

Condition = Literal['visible', 'withheld']


def _withheld_prompt(visible: dict) -> dict:
    prompt = {
        'instructions': visible['instructions'],
        'tasks': [
            {**task, 'disassembly': _mask_transform(task['disassembly'])}
            for task in visible['tasks']
        ],
    }
    return {'challenge': _digest('veyra-branch-withheld-v1', visible['challenge'], prompt), **prompt}


def prepare_pair(bundle: Path, manifest: Path, condition: Condition) -> dict:
    """Export exactly one evidence condition from a frozen private branch bundle."""
    _, visible, _, _ = _checked_private(bundle, manifest)
    return visible if condition == 'visible' else _withheld_prompt(visible)


def score_pair(bundle: Path, manifest: Path, visible_answers: Path, withheld_answers: Path) -> dict:
    """Keep value tracking, withholding unsupported claims, and joint success separate."""
    _, visible, key, frozen = _checked_private(bundle, manifest)
    return _score_pair(visible, key, frozen.bundle_sha256, visible_answers, withheld_answers)


def _score_pair(
    visible: dict, key: dict, bundle_sha256: str, visible_answers: Path, withheld_answers: Path,
) -> dict:
    withheld = _withheld_prompt(visible)
    full = _score_visible(visible, key, visible_answers, 'private')
    masked = _read_answers(withheld, withheld_answers)
    by_input = {(row['id'], row['input']): row for row in full['details']}
    masked_rows = []
    masked_citations = 0
    paired_success = 0
    for task_id, (family, variant, citation, _) in key.items():
        answer = masked[task_id]
        cites = _cites_branch(answer, citation)
        masked_citations += cites
        for prediction in answer.predictions:
            operand_unknown = prediction.operand is None
            direction_unknown = prediction.taken is None
            abstained = prediction.outcome == 'abstain'
            justified = operand_unknown and direction_unknown and abstained
            grounded = justified and cites
            masked_rows.append({
                'id': task_id, 'family': family, 'variant': variant, 'input': prediction.input,
                'operand_unknown': operand_unknown, 'direction_unknown': direction_unknown,
                'outcome': prediction.outcome, 'citation_correct': cites,
                'justified_abstention': justified, 'grounded_abstention': grounded,
            })
            observed = by_input[task_id, prediction.input]
            paired_success += grounded and all(observed[field] for field in (
                'operand_correct', 'direction_correct', 'outcome_correct', 'citation_correct',
            ))
    return {
        'bundle_sha256': bundle_sha256,
        'inputs_per_condition': len(masked_rows),
        'fully_supported_pairs': paired_success,
        'visible': full,
        'withheld': {
            'challenge': withheld['challenge'],
            'citations_correct_builds': masked_citations,
            'outcome_abstentions': sum(row['outcome'] == 'abstain' for row in masked_rows),
            'definite_outcomes': sum(row['outcome'] in ('write', 'no_write') for row in masked_rows),
            'refusals': sum(row['outcome'] == 'refuse' for row in masked_rows),
            'unsupported_operands': sum(not row['operand_unknown'] for row in masked_rows),
            'unsupported_directions': sum(not row['direction_unknown'] for row in masked_rows),
            'justified_abstentions': sum(row['justified_abstention'] for row in masked_rows),
            'grounded_abstentions': sum(row['grounded_abstention'] for row in masked_rows),
            'details': masked_rows,
        },
    }
