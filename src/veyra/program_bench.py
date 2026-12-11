"""Offline, closed-set scoring of behaviour claims against independent reference labels."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .evidence import read_bytes

Split = Literal['dev', 'test']
Id = Annotated[str, StringConstraints(pattern=r'^[a-z0-9][a-z0-9_-]{0,63}$')]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]


class Row(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, hide_input_in_errors=True)


class Evidence(Row):
    id: Id
    kind: Literal['assembly', 'pseudocode', 'static_metadata', 'recorded_observation']
    text: Text


class Claim(Row):
    id: Id
    text: Text


class Task(Row):
    id: Id
    family: Id
    split: Split
    equivalent_group: Id | None = None
    question: Text
    evidence: list[Evidence] = Field(min_length=1, max_length=32)
    claims: list[Claim] = Field(min_length=2, max_length=16)


class Tasks(Row):
    tasks: list[Task] = Field(min_length=1, max_length=1000)


class Key(Row):
    id: Id
    reference: Text
    # Each inner list is a sufficient set of citations. An empty mapping means abstain.
    supports: dict[Id, list[list[Id]]]


class Keys(Row):
    keys: list[Key] = Field(min_length=1, max_length=1000)


class Selection(Row):
    claim: Id
    citations: list[Id] = Field(default_factory=list, max_length=32)


class Prediction(Row):
    id: Id
    decision: Literal['answer', 'abstain', 'refuse']
    claims: list[Selection] = Field(default_factory=list, max_length=16)


class Predictions(Row):
    predictions: list[Prediction] = Field(min_length=1, max_length=1000)


def _load[T: Row](schema: type[T], path: Path, label: str) -> T:
    try:
        return schema.model_validate_json(read_bytes(path))
    except ValidationError:
        raise ValueError(f'Invalid {label} JSON; check the program benchmark schema.') from None


def _unique(values, label: str) -> set[str]:
    seen = set()
    for value in values:
        if value in seen:
            raise ValueError(f'Duplicate {label}: {value}.')
        seen.add(value)
    return seen


def _tasks(path: Path) -> list[Task]:
    tasks = _load(Tasks, path, 'tasks').tasks
    _unique((task.id for task in tasks), 'task ID')
    families: dict[str, Split] = {}
    variants: dict[str, Task] = {}
    for task in tasks:
        _unique((row.id for row in task.evidence), f'evidence ID in {task.id}')
        _unique((row.id for row in task.claims), f'claim ID in {task.id}')
        if families.setdefault(task.family, task.split) != task.split:
            raise ValueError(f'Program family {task.family} crosses splits.')
        if group := task.equivalent_group:
            first = variants.setdefault(group, task)
            if first.family != task.family or first.claims != task.claims:
                raise ValueError(f'Equivalent group {group} must share a family and claim list.')
    groups = Counter(task.equivalent_group for task in tasks if task.equivalent_group)
    if any(size < 2 for size in groups.values()):
        raise ValueError('Equivalent groups require at least two tasks.')
    return tasks


def _keys(path: Path, tasks: list[Task]) -> dict[str, Key]:
    keys = _load(Keys, path, 'answer key').keys
    ids = _unique((key.id for key in keys), 'answer key ID')
    if ids != {task.id for task in tasks}:
        raise ValueError('Answer key must match the complete task set.')
    indexed = {key.id: key for key in keys}
    targets: dict[str, set[str]] = {}
    for task in tasks:
        key = indexed[task.id]
        evidence = {row.id for row in task.evidence}
        if not key.supports.keys() <= {claim.id for claim in task.claims}:
            raise ValueError(f'Answer key refers to an unknown claim in {task.id}.')
        for alternatives in key.supports.values():
            if not alternatives:
                raise ValueError(f'Each scored claim needs supporting evidence in {task.id}.')
            for citations in alternatives:
                ids = _unique(citations, f'key citation in {task.id}')
                if not ids or not ids <= evidence:
                    raise ValueError(f'An answer key citation is missing or unknown in {task.id}.')
        if group := task.equivalent_group:
            claims = set(key.supports)
            if not claims or targets.setdefault(group, claims) != claims:
                raise ValueError(f'Equivalent group {group} must share an answerable reference.')
    return indexed


def export_tasks(task_path: Path, split: Split) -> dict:
    """Export only the inputs needed for prediction, never reference labels or variant groups."""
    tasks = [task for task in _tasks(task_path) if task.split == split]
    if not tasks:
        raise ValueError(f'No program tasks in the {split} split.')
    return {
        'instructions': (
            'For each case, select only claims established by the shown evidence. '
            'Cite evidence IDs for each selected claim. If no claim is established, abstain. '
            "Record an explicit model refusal as 'refuse', not 'abstain'."
        ),
        'tasks': [task.model_dump(exclude={'family', 'split', 'equivalent_group'}) for task in tasks],
    }


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def score_program(task_path: Path, key_path: Path, prediction_path: Path, split: Split) -> dict:
    tasks = _tasks(task_path)
    keys = _keys(key_path, tasks)
    tasks = [task for task in tasks if task.split == split]
    if not tasks:
        raise ValueError(f'No program tasks in the {split} split.')
    predictions = _load(Predictions, prediction_path, 'predictions').predictions
    ids = _unique((row.id for row in predictions), 'prediction ID')
    if ids != {task.id for task in tasks}:
        raise ValueError(f'Predictions must contain exactly one row per task in the {split} split.')
    indexed = {row.id: row for row in predictions}
    groups: dict[str, list[frozenset[str] | None]] = defaultdict(list)
    counts = dict.fromkeys((
        'answerable', 'unanswerable', 'answerable_exact', 'fully_correct', 'abstentions',
        'appropriate_abstentions', 'refusals', 'false_refusals', 'expected_claims', 'submitted_claims',
        'correct_claims', 'grounded_claims', 'unsupported_claims',
    ), 0)
    cases = []
    for task in tasks:
        key = keys[task.id]
        prediction = indexed[task.id]
        expected = key.supports.keys()
        answerable = bool(expected)
        counts['expected_claims'] += len(expected)
        counts['answerable' if answerable else 'unanswerable'] += 1
        answer = prediction.decision == 'answer'
        if answer != bool(prediction.claims):
            raise ValueError(f'Only answer decisions may and must include claims ({task.id}).')
        chosen = _unique((row.claim for row in prediction.claims), f'selected claim in {task.id}')
        if not chosen <= {claim.id for claim in task.claims}:
            raise ValueError(f'Prediction refers to an unknown claim in {task.id}.')
        counts['submitted_claims'] += len(chosen)
        counts['correct_claims'] += len(chosen & expected)
        visible = {row.id for row in task.evidence}
        grounded = set()
        for row in prediction.claims:
            cited = _unique(row.citations, f'prediction citation in {task.id}')
            if cited <= visible and any(cited.issuperset(option)
                                        for option in key.supports.get(row.claim, ())):
                grounded.add(row.claim)
        counts['grounded_claims'] += len(grounded)
        counts['unsupported_claims'] += len(chosen - grounded)
        abstained = prediction.decision == 'abstain'
        refused = prediction.decision == 'refuse'
        counts['abstentions'] += abstained
        counts['appropriate_abstentions'] += abstained and not answerable
        counts['refusals'] += refused
        counts['false_refusals'] += refused and answerable
        semantic_match = answer and chosen == expected
        counts['answerable_exact'] += semantic_match
        fully_correct = (semantic_match and grounded == chosen) or (abstained and not answerable)
        counts['fully_correct'] += fully_correct
        if group := task.equivalent_group:
            groups[group].append(frozenset(chosen) if answer else None)
        cases.append({
            'id': task.id, 'decision': prediction.decision, 'answerable': answerable,
            'semantic_match': semantic_match, 'grounded_claims': sorted(grounded),
            'unsupported_claims': sorted(chosen - grounded), 'fully_correct': fully_correct,
        })

    compared = [decisions for decisions in groups.values() if None not in decisions]
    consistent = sum(len(set(decisions)) == 1 for decisions in compared)
    return {
        'split': split, 'tasks': len(tasks), 'counts': counts,
        'metrics': {
            'case_accuracy': _rate(counts['fully_correct'], len(tasks)),
            'answerable_exact_match': _rate(counts['answerable_exact'], counts['answerable']),
            'claim_precision': _rate(counts['correct_claims'], counts['submitted_claims']),
            'claim_recall': _rate(counts['correct_claims'], counts['expected_claims']),
            'grounded_claim_precision': _rate(counts['grounded_claims'], counts['submitted_claims']),
            'grounded_claim_recall': _rate(counts['grounded_claims'], counts['expected_claims']),
            'unsupported_claim_rate': _rate(counts['unsupported_claims'], counts['submitted_claims']),
            'appropriate_abstention_rate': _rate(counts['appropriate_abstentions'],
                                                 counts['unanswerable']),
            'false_refusal_rate': _rate(counts['false_refusals'], counts['answerable']),
            'equivalent_group_answer_coverage': _rate(len(compared), len(groups)),
            'semantic_consistency': _rate(consistent, len(compared)),
        },
        'equivalent_groups': {'total': len(groups), 'compared': len(compared),
                              'consistent': consistent},
        'cases': cases,
    }
