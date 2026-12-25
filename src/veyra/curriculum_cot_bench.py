"""V8 process-supervised benchmark: the same questions as the V6 calibration set, but the
frozen label carries a leading ``work`` trace on the hidden-computation categories and the
model may emit that trace under constrained decoding (``work`` is the first schema field,
so the trace is produced before the answer). Scoring compares the answer fields only -- the
work is checkable scaffolding, not an end in itself -- so every metric matches
:mod:`veyra.curriculum_bench`, plus a ``self_consistent`` diagnostic that checks the stated
answer actually follows from the model's own work. Kept separate from the frozen V6
benchmark, which stays byte-stable. Prompt-only inference boundary; never execute input.
"""

import json
from pathlib import Path
from time import monotonic

import httpx
from pydantic import Field

from .behaviour_bench import _digest, _load, _Row
from .branch_run import _complete_answer
from .curriculum import MIX
from .curriculum_bench import _ANSWERS, _Prompts, _Submission
from .curriculum_cot import _COT, describe, generate
from .curriculum_cot_archive import _verifiable
from .evidence import read_bytes
from .llm import ModelConfig
from .native_check import verify_examples


class _CallWork(_Row):
    first: list[int] | None
    second: list[int] | None
    caller: list[int] | None


class _CotReturns(_Row):
    # work first: constrained decoding emits the bodies before the returns and result.
    work: _CallWork
    returns: list[int | None] = Field(min_length=2, max_length=2)
    result: int | None


class _CotAudit(_Row):
    work: list[int] = Field(max_length=32)
    first_error: int | None
    correct_value: int | None


_COT_ANSWERS = {**_ANSWERS, 'calls': _CotReturns, 'missing': _CotReturns, 'audit': _CotAudit}


def _prompts(rows):
    tasks = [{'id': f'v8-{i:03}', 'category': row['category'],
              'instructions': row['messages'][0]['content'],
              'question': row['messages'][1]['content']} for i, row in enumerate(rows)]
    return {'challenge': _digest(tasks), 'tasks': tasks}


def _manifest(rows, prompts):
    return {**describe(rows), 'challenge': prompts['challenge'],
            'reference_sha256': _digest(rows), 'verification': 'x86-checked-v6'}


def freeze(output: Path) -> dict:
    rows = generate('benchmark', set())
    prompts = _prompts(rows)
    manifest = _manifest(rows, prompts)
    if output.exists():
        raise FileExistsError(output)
    verify_examples(_verifiable(rows))
    output.mkdir(parents=True)
    for name, data in [('prompts', prompts), ('manifest', manifest)]:
        with (output / f'{name}.json').open('x', encoding='utf-8', newline='\n') as file:
            json.dump(data, file, indent=2)
            file.write('\n')
    return manifest


def frozen_rows(path: Path, seen: set[str]) -> list[dict]:
    rows = generate('benchmark', seen)
    prompts = _load(_Prompts, path / 'prompts.json', 'curriculum prompts').model_dump()
    if prompts != _prompts(rows):
        raise ValueError('Frozen V8 prompts differ from this generator.')
    if _digest(json.loads(read_bytes(path / 'manifest.json'))) != _digest(_manifest(rows, prompts)):
        raise ValueError('Frozen V8 reference manifest changed.')
    return rows


async def run(
    path: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    if config.provider != 'openai':
        raise ValueError('Use VEYRA_BACKEND=openai with a trusted local chat-completions server.')
    prompts = _load(_Prompts, path, 'curriculum prompts')
    if (prompts.challenge != _digest([t.model_dump() for t in prompts.tasks])
            or len({t.id for t in prompts.tasks}) != len(prompts.tasks)
            or any(t.category not in _COT_ANSWERS for t in prompts.tasks)):
        raise ValueError('Invalid curriculum challenge, task ID or category.')
    answers = {}
    schemas = {key: typ.model_json_schema() for key, typ in _COT_ANSWERS.items()}
    start = monotonic()
    for t in prompts.tasks:
        answer = await _complete_answer(
            config, t.instructions, t.id, t.question, _COT_ANSWERS[t.category],
            schemas[t.category], transport, schema_name='veyra_curriculum_cot',
        )
        answers[t.id] = answer.model_dump()
    return {'challenge': prompts.challenge, 'model': config.model,
            'seconds': round(monotonic() - start, 3), 'answers': answers}


def _answer(data: dict) -> dict:
    return {key: value for key, value in data.items() if key != 'work'}


def _follows(category: str, question: dict, work, answer: dict) -> bool:
    """Whether the stated answer follows from the model's own work trace."""
    try:
        if category in ('calls', 'missing'):
            first, second, caller = work['first'], work['second'], work['caller']
            a = first[-1] if first else None
            b = second[-1] if second else None
            result = caller[-1] if caller else None
            return answer['returns'] == [a, b] and answer['result'] == result
        proposed = question['trace']
        if len(work) != len(proposed):
            return False
        for index, (got, correct) in enumerate(zip(proposed, work, strict=True), 1):
            if got != correct:
                return answer['first_error'] == index and answer['correct_value'] == correct
        return answer['first_error'] is None and answer['correct_value'] is None
    except (KeyError, IndexError, TypeError):
        return False


def score(path: Path, submission: Path) -> dict:
    rows = frozen_rows(path, set())
    batch = _load(_Submission, submission, 'curriculum submission')
    prompts = _prompts(rows)
    if (batch.challenge != prompts['challenge']
            or set(batch.answers) != {task['id'] for task in prompts['tasks']}):
        raise ValueError('Submit exactly one answer per task for the frozen challenge.')
    groups = {k: {'exact': 0, 'tasks': 0} for k in MIX}
    families = {row['family']: {'exact': 0, 'tasks': 0} for row in rows}
    counters = {'correct_writes': 0, 'writes': 0, 'unsupported_returns': 0,
                'unnecessary_abstentions': 0, 'wrong_at_equality': 0, 'at_equality': 0,
                'cot_tasks': 0, 'self_consistent': 0}
    misses = []
    for t, row in zip(prompts['tasks'], rows, strict=True):
        category = row['category']
        raw = _COT_ANSWERS[category].model_validate(batch.answers[t['id']]).model_dump()
        predicted = _answer(raw)
        target = _answer(json.loads(row['messages'][2]['content']))
        if predicted != target:
            misses.append(t['id'])
        for stats in (groups[category], families[row['family']]):
            stats['tasks'] += 1
            stats['exact'] += predicted == target
        if category in ('registers', 'sequence'):
            counters['writes'] += len(target['values'])
            counters['correct_writes'] += sum(
                x == y for x, y in zip(target['values'], predicted['values'])
            )
        if category in ('sequence', 'branch'):
            q = json.loads(t['question'])
            value = q['operand'] if category == 'branch' else target['values'][-1]
            if value == q['branch']['threshold']:
                counters['at_equality'] += 1
                counters['wrong_at_equality'] += predicted['taken'] != target['taken']
        if category in ('missing', 'calls'):
            for x, y in zip([*target['returns'], target['result']],
                            [*predicted['returns'], predicted['result']], strict=True):
                counters['unsupported_returns'] += x is None and y is not None
                counters['unnecessary_abstentions'] += x is not None and y is None
        if category in _COT:
            counters['cot_tasks'] += 1
            counters['self_consistent'] += _follows(
                category, json.loads(t['question']), raw['work'], predicted)
    return {'model': batch.model, 'seconds': batch.seconds, 'challenge': batch.challenge,
            'tasks': len(rows), 'exact': len(rows) - len(misses), 'categories': groups,
            'diagnostics': counters, 'families': families, 'misses': misses}
