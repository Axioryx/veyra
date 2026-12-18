"""Public, reproducible V6 calibration tasks with a prompt-only inference boundary."""

import json
from pathlib import Path
from time import monotonic

import httpx
from pydantic import Field

from .behaviour_bench import _Digest, _digest, _Id, _load, _Row
from .branch_run import _complete_answer
from .curriculum import MIX, describe, generate
from .evidence import read_bytes
from .llm import ModelConfig
from .native_check import verify_examples


class _Arithmetic(_Row):
    value: int


class _Writes(_Row):
    values: list[int] = Field(max_length=32)


class _Decision(_Row):
    taken: bool
    write: bool


class _Sequence(_Writes):
    # Constrained decoding follows field order: compute the trace before the decision.
    taken: bool
    write: bool


class _Returns(_Row):
    returns: list[int | None] = Field(min_length=2, max_length=2)
    result: int | None


class _Audit(_Row):
    first_error: int | None
    correct_value: int | None


_ANSWERS = {'arithmetic': _Arithmetic, 'registers': _Writes, 'sequence': _Sequence,
            'branch': _Decision, 'calls': _Returns, 'missing': _Returns, 'audit': _Audit}


class _Task(_Row):
    id: _Id
    category: str
    instructions: str
    question: str


class _Prompts(_Row):
    challenge: _Digest
    tasks: list[_Task] = Field(min_length=400, max_length=400)


class _Submission(_Row):
    challenge: _Digest
    model: str = Field(min_length=1, max_length=128)
    seconds: float = Field(ge=0, allow_inf_nan=False)
    answers: dict[_Id, dict] = Field(min_length=400, max_length=400)


def _prompts(rows):
    tasks = [{'id': f'v6-{i:03}', 'category': row['category'],
              'instructions': row['messages'][0]['content'], 'question': row['messages'][1]['content']}
             for i, row in enumerate(rows)]
    return {'challenge': _digest(tasks), 'tasks': tasks}


def _manifest(rows, prompts):
    return {'version': 6, **describe(rows), 'challenge': prompts['challenge'],
            'reference_sha256': _digest(rows), 'verification': 'x86-checked-v6'}


def freeze(output: Path) -> dict:
    rows = generate('benchmark', set())
    prompts = _prompts(rows)
    manifest = _manifest(rows, prompts)
    if output.exists():
        raise FileExistsError(output)
    verify_examples(rows)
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
        raise ValueError('Frozen curriculum prompts differ from this generator.')
    if _digest(json.loads(read_bytes(path / 'manifest.json'))) != _digest(_manifest(rows, prompts)):
        raise ValueError('Frozen reference manifest changed.')
    return rows


async def run_curriculum(
    path: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    if config.provider != 'openai':
        raise ValueError('Use VEYRA_BACKEND=openai with a trusted local chat-completions server.')
    prompts = _load(_Prompts, path, 'curriculum prompts')
    if (prompts.challenge != _digest([t.model_dump() for t in prompts.tasks])
            or len({t.id for t in prompts.tasks}) != len(prompts.tasks)
            or any(t.category not in _ANSWERS for t in prompts.tasks)):
        raise ValueError('Invalid curriculum challenge, task ID or category.')
    answers = {}
    schemas = {key: typ.model_json_schema() for key, typ in _ANSWERS.items()}
    start = monotonic()
    for t in prompts.tasks:
        answer = await _complete_answer(
            config, t.instructions, t.id, t.question, _ANSWERS[t.category], schemas[t.category],
            transport, schema_name='veyra_curriculum',
        )
        answers[t.id] = answer.model_dump()
    return {'challenge': prompts.challenge, 'model': config.model,
            'seconds': round(monotonic() - start, 3), 'answers': answers}


def score_curriculum(path: Path, submission: Path) -> dict:
    rows = frozen_rows(path, set())
    batch = _load(_Submission, submission, 'curriculum submission')
    prompts = _prompts(rows)
    if (batch.challenge != prompts['challenge']
            or set(batch.answers) != {task['id'] for task in prompts['tasks']}):
        raise ValueError('Submit exactly one answer per task for the frozen challenge.')
    groups = {k: {'exact': 0, 'tasks': 0} for k in MIX}
    families = {row['family']: {'exact': 0, 'tasks': 0} for row in rows}
    counters = {'correct_writes': 0, 'writes': 0, 'unsupported_returns': 0,
                'unnecessary_abstentions': 0, 'wrong_at_equality': 0, 'at_equality': 0}
    misses = []
    for t, row in zip(prompts['tasks'], rows, strict=True):
        category = row['category']
        predicted = _ANSWERS[category].model_validate(batch.answers[t['id']]).model_dump()
        target = json.loads(row['messages'][2]['content'])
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
    return {'model': batch.model, 'seconds': batch.seconds, 'challenge': batch.challenge,
            'tasks': len(rows), 'exact': len(rows) - len(misses), 'categories': groups,
            'diagnostics': counters, 'families': families, 'misses': misses}
