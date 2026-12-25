"""V9 benchmark: the same frozen questions as V6/V8 for the model's three categories, but
``calls``/``missing`` labels are symbolic routes the verifier resolves, and ``audit`` keeps
the V8 process-supervised label. The model emits a route (or, for audit, a work trace) under
constrained decoding; scoring resolves the route with :func:`veyra.curriculum_route.resolve_calls`
and compares the resulting answer to the frozen V6 answer, so the arithmetic is the
verifier's and what is measured is the model's data-flow / abstention / comprehension choice.

Diagnostics make the routing story explicit: ``over_abstention`` (dropped a recoverable
body), ``mis_bound`` (routed a present body to the wrong source), ``routed_over_gap`` (tried
to route a body with no evidence) and ``unsupported`` (such a route that still produced a
number -- zero by construction, since the verifier refuses a null source). ``audit`` reuses
the V8 ``self_consistent`` check. Kept separate from the frozen V6/V8 benchmarks, which stay
byte-stable. Prompt-only inference boundary; never execute input.
"""

import json
from pathlib import Path
from time import monotonic
from typing import Literal

import httpx
from pydantic import Field

from .behaviour_bench import _Digest, _digest, _Id, _load, _Row
from .branch_run import _complete_answer
from .curriculum_bench import _Task
from .curriculum_cot_bench import _CotAudit, _follows
from .curriculum_route import MODEL, ROUTED, describe, generate, resolve_calls, v6_answer
from .evidence import read_bytes
from .llm import ModelConfig
from .native_check import verify_examples

_Source = Literal['input', '@first', '@second']


class _OneReg(_Row):
    ecx: _Source


class _CallerRegs(_Row):
    eax: _Source
    edx: _Source
    ecx: _Source


class _FirstStep(_Row):
    regs: _OneReg


class _SecondStep(_Row):
    regs: _OneReg


class _CallerStep(_Row):
    regs: _CallerRegs


class _CallRoute(_Row):
    first: _FirstStep | None
    second: _SecondStep | None
    caller: _CallerStep | None


class _Calls(_Row):
    route: _CallRoute


_ANSWERS = {'calls': _Calls, 'missing': _Calls, 'audit': _CotAudit}

# The V9 benchmark is the 100 model-answered tasks only (arith/reg/seq/branch are
# verifier-dispatched, not model rows), so its prompt/submission sizes differ from V6/V8.
_SIZE = 100


class _Prompts(_Row):
    challenge: _Digest
    tasks: list[_Task] = Field(min_length=_SIZE, max_length=_SIZE)


class _Submission(_Row):
    challenge: _Digest
    model: str = Field(min_length=1, max_length=128)
    seconds: float = Field(ge=0, allow_inf_nan=False)
    answers: dict[_Id, dict] = Field(min_length=_SIZE, max_length=_SIZE)


def _verifiable(rows: list[dict]) -> list[dict]:
    """Copies whose assistant label is the resolved V6 answer, for the native x86 check."""
    out = []
    for row in rows:
        question = json.loads(row['messages'][1]['content'])
        target = json.loads(row['messages'][2]['content'])
        answer = v6_answer(row['category'], question, target)
        out.append({**row, 'messages': [row['messages'][0], row['messages'][1],
                    {'role': 'assistant', 'content': json.dumps(answer, separators=(',', ':'))}]})
    return out


def _prompts(rows):
    tasks = [{'id': f'v9-{i:03}', 'category': row['category'],
              'instructions': row['messages'][0]['content'],
              'question': row['messages'][1]['content']} for i, row in enumerate(rows)]
    return {'challenge': _digest(tasks), 'tasks': tasks}


def _manifest(rows, prompts):
    return {**describe(rows), 'routed': list(ROUTED), 'challenge': prompts['challenge'],
            'reference_sha256': _digest(rows), 'verification': 'x86-checked-v6-resolved'}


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
        raise ValueError('Frozen V9 prompts differ from this generator.')
    if _digest(json.loads(read_bytes(path / 'manifest.json'))) != _digest(_manifest(rows, prompts)):
        raise ValueError('Frozen V9 reference manifest changed.')
    return rows


async def run(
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
            config, t.instructions, t.id, t.question, _ANSWERS[t.category],
            schemas[t.category], transport, schema_name='veyra_curriculum_route',
        )
        answers[t.id] = answer.model_dump()
    return {'challenge': prompts.challenge, 'model': config.model,
            'seconds': round(monotonic() - start, 3), 'answers': answers}


def _score_calls(question, route, counters) -> dict:
    """Resolve the route and tally per-body routing decisions against the ground truth."""
    answer = v6_answer('calls', question, {'route': route})
    ground = resolve_calls(question, _call_ground(question))
    resolved = {'first': answer['returns'][0], 'second': answer['returns'][1],
                'caller': answer['result']}
    truth = {'first': ground['returns'][0], 'second': ground['returns'][1],
             'caller': ground['result']}
    for key in ('first', 'second', 'caller'):
        present = truth[key] is not None
        routed = route.get(key) is not None
        counters['bodies'] += present
        if not routed:
            counters['abstained'] += 1
            counters['over_abstention'] += present
        elif not present:
            counters['routed_over_gap'] += 1
            counters['unsupported'] += resolved[key] is not None
        elif resolved[key] != truth[key]:
            counters['mis_bound'] += 1
    return answer


def _call_ground(question):
    """Ground-truth route from the question alone: route a body iff it is present upstream."""
    present_first = question['first'] is not None
    present_second = question['second'] is not None and present_first
    present_caller = present_second
    return {'first': {'regs': {'ecx': 'input'}} if present_first else None,
            'second': {'regs': {'ecx': '@first'}} if present_second else None,
            'caller': {'regs': {'eax': '@second', 'edx': '@first', 'ecx': 'input'}}
            if present_caller else None}


def score(path: Path, submission: Path) -> dict:
    rows = frozen_rows(path, set())
    batch = _load(_Submission, submission, 'curriculum submission')
    prompts = _prompts(rows)
    if (batch.challenge != prompts['challenge']
            or set(batch.answers) != {task['id'] for task in prompts['tasks']}):
        raise ValueError('Submit exactly one answer per task for the frozen challenge.')
    groups = {k: {'exact': 0, 'tasks': 0} for k in MODEL}
    families = {row['family']: {'exact': 0, 'tasks': 0} for row in rows}
    counters = {'bodies': 0, 'abstained': 0, 'over_abstention': 0, 'mis_bound': 0,
                'routed_over_gap': 0, 'unsupported': 0, 'audit_tasks': 0, 'self_consistent': 0}
    misses = []
    for t, row in zip(prompts['tasks'], rows, strict=True):
        category = row['category']
        question = json.loads(t['question'])
        raw = _ANSWERS[category].model_validate(batch.answers[t['id']]).model_dump()
        target = json.loads(row['messages'][2]['content'])
        truth = v6_answer(category, question, target)
        if category in ROUTED:
            predicted = _score_calls(question, raw['route'], counters)
        else:
            counters['audit_tasks'] += 1
            counters['self_consistent'] += _follows(category, question, raw['work'],
                                                     {k: v for k, v in raw.items() if k != 'work'})
            predicted = {k: v for k, v in raw.items() if k != 'work'}
        if predicted != truth:
            misses.append(t['id'])
        for stats in (groups[category], families[row['family']]):
            stats['tasks'] += 1
            stats['exact'] += predicted == truth
    return {'model': batch.model, 'seconds': batch.seconds, 'challenge': batch.challenge,
            'tasks': len(rows), 'exact': len(rows) - len(misses), 'categories': groups,
            'diagnostics': counters, 'families': families, 'misses': misses}
