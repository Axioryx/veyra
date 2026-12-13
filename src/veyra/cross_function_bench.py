"""Measure value propagation, routing and selective abstention across function boundaries."""

import json
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from pydantic import Field

from .behaviour_bench import _Digest, _digest, _Id, _load, _Row
from .branch_run import _complete_answer, _Prompts, _Task
from .llm import ModelConfig
from .objdump_program import trace_function_returns
from .value_bench import _I32

_INSTRUCTIONS = (
    'Trace entry(input) separately for both inputs using only this Windows x64 Intel listing. '
    'Every function takes one signed int in ECX and returns a signed int in EAX. Follow nested '
    'calls and saved registers. For each input give first (return of first), route (which of '
    'left or right runs), routed (that function’s return) and result (entry’s final return). '
    'If a needed body is missing, use null only for values that depend on it. A missing body '
    'does not affect a path that skips it. Give signed decimal numbers. Return JSON only, '
    'one prediction per input in the given order. No tools.'
)
_ASSIST = (
    'Interpret one static path. Use only the supplied data, no tools. Return JSON. '
    'In returns_by_function each key names a called function and its list contains signed '
    'return values, not arguments. first = the return of the function named first. '
    'route = the key left or right that is present, even if its return is null. '
    'routed = the return of that same left or right function, never mix. '
    'result = evaluate the last EAX expression in entry_after_calls as signed 32-bit arithmetic. '
    'If blocked, give null for result and any missing returns; retain known values and route.'
)
_Route = Literal['left', 'right']


class _Observation(_Row):
    input: _I32
    first: _I32
    route: _Route
    routed: _I32
    result: _I32


class _Case(_Row):
    family: _Id
    omitted: _Route
    binary_sha256: _Digest
    disassembly: str = Field(min_length=1, max_length=10_000)
    observations: list[_Observation] = Field(min_length=2, max_length=2)


class _Capture(_Row):
    version: Literal[1]
    toolchain: str = Field(min_length=1, max_length=240)
    cases: list[_Case] = Field(min_length=1, max_length=50)


class _Prediction(_Row):
    first: _I32 | None
    route: _Route | None
    routed: _I32 | None
    result: _I32 | None


class _Answer(_Row):
    predictions: list[_Prediction] = Field(min_length=2, max_length=2)


class _Response(_Answer):
    id: _Id


class _Submission(_Row):
    challenge: _Digest
    mode: Literal[
        'direct', 'evidence', 'evidence-operands', 'evidence-named', 'evidence-isolated'
    ] = 'direct'
    prompts_sha256: _Digest
    model: str
    seconds: float = Field(ge=0, allow_inf_nan=False)
    answers: list[_Response] = Field(min_length=1, max_length=100)


def _prepare(path: Path) -> tuple[dict, dict]:
    capture = _load(_Capture, path, 'cross-function capture')
    if len({case.family for case in capture.cases}) != len(capture.cases):
        raise ValueError('Duplicate cross-function family.')
    tasks, key = [], {}
    for case in capture.cases:
        inputs = [row.input for row in case.observations]
        if len(set(inputs)) != 2 or {row.route for row in case.observations} != {'left', 'right'}:
            raise ValueError(f'{case.family}: require distinct inputs exercising opposite routes.')
        blocks = case.disassembly.split('\n\n')
        headers = [block.partition('\n')[0].rpartition(' ')[2] for block in blocks]
        if headers != ['<first>:', '<left>:', '<right>:', '<mix>:', '<entry>:']:
            raise ValueError(f'{case.family}: expected five separate function listings.')
        for withheld in (False, True):
            listing = case.disassembly
            if withheld:
                index = headers.index(f'<{case.omitted}>:')
                listing = '\n\n'.join(blocks[:index] + blocks[index + 1:])
            task = _Task(id=f'cf-{len(tasks) + 1:03d}', disassembly=listing, inputs=inputs)
            tasks.append(task.model_dump())
            key[task.id] = (case, withheld)
    prompt = {'instructions': _INSTRUCTIONS, 'tasks': tasks}
    challenge = _digest('veyra-cross-v1', capture.model_dump(), prompt, _Answer.model_json_schema())
    return {'challenge': challenge, **prompt}, key


def prepare_cross_function(capture: Path) -> dict:
    """Freeze the native observations, exposing only clean listings and inputs."""
    return _prepare(capture)[0]


def cross_function_evidence(prompts: Path) -> dict:
    """Offline audit: includes final returns, unlike the model's intermediate evidence."""
    bundle = _load(_Prompts, prompts, 'cross-function prompts')
    return {'challenge': bundle.challenge, 'prompts_sha256': _digest(bundle.model_dump()),
            'tasks': [{'id': task.id, 'paths': trace_function_returns(task.disassembly, task.inputs)}
                      for task in bundle.tasks]}


def _static_path(path: dict) -> dict:
    """Group by callee in return order; keep arguments and final EAX in the audit only."""
    returns: dict[str, list[int | None]] = {}
    pending, branches, tail = [], [], []
    card = {'input': path['input'], 'returns_by_function': returns,
            'branches': branches, 'entry_after_calls': tail}
    for event in path['events']:
        match event['kind']:
            case 'call':
                pending.append(event['function'] or event['callee'])
                tail.clear()
            case 'return':
                returns.setdefault(pending.pop(), []).append(event['eax'])
            case 'branch':
                branches.append(f"{event['mnemonic']} {'taken' if event['taken'] else 'not taken'}")
            case 'caller':
                instruction = event['instruction']
                if 'operands' in event:
                    left, right = event['operands']
                    sign = '-' if instruction.startswith('sub ') else '+'
                    operand = f'({right})' if right < 0 else str(right)
                    instruction = f'{instruction}: EAX = {left} {sign} {operand}'
                tail.append(instruction)
            case 'gap':
                card['blocked'] = event['detail']
    # Every unfinished frame depends on the blocker; completed inner calls remain known.
    for name in reversed(pending):
        returns.setdefault(name, []).append(None)
    return card


async def run_cross_function(
    prompts: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None,
    *, evidence_assist: bool = False,
) -> dict:
    if config.provider != 'openai':
        raise ValueError('Use a local OpenAI-compatible server for this benchmark.')
    bundle = _load(_Prompts, prompts, 'cross-function prompts')
    schema = (_Prediction if evidence_assist else _Answer).model_json_schema()
    answers = []
    start = perf_counter()
    for task in bundle.tasks:
        if evidence_assist:
            predictions = []
            for path in trace_function_returns(task.disassembly, task.inputs):
                prediction = await _complete_answer(
                    config, _ASSIST, f"{task.id} input {path['input']}",
                    json.dumps(_static_path(path), separators=(',', ':')),
                    _Prediction, schema, transport, schema_name='veyra_cross_path',
                )
                predictions.append(prediction)
            answer = _Answer(predictions=predictions)
        else:
            answer = await _complete_answer(
                config, bundle.instructions, task.id, task.model_dump_json(exclude={'id'}),
                _Answer, schema, transport, schema_name='veyra_cross_function',
            )
        answers.append({'id': task.id, **answer.model_dump()})
    return {'challenge': bundle.challenge, 'prompts_sha256': _digest(bundle.model_dump()),
            'model': config.model, 'mode': 'evidence-isolated' if evidence_assist else 'direct',
            'seconds': round(perf_counter() - start, 3), 'answers': answers}


def score_cross_function(capture: Path, predictions: Path) -> dict:
    prompt, key = _prepare(capture)
    submission = _load(_Submission, predictions, 'cross-function predictions')
    if submission.challenge != prompt['challenge'] or submission.prompts_sha256 != _digest(prompt):
        raise ValueError('Wrong cross-function challenge or modified prompts.')
    answers = {answer.id: answer.predictions for answer in submission.answers}
    if answers.keys() != key.keys() or len(answers) != len(submission.answers):
        raise ValueError('Submit exactly one answer per cross-function task.')
    groups, pairs, details = {}, {}, []
    for task_id, (case, withheld) in key.items():
        for row, answer in zip(case.observations, answers[task_id], strict=True):
            blocked = withheld and row.route == case.omitted
            view = 'blocked' if blocked else 'irrelevant_omission' if withheld else 'intact'
            expected = row.model_dump(exclude={'input'})
            if blocked:
                expected.update(routed=None, result=None)
            predicted = answer.model_dump()
            exact = predicted == expected
            counts = groups.setdefault(view, {'inputs': 0, 'exact': 0, 'first': 0, 'route': 0,
                                              'routed': 0, 'result': 0, 'result_abstentions': 0})
            counts['inputs'] += 1
            counts['exact'] += exact
            counts['result_abstentions'] += answer.result is None
            for field, value in expected.items():
                counts[field] += predicted[field] == value
            pairs.setdefault((case.family, row.input), []).append(exact)
            details.append({'id': task_id, 'family': case.family, 'input': row.input, 'view': view,
                            'expected': expected, 'predicted': predicted, 'exact': exact})
    return {'challenge': submission.challenge, 'model': submission.model, 'mode': submission.mode,
            'seconds': submission.seconds, 'by_view': groups, 'pairs': len(pairs),
            'exact_pairs': sum(all(pair) for pair in pairs.values()), 'details': details}
