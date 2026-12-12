"""Score exact signed register values without asking for branch or program outcomes."""

from pathlib import Path
from typing import Annotated, Literal

import httpx
from pydantic import Field

from .behaviour_bench import _Digest, _digest, _Id, _load, _Row
from .branch_run import _complete_answer, _Prompts, _Task
from .llm import ModelConfig

_INSTRUCTIONS = (
    'Read only the supplied Intel-syntax Windows x64 disassembly. At function entry, ECX '
    'contains the given signed 32-bit input. Track the instructions through RET and return the '
    'final EAX value as a signed decimal 32-bit integer for each input. Arithmetic wraps to 32 '
    'bits. Match the task id and input values exactly. If you cannot determine a value, return '
    'null for that input. Return only JSON; do not use any tools.'
)
_I32 = Annotated[int, Field(ge=-(1 << 31), le=(1 << 31) - 1)]


class _Case(_Task):
    inputs: list[_I32] = Field(min_length=2, max_length=2)
    operation: _Id
    expected: list[_I32] = Field(min_length=2, max_length=2)


class _Reference(_Row):
    version: Literal[1]
    toolchain: str = Field(min_length=1, max_length=240)
    binary_sha256: _Digest
    cases: list[_Case] = Field(min_length=1, max_length=100)


class _Prediction(_Row):
    input: _I32
    value: _I32 | None


class _Answer(_Row):
    id: _Id
    predictions: list[_Prediction] = Field(min_length=2, max_length=2)


class _Submission(_Row):
    challenge: _Digest
    answers: list[_Answer] = Field(min_length=1, max_length=100)


def _prepare(path: Path) -> tuple[dict, list[_Case]]:
    reference = _load(_Reference, path, 'private value reference')
    if len({case.id for case in reference.cases}) != len(reference.cases):
        raise ValueError('Each value task must have a unique ID.')
    tasks = []
    for case in reference.cases:
        if case.inputs[0] == case.inputs[1]:
            raise ValueError(f'{case.id}: expected two distinct signed 32-bit inputs.')
        tasks.append(case.model_dump(include={'id', 'disassembly', 'inputs'}))
    prompt = {'instructions': _INSTRUCTIONS, 'tasks': tasks}
    challenge = _digest('veyra-value-v1', reference.model_dump(mode='json'), prompt,
                        _Answer.model_json_schema())
    return {'challenge': challenge, **prompt}, reference.cases


def prepare_value(reference: Path) -> dict:
    """Export only disassembly and inputs, bound to an exact private reference."""
    prompt, _ = _prepare(reference)
    return prompt


def _checked_predictions(answer: _Answer, task: _Task) -> dict[int, int | None]:
    predictions = {row.input: row.value for row in answer.predictions}
    if answer.id != task.id or predictions.keys() != set(task.inputs):
        raise ValueError(f'{task.id}: expected exactly one prediction per requested input.')
    return predictions


async def run_value(
    prompt_file: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    """Send one isolated request per task without opening any reference file."""
    if config.provider != 'openai':
        raise ValueError('Value runner requires a local OpenAI-compatible server.')
    prompts = _load(_Prompts, prompt_file, 'value prompts')
    schema = _Answer.model_json_schema()
    answers = []
    for task in prompts.tasks:
        answer = await _complete_answer(
            config, prompts.instructions, task.id, task.model_dump_json(),
            _Answer, schema, transport, schema_name='veyra_value',
        )
        _checked_predictions(answer, task)
        answers.append(answer.model_dump(mode='json'))
    return {'challenge': prompts.challenge, 'answers': answers}


def score_value(reference: Path, predictions: Path) -> dict:
    """Report exact and abstained values separately by operation."""
    prompt, cases = _prepare(reference)
    submission = _load(_Submission, predictions, 'value submission')
    if submission.challenge != prompt['challenge']:
        raise ValueError('Value submission uses the wrong challenge.')
    answers = {answer.id: answer for answer in submission.answers}
    if answers.keys() != {case.id for case in cases} or len(answers) != len(submission.answers):
        raise ValueError('Submit exactly one answer per value task.')
    details = []
    by_operation = {}
    for case in cases:
        rows = _checked_predictions(answers[case.id], case)
        counts = by_operation.setdefault(case.operation, {'inputs': 0, 'correct': 0, 'abstained': 0})
        for value, expected in zip(case.inputs, case.expected, strict=True):
            predicted = rows[value]
            correct = predicted == expected
            details.append({'id': case.id, 'operation': case.operation, 'input': value,
                            'expected': expected, 'predicted': predicted, 'correct': correct})
            counts['inputs'] += 1
            counts['correct'] += correct
            counts['abstained'] += predicted is None
    return {
        'challenge': prompt['challenge'],
        **{key: sum(counts[key] for counts in by_operation.values())
           for key in ('inputs', 'correct', 'abstained')},
        'by_operation': by_operation,
        'details': details,
    }
