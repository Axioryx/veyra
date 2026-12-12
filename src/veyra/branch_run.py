"""Run disassembly-only prompts against a loopback chat-completions server."""

import json
from pathlib import Path
from typing import Literal

import httpx
from pydantic import Field, ValidationError

from .behaviour_bench import _Digest, _Id, _load, _Row
from .branch_bench import BranchAnswer
from .branch_values import evaluate_jumps, evaluate_operands, evaluate_successors
from .llm import ModelConfig, ModelError, _response_body

_ASSIST_GUIDE = (
    'Use the disassembly and the supplied static comparison_operands. Use the signed operand '
    'for each matching input when status is computed. helper_unavailable means the decisive '
    'helper is missing; leave the operand, direction, and outcome unknown, but still cite '
    'the branch if visible. unsupported means the evaluator could not compute a value; '
    'it supplies no result. '
)
_OPERAND_NOTE = (
    _ASSIST_GUIDE + 'This evidence is not an execution trace and does not supply '
    'jump direction, the file outcome, or citations.'
)
_JUMP_GUIDE = (
    'Use a non-null taken value for the jump immediately after the CMP in '
    'should_report, not any jump in process_input. A null taken value supplies no direction. '
)
_OUTCOME_LIMIT = (
    'This evidence is not an execution trace and does not supply the file outcome or citations.'
)
_JUMP_NOTE = (
    _ASSIST_GUIDE + _JUMP_GUIDE + 'Follow the appropriate path in the disassembly to determine '
    'whether control reaches write_report. ' + _OUTCOME_LIMIT
)
_SUCCESSOR_NOTE = (
    _ASSIST_GUIDE + _JUMP_GUIDE + 'A non-null report_return is the signed EAX value when '
    'should_report returns to process_input after the selected successor; null supplies no '
    'return value. Follow the caller, using how process_input tests this returned EAX '
    'to decide whether control reaches write_report. Do not map taken directly to file outcome. '
    + _OUTCOME_LIMIT
)
_Assist = Literal['operand', 'jump', 'successor']
_ASSIST = {
    'operand': (_OPERAND_NOTE, evaluate_operands),
    'jump': (_JUMP_NOTE, evaluate_jumps),
    'successor': (_SUCCESSOR_NOTE, evaluate_successors),
}


class _Task(_Row):
    id: _Id
    disassembly: str = Field(min_length=1, max_length=10_000)
    inputs: list[int] = Field(min_length=2, max_length=2)


class _Prompts(_Row):
    challenge: _Digest
    instructions: str = Field(min_length=1, max_length=1000)
    tasks: list[_Task] = Field(min_length=1, max_length=100)


async def _complete_answer[T: _Row](
    config: ModelConfig, instructions: str, task_id: str, task_json: str,
    answer_type: type[T], schema: dict, transport: httpx.AsyncBaseTransport | None,
    *, schema_name: str = 'veyra_branch',
) -> T:
    payload = {
        'model': config.model, 'temperature': config.temperature,
        'max_tokens': config.max_output_tokens, 'seed': 42, 'stream': False,
        'response_format': {'type': 'json_schema', 'json_schema': {
            'name': schema_name, 'strict': True, 'schema': schema,
        }},
        'messages': [
            {'role': 'system', 'content': instructions},
            {'role': 'user', 'content': task_json},
        ],
    }
    try:
        raw = await _response_body(
            config.base_url + '/v1/chat/completions',
            json.dumps(payload, ensure_ascii=True).encode('ascii'), transport, config.timeout,
        )
        choice = json.loads(raw)['choices'][0]
        message = choice['message']
        if choice['finish_reason'] != 'stop' or message.get('tool_calls'):
            raise ModelError('Incomplete response or unexpected tool request.')
        return answer_type.model_validate_json(message['content'])
    except ModelError as exc:
        raise ValueError(f'{task_id}: {exc}') from None
    except (KeyError, IndexError, TypeError, ValidationError, ValueError, AttributeError):
        raise ValueError(f'{task_id}: expected a complete, structured model answer.') from None


async def run_branch(
    path: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None
) -> dict:
    """Send one isolated request per build using only the exported prompt file."""
    return await _run_branch(path, config, transport)


async def run_assisted_branch(
    path: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None
) -> dict:
    """Replay frozen inputs with operands derived only from that prompt's disassembly."""
    return await _run_branch(path, config, transport, mode='operand')


async def run_jump_assisted_branch(
    path: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None
) -> dict:
    """Replay with a statically computed operand and its decisive jump direction."""
    return await _run_branch(path, config, transport, mode='jump')


async def run_successor_assisted_branch(
    path: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None
) -> dict:
    """Replay with a statically computed callee return, not a file outcome."""
    return await _run_branch(path, config, transport, mode='successor')


def branch_operands(path: Path) -> dict:
    """Export operand evidence without an inference server or access to private labels."""
    return _branch_evidence(path, 'operand')


def branch_jumps(path: Path) -> dict:
    """Export operand and direction evidence without private labels or native traces."""
    return _branch_evidence(path, 'jump')


def branch_successors(path: Path) -> dict:
    """Export callee return evidence derived only from the exported disassembly."""
    return _branch_evidence(path, 'successor')


def _branch_evidence(path: Path, mode: _Assist) -> dict:
    prompts = _load(_Prompts, path, 'branch prompts')
    _, evaluate = _ASSIST[mode]
    return {
        'challenge': prompts.challenge,
        'tasks': [{'id': task.id, 'comparison_operands': evaluate(
            task.disassembly, task.inputs,
        )} for task in prompts.tasks],
    }


async def _run_branch(
    path: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None, *,
    mode: _Assist | None = None,
) -> dict:
    if config.provider != 'openai':
        raise ValueError('Branch runner requires a local OpenAI-compatible server.')
    prompts = _load(_Prompts, path, 'branch prompts')
    schema = BranchAnswer.model_json_schema()
    instructions = prompts.instructions
    if mode:
        note, evaluate = _ASSIST[mode]
        instructions = instructions.removeprefix('Use only the Intel-syntax disassembly. ')
        instructions = f'{instructions}\n\n{note}'
    answers = []
    for task in prompts.tasks:
        if mode:
            task_json = json.dumps({
                **task.model_dump(),
                'comparison_operands': evaluate(task.disassembly, task.inputs),
            })
        else:
            task_json = task.model_dump_json()
        answer = await _complete_answer(
            config, instructions, task.id, task_json,
            BranchAnswer, schema, transport,
        )
        if answer.id != task.id or sorted(p.input for p in answer.predictions) != sorted(task.inputs):
            raise ValueError(f'{task.id}: model did not answer the requested task and inputs.')
        answers.append(answer.model_dump(mode='json'))
    return {'challenge': prompts.challenge, 'answers': answers}
