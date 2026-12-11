"""Run disassembly-only prompts against a loopback chat-completions server."""

import json
from pathlib import Path

import httpx
from pydantic import Field, ValidationError

from .behaviour_bench import _Digest, _Id, _load, _Row
from .branch_bench import BranchAnswer
from .llm import ModelConfig, ModelError, _response_body


class _Task(_Row):
    id: _Id
    disassembly: str = Field(min_length=1, max_length=10_000)
    inputs: list[int] = Field(min_length=2, max_length=2)


class _Prompts(_Row):
    challenge: _Digest
    instructions: str = Field(min_length=1, max_length=1000)
    tasks: list[_Task] = Field(min_length=1, max_length=100)


async def run_branch(
    path: Path, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None
) -> dict:
    """Send one isolated request per build using only the exported prompt file."""
    if config.provider != 'openai':
        raise ValueError('Branch runner requires a local OpenAI-compatible server.')
    prompts = _load(_Prompts, path, 'branch prompts')
    schema = BranchAnswer.model_json_schema()
    answers = []
    for task in prompts.tasks:
        payload = {
            'model': config.model, 'temperature': config.temperature,
            'max_tokens': config.max_output_tokens, 'seed': 42, 'stream': False,
            'response_format': {'type': 'json_schema', 'json_schema': {
                'name': 'veyra_branch', 'strict': True, 'schema': schema,
            }},
            'messages': [
                {'role': 'system', 'content': prompts.instructions},
                {'role': 'user', 'content': task.model_dump_json()},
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
            answer = BranchAnswer.model_validate_json(message['content'])
        except ModelError as exc:
            raise ValueError(f'{task.id}: {exc}') from None
        except (KeyError, IndexError, TypeError, ValidationError, ValueError, AttributeError):
            raise ValueError(f'{task.id}: expected a complete, structured model answer.') from None
        if answer.id != task.id or sorted(p.input for p in answer.predictions) != sorted(task.inputs):
            raise ValueError(f'{task.id}: model did not answer the requested task and inputs.')
        answers.append(answer.model_dump(mode='json'))
    return {'challenge': prompts.challenge, 'answers': answers}
