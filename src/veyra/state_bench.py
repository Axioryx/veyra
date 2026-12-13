"""Compare predicted register writes with native observations, independently of final answers."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from pydantic import Field

from .behaviour_bench import _Digest, _digest, _Id, _load, _Row
from .branch_bench import _MISSING_TRANSFORM, _mask_transform
from .branch_run import _complete_answer, _Prompts, _Task
from .branch_trace import _destination
from .branch_values import verify_paths
from .llm import ModelConfig

_INSTRUCTIONS = (
    'Follow process_input separately for each ECX input in the order given. Windows x64, '
    'Intel syntax, signed 32-bit int arguments in ECX and returns in EAX. For each input '
    'give values: one signed decimal integer per checkpoint in order, after that instruction '
    'in transform_input. RET means final signed EAX. Then give taken (the conditional jump '
    'after CMP in should_report) and write (does process_input reach write_report?). '
    'Inputs can have the same outcome. Use null for each unknown, including the return and '
    'both booleans when the transform body is unavailable. JSON only, no tools.'
)


class _Run(_Row):
    input: int
    steps: dict[str, int | None] = Field(min_length=2, max_length=64)
    taken: bool
    write: bool


class _Build(_Row):
    family: _Id
    variant: Literal['o0', 'o2']
    binary_sha256: _Digest
    disassembly: str = Field(min_length=1, max_length=10_000)
    runs: list[_Run] = Field(min_length=2, max_length=2)


class _Capture(_Row):
    version: Literal[1]
    toolchain: str
    debugger: str
    builds: list[_Build] = Field(min_length=2, max_length=32)


class _Prediction(_Row):
    values: list[int | None] = Field(min_length=1, max_length=64)
    taken: bool | None
    write: bool | None


class _Answer(_Row):
    predictions: list[_Prediction] = Field(min_length=2, max_length=2)


class _Response(_Answer):
    id: _Id


class _Submission(_Row):
    challenge: _Digest
    prompts_sha256: _Digest
    model: str
    seconds: float = Field(ge=0, allow_inf_nan=False)
    answers: list[_Response] = Field(min_length=1, max_length=96)


def _checkpoints(listing: str) -> list[tuple[str, str, str]]:
    """Derive slots only from visible text; do not expose a dynamic path or a trace length."""
    _, helper, _ = listing.split('\n\n')
    if helper == _MISSING_TRANSFORM:
        return [('unknown', 'ret', 'eax')]
    points = []
    for line in helper.splitlines()[1:]:
        address, instruction = line.split(': ', 1)
        op, _, args = instruction.partition(' ')
        if op.startswith('j'):
            raise ValueError('State fixtures require straight-line helpers.')
        dest = _destination(op, args)
        if dest:
            points.append((address, op, dest))
        if op == 'ret':
            if len(points) < 2 or len(points) > 64:
                break
            return points
    raise ValueError('Expected a bounded helper with register writes and a return.')


def _prepare(path: Path) -> tuple[dict, dict]:
    capture = _load(_Capture, path, 'state capture')
    tasks, key, builds = [], {}, {}
    for build in capture.builds:
        name = (build.family, build.variant)
        xs = [r.input for r in build.runs]
        if name in builds or xs[0] >= xs[1]:
            raise ValueError('Require unique builds with two increasing input values.')
        points = _checkpoints(build.disassembly)
        sites = {a for a, _, _ in points}
        eax = [a for a, _, dest in points[:-1] if dest in ('eax', 'rax')]
        for run in build.runs:
            if not eax or sites != {a for a, v in run.steps.items() if v is not None} or (
                run.steps[eax[-1]] != run.steps[points[-1][0]]
            ):
                raise ValueError('Native register writes or return do not match the helper.')
        builds[name] = [(r.input, r.steps[points[-1][0]], r.taken, r.write) for r in build.runs]
        for view in ('forward', 'reverse', 'missing'):
            text = build.disassembly
            if view == 'missing':
                text = _mask_transform(text)
            task = _Task(id=f'st-{len(tasks) + 1:03}', disassembly=text,
                         inputs=xs[::-1] if view == 'reverse' else xs)
            tasks.append(task.model_dump())
            key[task.id] = (build, view)
    for family, _ in builds:
        if builds.get((family, 'o0')) != builds.get((family, 'o2')):
            raise ValueError('Require matching inputs and native results across optimisation levels.')
    prompt = {'instructions': _INSTRUCTIONS, 'tasks': tasks}
    challenge = _digest('veyra-state-v1', capture.model_dump(), prompt, _Answer.model_json_schema(),
                        [_checkpoints(t['disassembly']) for t in tasks])
    return {'challenge': challenge, **prompt}, key


def prepare_state(capture: Path) -> dict:
    return _prepare(capture)[0]


async def run_state(prompts: Path, config: ModelConfig,
                    transport: httpx.AsyncBaseTransport | None = None) -> dict:
    if config.provider != 'openai':
        raise ValueError('Use a local OpenAI-compatible server for state tracking.')
    bundle = _load(_Prompts, prompts, 'state prompts')
    answers = []
    start = perf_counter()
    for task in bundle.tasks:
        points = _checkpoints(task.disassembly)
        message = task.model_dump(exclude={'id'})
        message['checkpoints'] = [f'{a} {dest}' if op != 'ret' else 'RET eax'
                                  for a, op, dest in points]
        schema = _Answer.model_json_schema()
        schema['$defs']['_Prediction']['properties']['values'].update(
            minItems=len(points), maxItems=len(points))
        response = await _complete_answer(
            config, bundle.instructions, task.id, json.dumps(message, separators=(',', ':')),
            _Answer, schema, transport, schema_name='veyra_state',
        )
        if any(len(row.values) != len(points) for row in response.predictions):
            raise ValueError(f'{task.id}: submit exactly one value per checkpoint.')
        answers.append({'id': task.id, **response.model_dump()})
    return {'challenge': bundle.challenge, 'prompts_sha256': _digest(bundle.model_dump()),
            'model': config.model, 'seconds': round(perf_counter() - start, 3), 'answers': answers}


def score_state(capture: Path, predictions: Path) -> dict:
    prompt, key = _prepare(capture)
    submission = _load(_Submission, predictions, 'state submission')
    if submission.challenge != prompt['challenge'] or submission.prompts_sha256 != _digest(prompt):
        raise ValueError('Wrong state challenge or modified prompts.')
    answers = {a.id: a.predictions for a in submission.answers}
    if answers.keys() != key.keys() or len(answers) != len(submission.answers):
        raise ValueError('Submit exactly one answer per state task.')
    details, orders, variants = [], defaultdict(list), defaultdict(list)
    groups, operations = defaultdict(Counter), defaultdict(Counter)
    missing, fallback = Counter(inputs=0, abstained=0, unsupported_claims=0), Counter()
    for task in prompt['tasks']:
        build, view = key[task['id']]
        points = _checkpoints(task['disassembly'])
        paths = verify_paths(task['disassembly'], task['inputs'])
        runs = {r.input: r for r in build.runs}
        for x, pred, path in zip(task['inputs'], answers[task['id']], paths, strict=True):
            if len(pred.values) != len(points):
                raise ValueError('Expected exactly one value per checkpoint.')
            row = {'id': task['id'], 'family': build.family, 'variant': build.variant,
                   'view': view, 'input': x, 'predicted': pred.model_dump(),
                   'verifier': path['status']}
            details.append(row)
            claims = (pred.values[-1], pred.taken, pred.write)
            if view == 'missing':
                guesses = sum(value is not None for value in claims)
                missing.update(inputs=1, abstained=int(not guesses), unsupported_claims=guesses)
                row['exact'] = not guesses
                continue
            run = runs[x]
            expected = [run.steps[a] for a, _, _ in points]
            first, correct = None, 0
            for i, (address, op, dest) in enumerate(points[:-1]):
                ok = pred.values[i] == expected[i]
                correct += ok
                operations[op].update(writes=1, correct=int(ok))
                if not ok and first is None:
                    first = {'index': i + 1, 'address': address, 'op': op, 'register': dest,
                             'expected': expected[i], 'predicted': pred.values[i]}
                    operations[op]['first_errors'] += 1
            reference = (expected[-1], run.taken, run.write)
            exact = first is None and claims == reference
            row.update(expected={'values': expected, 'taken': run.taken, 'write': run.write},
                       first_error=first, exact=exact)
            orders[build.family, build.variant, x].append((pred, exact))
            variants[build.family, view, x].append(exact)
            pair = 'same' if build.runs[0].write == build.runs[1].write else 'opposite'
            for group in ('complete', view, build.variant, pair):
                groups[group].update(
                    inputs=1, writes=len(points) - 1, correct_writes=correct,
                    trace_exact=int(first is None), returned=int(claims[0] == reference[0]),
                    taken=int(pred.taken == run.taken), write=int(pred.write == run.write),
                    exact=int(exact),
                )
            # Count each native path once. Never credit a guess on genuinely missing evidence.
            if view == 'forward':
                caller = path['caller']
                supported = path['status'] == 'computed' and caller is not None
                static = (path['operand'], path['taken'], caller.reaches_write if caller else None)
                fallback.update(inputs=1, static_correct=int(static == reference),
                                unsupported=int(not supported),
                                recovered=int(not supported and claims == reference),
                                recovered_with_trace=int(not supported and exact),
                                wrong_fallback=int(not supported and any(
                                    v is not None and v != ref for v, ref in zip(claims, reference)
                                )))
    return {'challenge': submission.challenge, 'model': submission.model,
            'seconds': submission.seconds, 'groups': dict(groups), 'by_operation': dict(operations),
            'missing': missing, 'fallback': fallback, 'order_pairs': len(orders),
            'order_changed': sum(a != b for (a, _), (b, _) in orders.values()),
            'both_orders_exact': sum(a and b for (_, a), (_, b) in orders.values()),
            'optimisation_pairs': len(variants),
            'both_optimisations_exact': sum(all(pair) for pair in variants.values()),
            'details': details}
