"""Separate input interference, local instruction errors and inconsistent helper returns."""

import re
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import httpx
from pydantic import Field

from .behaviour_bench import _Digest, _digest, _Id, _load, _Row
from .branch_run import _complete_answer, _Task
from .llm import ModelConfig
from .state_bench import _INSTRUCTIONS, _checkpoints, _Prediction, _prepare, score_state

_STEP = (
    'Execute exactly one Intel-syntax x86-64 instruction. before gives the values of its '
    'source operands before execution. Return value: the signed decimal 32-bit value of the '
    'destination register AFTER the instruction. Use null only if unknown. JSON only, no tools.'
)
_SLOT = 'DWORD PTR [rbp+0x10]'
_LEA = re.compile(r'\[(r[acd]x)(?:\+(r[acd]x)\*([1248]))?([+-]0x[0-9a-f]+)?\]')


class _Solo(_Task):
    inputs: list[int] = Field(min_length=1, max_length=1)
    checkpoints: list[str] = Field(min_length=1, max_length=64)


class _Operation(_Row):
    id: _Id
    instruction: str = Field(min_length=1, max_length=128)
    before: dict[str, int] = Field(min_length=1, max_length=2)


class _Prompts(_Row):
    challenge: _Digest
    singles: list[_Solo] = Field(min_length=1, max_length=128)
    operations: list[_Operation] = Field(min_length=1, max_length=4032)


class _SingleAnswer(_Row):
    predictions: list[_Prediction] = Field(min_length=1, max_length=1)


class _Value(_Row):
    value: int | None


class _Answers(_Row):
    challenge: _Digest
    prompts_sha256: _Digest
    model: str
    seconds: float = Field(ge=0, allow_inf_nan=False)
    singles: dict[_Id, _Prediction]
    operations: dict[_Id, int | None]


def _operands(listing: str, x: int, steps: dict[str, int | None]):
    """Replay observed writes, not computed answers. Only the bundled straight-line subset."""
    registers = {'ecx': x}
    for line in listing.split('\n\n')[1].splitlines()[1:]:
        address, text = line.split(': ', 1)
        if text == 'ret':
            return
        if text in ('push rbp', 'mov rbp,rsp', 'pop rbp'):
            continue
        if text == f'mov {_SLOT},ecx':
            registers[_SLOT] = registers['ecx']
            continue
        op, _, args = text.partition(' ')
        dest, _, src = args.partition(',')
        if dest not in ('eax', 'edx', 'ecx') or steps.get(address) is None:
            raise ValueError(f'Unsupported register checkpoint at {address}.')
        if op == 'lea' and (match := _LEA.fullmatch(src)):
            # Only the low 32 address bits affect these LEA destinations.
            before = {}
            for source in match.group(1, 2):
                if source is None:
                    continue
                reg = 'e' + source[1:]
                if reg not in registers:
                    raise ValueError('Missing LEA register in observed register history.')
                before[source] = registers[reg] & 0xffffffff
        elif op in ('mov', 'xor', 'add', 'sub', 'and', 'sar', 'imul'):
            names = [] if op == 'mov' else [dest]
            if not re.fullmatch(r'0x[0-9a-f]+|[0-9]+', src):
                names.append(src)
            if any(name not in registers for name in names):
                raise ValueError('Missing source in observed register history.')
            before = {name: registers[name] for name in names}
        else:
            raise ValueError(f'Unsupported instruction in state controls: {text}')
        yield address, text, before
        registers[dest] = steps[address]


def prepare_controls(capture: Path) -> dict:
    prompt, key = _prepare(capture)
    singles, operations = [], []
    for task in prompt['tasks']:
        build, view = key[task['id']]
        if view == 'reverse':
            continue
        listing = task['disassembly']
        points = _checkpoints(listing)
        slots = [f'{a} {dest}' if op != 'ret' else 'RET eax' for a, op, dest in points]
        for i, run in enumerate(build.runs):
            ident = f'{task["id"]}-{i}'
            singles.append(_Solo(id=ident, disassembly=listing, inputs=[run.input],
                                 checkpoints=slots))
            if view == 'missing':
                continue
            operands = _operands(listing, run.input, run.steps)
            for j, (point, (address, text, before)) in enumerate(
                zip(points[:-1], operands, strict=True)
            ):
                if point[0] != address:
                    raise ValueError('Instruction does not match the checkpoint.')
                operations.append(_Operation(id=f'{ident}-{j}', instruction=text, before=before))
    challenge = _digest('state-controls-v1', prompt['challenge'], _INSTRUCTIONS, _STEP,
                        _SingleAnswer.model_json_schema(), _Value.model_json_schema())
    return _Prompts(challenge=challenge, singles=singles, operations=operations).model_dump()


async def run_controls(prompts: Path, config: ModelConfig,
                       transport: httpx.AsyncBaseTransport | None = None) -> dict:
    if config.provider != 'openai':
        raise ValueError('State controls require a local OpenAI-compatible server.')
    bundle = _load(_Prompts, prompts, 'state controls')
    singles, operations = {}, {}
    start = perf_counter()
    for task in bundle.singles:
        schema = _SingleAnswer.model_json_schema()
        n = len(task.checkpoints)
        schema['$defs']['_Prediction']['properties']['values'].update(minItems=n, maxItems=n)
        answer = await _complete_answer(
            config, _INSTRUCTIONS, task.id, task.model_dump_json(exclude={'id'}),
            _SingleAnswer, schema, transport, schema_name='veyra_state',
        )
        if len(answer.predictions[0].values) != n:
            raise ValueError(f'{task.id}: missing or extra checkpoint.')
        singles[task.id] = answer.predictions[0]
    schema = _Value.model_json_schema()
    for op in bundle.operations:
        answer = await _complete_answer(
            config, _STEP, op.id, op.model_dump_json(exclude={'id'}),
            _Value, schema, transport, schema_name='veyra_step',
        )
        operations[op.id] = answer.value
    return _Answers(challenge=bundle.challenge, prompts_sha256=_digest(bundle.model_dump()),
                    model=config.model, seconds=round(perf_counter() - start, 3),
                    singles=singles, operations=operations).model_dump()


def _audit(points, expected, pred, counts):
    values = pred['values']
    if len(values) != len(points):
        raise ValueError('Expected one value per state checkpoint.')
    correct = [a == b for a, b in zip(values, expected['values'], strict=True)]
    # RET is a separate prediction. Use only the model's own last accumulator write.
    last = next(i for i in reversed(range(len(points) - 1)) if points[i][2] in ('eax', 'rax'))
    eax, returned = values[last], values[-1]
    if eax is not None:
        eax = (eax + 2**31) % 2**32 - 2**31
    conflict = eax is not None and returned is not None and eax != returned
    projected = eax if conflict else returned
    effect = pred['taken'] == expected['taken'] and pred['write'] == expected['write']
    trace = all(correct[:-1])
    repaired = projected == expected['values'][-1]
    counts.update(inputs=1, writes=len(correct) - 1, correct_writes=sum(correct[:-1]),
                  trace_exact=int(trace), returned=int(correct[-1]),
                  taken=int(pred['taken'] == expected['taken']),
                  write=int(pred['write'] == expected['write']),
                  exact=int(trace and effect and correct[-1]),
                  conflicts=int(conflict), unchecked=int(eax is None or returned is None),
                  fixed=int(repaired and not correct[-1]), harmed=int(correct[-1] and not repaired),
                  projected_returned=int(repaired),
                  projected_exact=int(trace and effect and repaired))
    return {'last_eax': eax, 'conflict': conflict, 'projected_return': projected}


def score_controls(capture: Path, paired: Path, predictions: Path) -> dict:
    prompt = prepare_controls(capture)
    result = _load(_Answers, predictions, 'control predictions')
    baseline = score_state(capture, paired)
    if (result.challenge != prompt['challenge'] or result.prompts_sha256 != _digest(prompt)
            or result.model != baseline['model']):
        raise ValueError('Mismatched state controls, paired model or frozen challenge.')
    for section in ('singles', 'operations'):
        if getattr(result, section).keys() != {t['id'] for t in prompt[section]}:
            raise ValueError(f'Incomplete or unexpected {section} answers.')
    pairs = {(r['id'], r['input']): r for r in baseline['details']}
    reverse = {(r['family'], r['variant'], r['input']): r['predicted']
               for r in baseline['details'] if r['view'] == 'reverse'}
    groups, by_op, missing = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    details = []
    for task in prompt['singles']:
        ident = task['id']
        x, = task['inputs']
        row = pairs[ident.rpartition('-')[0], x]
        solo = result.singles[ident].model_dump()
        points = _checkpoints(task['disassembly'])
        if len(solo['values']) != len(points):
            raise ValueError('Expected one value per state checkpoint.')
        if row['view'] == 'missing':
            for mode, pred in [('paired', row['predicted']), ('single', solo)]:
                claims = pred['values'][0], pred['taken'], pred['write']
                guesses = sum(v is not None for v in claims)
                missing[mode].update(inputs=1, abstained=int(not guesses), claims=guesses)
            continue
        modes = {'forward': row['predicted'], 'single': solo,
                 'reverse': reverse[row['family'], row['variant'], x]}
        expected = row['expected']
        audits = {mode: _audit(points, expected, pred, groups[mode]) for mode, pred in modes.items()}
        for i, (_, op, _) in enumerate(points[:-1]):
            value = result.operations[f'{ident}-{i}']
            truth = expected['values'][i]
            solo_ok = solo['values'][i] == truth
            by_op[op].update(writes=1, single=int(solo_ok), isolated=int(value == truth),
                             rescued=int(not solo_ok and value == truth),
                             lost=int(solo_ok and value != truth))
        details.append({'id': ident, 'family': row['family'], 'input': x, 'variant': row['variant'],
                        'expected': expected, 'audits': audits})
    total = Counter()
    for counts in by_op.values():
        total.update(counts)
    return {'challenge': result.challenge, 'model': result.model, 'seconds': result.seconds,
            'groups': dict(groups), 'missing': dict(missing), 'by_operation': dict(by_op),
            'isolated': total, 'details': details}
