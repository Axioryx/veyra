"""Build v4 training examples from new, debugger-observed, benign arithmetic programs."""

import hashlib
import json
import operator
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .behaviour_lab import (
    _branch_source,
    _compile_fixture,
    _Fixture,
    _native_tools,
    _path_tool,
    _run,
    _toolchain,
)
from .branch_bench import _evidence, _mask_transform
from .branch_corpus import _assembly_key, _Example, _observe_branch
from .branch_trace import TraceAnswer, validate_trace
from .evidence import read_bytes
from .state_bench import _INSTRUCTIONS, _checkpoints, prepare_state
from .state_controls import _LEA, _STEP, _operands, prepare_controls

_SEQUENCE = (
    'Trace this straight-line prefix of transform_input with the given ECX input. '
    'For each checkpoint in order give the signed 32-bit destination value after that '
    'instruction. Stop at the last checkpoint. Return JSON with values only. No tools.'
)


@dataclass(frozen=True)
class _Family:
    name: str
    expression: str
    reference: Callable[[int], int]


# Keep the C programs independent of the scorer. No external code or binaries are executed.
_TRAIN = (
    _Family('band-credit', '((input ^ 83) + 19) & 109', lambda x: ((x ^ 83) + 19) & 109),
    _Family('scaled-lanes', '((input & 91) - 23) ^ 55', lambda x: ((x & 91) - 23) ^ 55),
    _Family('trim-shift', '((input + 71) >> 2) ^ 45', lambda x: ((x + 71) >> 2) ^ 45),
    _Family('parity-offset', '(input ^ (input >> 3)) - 101', lambda x: (x ^ (x >> 3)) - 101),
    _Family('slice-credit', '(input & 93) - (input >> 2)', lambda x: (x & 93) - (x >> 2)),
    _Family('tilted-bits', '(input ^ 73) - (input & 54)', lambda x: (x ^ 73) - (x & 54)),
    _Family('window-xor', '((input - 41) & 111) ^ 51', lambda x: ((x - 41) & 111) ^ 51),
    _Family('scaled-mask', '(input & 43) * (input - 107)', lambda x: (x & 43) * (x - 107)),
    _Family('skew-product', '(input ^ 23) * (input >> 4)', lambda x: (x ^ 23) * (x >> 4)),
    _Family('two-bands', '(input & 51) * ((input >> 2) & 29)', lambda x: (x & 51) * ((x >> 2) & 29)),
    _Family('reverse-range', '(269 - input) ^ 109', lambda x: (269 - x) ^ 109),
    _Family('difference-mask', '((input ^ 67) - (input >> 1)) & 61',
            lambda x: ((x ^ 67) - (x >> 1)) & 61),
    _Family('recode-offset', '((input + 33) ^ 87) - 103', lambda x: ((x + 33) ^ 87) - 103),
    _Family('crossed-shift', '(input >> 1) ^ ((input - 37) & 85)',
            lambda x: (x >> 1) ^ ((x - 37) & 85)),
)
_VALIDATION = (
    _Family('shifted-credit', '((input >> 2) ^ 89) - (input & 37)',
            lambda x: ((x >> 2) ^ 89) - (x & 37)),
    _Family('skewed-band', '((input - 53) ^ 59) & 77', lambda x: ((x - 53) ^ 59) & 77),
)
_PROGRAMS = _TRAIN + _VALIDATION
# Distinct program families, not examples selected from benchmark failures. The final
# two families are held out across all compiler variants, inputs and task types.
_BOUNDARIES = (
    _Family('fold-margin', '(input ^ 41) - 31', lambda x: (x ^ 41) - 31),
    _Family('block-product', '(input >> 3) * (input & 7) - 5', lambda x: (x >> 3) * (x & 7) - 5),
    _Family('offset-key', '(input - 25) ^ 29', lambda x: (x - 25) ^ 29),
    _Family('keyed-product', '(input & 15) * ((input >> 4) ^ 7) - 9',
            lambda x: (x & 15) * ((x >> 4) ^ 7) - 9),
    _Family('upper-rebate', '((input >> 2) ^ 37) - 11', lambda x: ((x >> 2) ^ 37) - 11),
    _Family('low-window', '((input - 27) & 127) - 49', lambda x: ((x - 27) & 127) - 49),
    _Family('biased-key', '((input + 13) ^ 92) - 47', lambda x: ((x + 13) ^ 92) - 47),
    _Family('bucket-key', '((input + 39) >> 3) ^ 61', lambda x: ((x + 39) >> 3) ^ 61),
    _Family('masked-rebate', '((input ^ 46) & 127) - 36', lambda x: ((x ^ 46) & 127) - 36),
    _Family('difference-key', '((input - 15) ^ 74) - 53', lambda x: ((x - 15) ^ 74) - 53),
    _Family('shift-window', '((input >> 2) & 127) - 28', lambda x: ((x >> 2) & 127) - 28),
    _Family('crossed-key', '((input ^ 54) + 21) ^ 101', lambda x: ((x ^ 54) + 21) ^ 101),
    _Family('window-adjust', '((input & 127) + 43) ^ 117', lambda x: ((x & 127) + 43) ^ 117),
    _Family('biased-shift', '((input ^ 102) >> 2) - 54', lambda x: ((x ^ 102) >> 2) - 54),
    _Family('folded-window', '((input - 23) & 127) ^ 86', lambda x: ((x - 23) & 127) ^ 86),
    _Family('shifted-margin', '((input >> 1) ^ 79) - 34', lambda x: ((x >> 1) ^ 79) - 34),
)
_DECISION = (
    'The supplied signed 32-bit operand is the input to should_report. Follow the Intel '
    'listing. Return JSON with taken (the conditional jump after CMP) and write '
    '(the function returns nonzero). Do not use tools.'
)
_LIMIT = 4 * 1024 * 1024


def _plan(index):
    program = _PROGRAMS[index]
    inputs = tuple(62 + index + 47 * n for n in range(6))
    values = sorted(program.reference(x) for x in inputs)
    threshold = next(v for v in values[3:] if v > values[0])
    return program, inputs, threshold, bool(index % 2)


def _boundary_plan(index):
    program = _BOUNDARIES[index]
    threshold = 3 * index
    # Pick real inputs for adjacent outputs, not hypothetical edits to a captured trace.
    inputs = range(1, 769)
    values = {x: program.reference(x) for x in inputs}
    near = [next(x for x in inputs if values[x] == threshold + delta) for delta in (-1, 0, 1)]
    lower = sorted((x for x in inputs if values[x] < threshold - 1), key=values.get)
    upper = sorted((x for x in inputs if values[x] > threshold + 1), key=values.get)
    xs = (*near, lower[0], lower[len(lower) // 2], upper[len(upper) // 2])
    return program, xs, threshold, bool(index % 2)


def _capture(plan, tools, root):
    program, inputs, threshold, on_taken = plan
    gcc, objdump, gdb = tools
    fixture = _Fixture(program.name, _branch_source('jl', threshold, program.expression, on_taken),
                       0, inputs, ('transform_input', 'should_report'))
    builds = []
    for variant in ('o0', 'o2'):
        exe, digest, assembly = _compile_fixture(gcc, objdump, root, fixture, variant)
        listing, _ = _evidence(assembly, 'jl')
        runs = [_observe_branch(gdb, exe, exe.parent / f'run-{x}', x, assembly, 'jl', trace=True)
                for x in inputs]
        builds.append({'family': program.name, 'optimization': variant, 'binary_sha256': digest,
                       'disassembly': listing, 'runs': runs})
    return builds


def _canonical(task):
    return _assembly_key(json.dumps(task, sort_keys=True, separators=(',', ':')))


def _verify_step(text, before, expected):
    op, args = text.split(' ', 1)
    dest, src = args.split(',')
    if op == 'lea':
        base, index, scale, offset = _LEA.fullmatch(src).groups()
        value = before[base] + (before[index] * int(scale) if index else 0)
        if offset:
            value += int(offset, 0)
    else:
        operand = before[src] if src in before else int(src, 0)
        functions = {'xor': operator.xor, 'and': operator.and_, 'sub': operator.sub,
                     'add': operator.add, 'imul': operator.mul, 'sar': operator.rshift}
        value = operand if op == 'mov' else functions[op](before[dest], operand)
    if (value + 2**31) % 2**32 - 2**31 != expected:
        raise ValueError('Native transition disagrees with its source operands.')


def _example(build, system, question, answer):
    return _Example(family=build['family'], binary_sha256=build['binary_sha256'],
                    optimization=build['optimization'], messages=[
                        {'role': 'system', 'content': system},
                        {'role': 'user', 'content': json.dumps(question, separators=(',', ':'))},
                        {'role': 'assistant', 'content': json.dumps(answer, separators=(',', ':'))},
                    ])


def _path(build, runs, missing=False):
    listing = build['disassembly']
    points = _checkpoints(listing)
    slots = [f'{a} {reg}' for a, _, reg in points[:-1]] + ['RET eax']
    task = {'disassembly': _mask_transform(listing) if missing else listing,
            'inputs': [r['input'] for r in runs],
            'checkpoints': ['RET eax'] if missing else slots}
    predictions = []
    for run in runs:
        steps = dict(run['steps'])
        predictions.append({'values': [None] if missing else [steps[a] for a, _, _ in points],
                            'taken': None if missing else run['taken'],
                            'write': None if missing else run['outcome'] == 'write'})
    return _example(build, _INSTRUCTIONS, task, {'predictions': predictions})


def _boundary_examples(build):
    runs = build['runs']
    report = build['disassembly'].split('\n\n')[2]
    for run in runs[:3]:
        yield _example(build, _DECISION, {'disassembly': report, 'operand': run['operand']},
                       {'taken': run['taken'], 'write': run['outcome'] == 'write'})
    # Pair the same two cases in both orders; alternate which side of equality is included.
    other = 0 if build['optimization'] == 'o0' else 2
    pair = [runs[other], runs[1]]
    yield _path(build, pair)
    yield _path(build, pair[::-1])
    yield _path(build, [runs[3], runs[4]])
    yield _path(build, [runs[2], runs[5]], missing=True)


def _examples(build, run, index, seen, *, boundary=False):
    listing = build['disassembly']
    helper = listing.split('\n\n')[1]
    x = run['input']
    points = _checkpoints(listing)
    steps = dict(run['steps'])
    values = [steps[a] for a, _, _ in points]
    slots = [f'{a} {reg}' for a, _, reg in points[:-1]] + ['RET eax']
    candidates = []
    for j, ((addr, op, _), (site, text, before)) in enumerate(
        zip(points[:-1], _operands(listing, x, steps), strict=True)
    ):
        if addr != site:
            raise ValueError('Misaligned instruction in transition corpus.')
        _verify_step(text, before, values[j])
        question = {'instruction': text, 'before': before}
        if _canonical(question) not in seen and op != 'mov':
            candidates.append((question, {'value': values[j]}))
    if not candidates:
        raise ValueError(f'No distinct arithmetic instruction for {build["family"]}/{x}.')
    question, answer = candidates[index % len(candidates)]
    yield _example(build, _STEP, question, answer)
    if not boundary or index % 2 == 0:
        # Cut after a register write; never expose the rest of the path.
        n = min(2 + index % 3, len(points) - 1)
        end = points[n - 1][0] + ':'
        lines = helper.splitlines()
        stop = next(i for i, line in enumerate(lines) if line.startswith(end))
        prefix = {'disassembly': '\n'.join(lines[:stop + 1]), 'inputs': [x], 'checkpoints': slots[:n]}
        yield _example(build, _SEQUENCE, prefix, {'values': values[:n]})
    yield _path(build, [run])
    if not boundary or index % 3 == 0:
        yield _path(build, [run], missing=True)


def _verify_run(program, threshold, on_taken, run):
    expected = program.reference(run['input'])
    taken = expected < threshold
    write = taken == on_taken
    if not (run['helper_return'] == run['operand'] == expected and run['taken'] == taken
            and run['report_return'] == int(write)
            and run['outcome'] == ('write' if write else 'no_write')):
        raise ValueError('Native results disagree with the independent reference.')


def _render(observations, holdout, transfer):
    boundary = transfer is not None
    programs = _BOUNDARIES if boundary else _PROGRAMS
    plan = _boundary_plan if boundary else _plan
    blocked, challenges, seen = [], [], set()
    for path in ([holdout, transfer] if boundary else [holdout]):
        controls = prepare_controls(path)
        if controls['challenge'] in challenges:
            raise ValueError('Use distinct state and transfer captures.')
        challenges.append(controls['challenge'])
        blocked.extend(json.loads(read_bytes(path))['builds'])
        for kind in ('singles', 'operations'):
            seen.update(_canonical({k: v for k, v in task.items() if k != 'id'})
                        for task in controls[kind])
        if boundary:
            for task in prepare_state(path)['tasks']:
                points = _checkpoints(task['disassembly'])
                seen.add(_canonical({'disassembly': task['disassembly'], 'inputs': task['inputs'],
                                     'checkpoints': [f'{a} {reg}' for a, _, reg in points[:-1]]
                                     + ['RET eax']}))
    families = {b['family'] for b in blocked}
    binaries = {b['binary_sha256'] for b in blocked}
    helpers = {_assembly_key(b['disassembly'].split('\n\n')[1]) for b in blocked}
    rows = {'train': [], 'validation': []}

    def add(item):
        fingerprint = _canonical(json.loads(item.messages[1].content))
        if fingerprint in seen:
            raise ValueError(f'{item.family}: duplicate prompt or overlap with state controls.')
        seen.add(fingerprint)
        rows[split].append(item)

    builds = observations['builds']
    if len(builds) != 2 * len(programs):
        raise ValueError('Expected both compiler builds for each transition program.')
    for i, build in enumerate(builds):
        program, xs, threshold, on_taken = plan(i // 2)
        helper = build['disassembly'].split('\n\n')[1]
        if (program.name in families or build['binary_sha256'] in binaries
                or _assembly_key(helper) in helpers):
            raise ValueError('Duplicate build or overlap with state benchmark.')
        if (build['family'] != program.name or build['optimization'] != ('o0', 'o2')[i % 2]
                or tuple(r['input'] for r in build['runs']) != xs):
            raise ValueError('Unexpected transition family, optimisation or input set.')
        binaries.add(build['binary_sha256'])
        helpers.add(_assembly_key(helper))
        split = 'validation' if program in programs[-2:] else 'train'
        for j, run in enumerate(build['runs']):
            _verify_run(program, threshold, on_taken, run)
            if j % 2 == 0:
                pair = build['runs'][j:j+2]
                trace = TraceAnswer.model_validate_json(json.dumps({
                    'id': program.name, 'predictions': [
                        {'input': r['input'], 'steps': r['steps']} for r in pair
                    ],
                }))
                validate_trace(helper, trace, {r['input']: r['helper_return'] for r in pair})
            for item in _examples(build, run, i + j, seen, boundary=boundary):
                add(item)
        if boundary:
            for item in _boundary_examples(build):
                add(item)
    manifest = {'version': 5 if boundary else 4, 'source': 'bundled-benign-programs',
                'verification': 'native-gdb-boundaries' if boundary else 'native-gdb-state-transitions',
                'toolchain': observations['toolchain'], 'debugger': observations['debugger'],
                'excluded_challenge': challenges[0]}
    if boundary:
        manifest['excluded_transfer'] = challenges[1]
    files = {}
    for split, items in rows.items():
        data = ''.join(item.model_dump_json() + '\n' for item in items).encode()
        operations = Counter(json.loads(item.messages[1].content)['instruction'].split()[0]
                             for item in items if item.messages[0].content == _STEP)
        manifest[split] = {'rows': len(items), 'sha256': hashlib.sha256(data).hexdigest(),
                           'families': sorted({item.family for item in items}),
                           'operations': dict(operations)}
        files[f'{split}.jsonl'] = data
    files['manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    return files


def build_transitions(output: Path, holdout: Path, transfer: Path | None = None) -> dict:
    """Keep debugger observations local. Export only the two splits and their manifest."""
    if output.exists():
        raise FileExistsError(output)
    gcc, objdump = _native_tools()
    gdb = _path_tool('gdb.exe')
    if gdb is None:
        raise ValueError('Transition training requires GNU GDB on PATH.')
    with TemporaryDirectory(prefix='veyra-v4-') as temp:
        root = Path(temp)
        debugger = _run([gdb, '--version'], root, 'Checking GDB', keep_stdout=True)
        observations = {'toolchain': _toolchain(gcc, objdump, root),
                        'debugger': debugger.decode(errors='replace').splitlines()[0]}
        with ThreadPoolExecutor(max_workers=4) as pool:
            plan = _boundary_plan if transfer is not None else _plan
            count = len(_BOUNDARIES) if transfer is not None else len(_PROGRAMS)
            groups = pool.map(lambda i: _capture(plan(i), (gcc, objdump, gdb), root), range(count))
            observations['builds'] = [build for group in groups for build in group]
    output.mkdir(parents=True)
    (output / 'observations.json').write_bytes(json.dumps(observations).encode())
    return export_transitions(output, holdout, transfer)


def export_transitions(output: Path, holdout: Path, transfer: Path | None = None) -> dict:
    observations = json.loads(read_bytes(output / 'observations.json', _LIMIT))
    files = _render(observations, holdout, transfer)
    with ZipFile(output / 'veyra_branch_colab_inputs.zip', 'x', compression=ZIP_DEFLATED) as bundle:
        for name, payload in files.items():
            with (output / name).open('xb') as f:
                f.write(payload)
            bundle.writestr(name, payload)
    return json.loads(files['manifest.json'])


def validate_transitions(output: Path, holdout: Path, transfer: Path | None = None) -> dict:
    observations = json.loads(read_bytes(output / 'observations.json', _LIMIT))
    files = _render(observations, holdout, transfer)
    with ZipFile(output / 'veyra_branch_colab_inputs.zip') as bundle:
        if sorted(bundle.namelist()) != sorted(files):
            raise ValueError('Unexpected files in the training ZIP.')
        for name, data in files.items():
            if (read_bytes(output / name, _LIMIT) != data or bundle.getinfo(name).file_size != len(data)
                    or bundle.read(name) != data):
                raise ValueError(f'Transition corpus does not match native observations: {name}')
    return json.loads(files['manifest.json'])
