"""V7: teach native program paths and isolate the same operations as controls."""

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .behaviour_lab import _native_tools, _path_tool, _run, _toolchain
from .branch_trace import TraceAnswer, validate_trace
from .evidence import read_bytes
from .hybrid_bench import Exclusions, exclusions
from .hybrid_cross import capture_cross_split, cross_examples
from .hybrid_lab import capture_hybrid, hybrid_plan
from .state_bench import _checkpoints
from .state_controls import _STEP, _operands
from .transition_corpus import (
    _DECISION,
    _SEQUENCE,
    _canonical,
    _example,
    _path,
    _verify_run,
    _verify_step,
)

_MIX = {'listing': 4000, 'trace': 3000, 'arithmetic': 2000, 'calls': 2000, 'branch': 1500,
        'missing': 750, 'audit': 750, 'paired': 1000}
_AUDIT = (
    'Check this proposed trace for transform_input. The signed 32-bit input starts in ECX. '
    'Each value is the destination after its checkpoint instruction. Give first_error '
    '(one-based index) and correct_value (signed decimal), both null if correct. '
    'Return JSON only. No tools.'
)
_ZIP = 'veyra_branch_colab_inputs.zip'
_LIMIT = 80 * 1024 * 1024


def _audit(values: list[int], index: int) -> tuple[list[int], dict]:
    proposed = values.copy()
    if index % 5 >= 3:
        return proposed, {'first_error': None, 'correct_value': None}
    pos = (index // 5 + index % 5) % len(values)
    proposed[pos] ^= (1, 4, 16)[index % 5]
    return proposed, {'first_error': pos + 1, 'correct_value': values[pos]}


def _verify_build(build, index, variant):
    program, inputs, threshold, on_taken = hybrid_plan(index)
    runs = build['runs']
    if (build['family'] != program.name or build['optimization'] != variant
            or tuple(r['input'] for r in runs) != inputs or len(set(inputs)) < 40):
        raise ValueError('Unexpected native family, optimisation or input order.')
    helper = build['disassembly'].split('\n\n')[1]
    for start in range(0, len(runs), 2):
        pair = runs[start:start + 2]
        trace = TraceAnswer.model_validate_json(json.dumps({
            'id': program.name, 'predictions': [
                {'input': r['input'], 'steps': r['steps']} for r in pair
            ],
        }))
        validate_trace(helper, trace, {r['input']: r['helper_return'] for r in pair})
    for run in runs:
        _verify_run(program, threshold, on_taken, run)


def _label(item, category):
    return {**item.model_dump(), 'category': category}


def _state_rows(builds, blocked: Exclusions, start: int):
    # Per build: 40 paths, 30 traces, 10 paired and 15 omission/audit tasks.
    # Arithmetic and decisions can recur in other programs, so sample those globally.
    rng = Random(700 + start)
    arithmetic = defaultdict(list)
    decisions = []
    for i, build in enumerate(builds):
        index = start + i // 2
        _verify_build(build, index, ('o0', 'o2')[i % 2])
        threshold = hybrid_plan(index)[2]
        listing = build['disassembly']
        _, helper, report = listing.split('\n\n')
        points = _checkpoints(listing)[:-1]
        slots = [f'{address} {reg}' for address, _, reg in points]
        runs = build['runs']
        # Keep the first three boundary inputs; vary the rest across optimisation levels.
        ordered = runs[:3] + rng.sample(runs[3:], len(runs) - 3)
        for j, run in enumerate(ordered):
            x = run['input']
            steps = dict(run['steps'])
            values = [steps[a] for a, _, _ in points]
            for point, (addr, text, before) in zip(points, _operands(listing, x, steps), strict=True):
                if addr != point[0]:
                    raise ValueError('Misaligned native instruction.')
                _verify_step(text, before, steps[addr])
                if point[1] != 'mov':
                    arithmetic[point[1]].append((build, {'instruction': text, 'before': before},
                                                 {'value': steps[addr]}))
            decisions.append((abs(run['operand'] - threshold), build,
                              {'disassembly': report, 'operand': run['operand']},
                              {'taken': run['taken'], 'write': run['outcome'] == 'write'}))
            if j < 40:
                yield _label(_path(build, [run]), 'listing')
            if j < 30:
                question = {'disassembly': helper, 'inputs': [x], 'checkpoints': slots}
                yield _label(_example(build, _SEQUENCE, question, {'values': values}), 'trace')
            if j < 7 + i % 2:
                proposed, answer = _audit(values, (i // 2) * 15 + (7 if i % 2 else 0) + j)
                question = {'disassembly': helper, 'input': x, 'checkpoints': slots,
                            'trace': proposed}
                yield _label(_example(build, _AUDIT, question, answer), 'audit')
        for j in range(0, 10, 2):
            pair = ordered[j:j + 2]
            yield _label(_path(build, pair), 'paired')
            yield _label(_path(build, pair[::-1]), 'paired')
        remaining = 8 - i % 2
        for j, run in enumerate(ordered):
            subset = [run] if remaining % 2 else [run, ordered[(j + 1) % len(ordered)]]
            item = _path(build, subset, missing=True)
            if _canonical(json.loads(item.messages[1].content)) in blocked.prompts:
                continue
            yield _label(item, 'missing')
            remaining -= 1
            if not remaining:
                break
        if remaining:
            raise ValueError('Not enough distinct masked paths.')

    # Interleave operators so that frequent immediate operations cannot crowd out IMUL or XOR.
    for pool in arithmetic.values():
        rng.shuffle(pool)
    ordered_ops = []
    while any(arithmetic.values()):
        ordered_ops.extend(pool.pop() for pool in arithmetic.values() if pool)
    # Ensure equality and both sides of each threshold appear early in the candidate order.
    decisions.sort(key=lambda row: row[0])
    for category, system, choices, quota in (
        ('arithmetic', _STEP, ordered_ops, len(builds) * 20),
        ('branch', _DECISION, (row[1:] for row in decisions), len(builds) * 15),
    ):
        for build, question, answer in choices:
            if _canonical(question) in blocked.prompts:
                continue
            yield _label(_example(build, system, question, answer), category)
            quota -= 1
            if not quota:
                break
        if quota:
            raise ValueError(f'Not enough distinct {category} tasks.')


def _render(observed: dict, blocked: Exclusions) -> dict[str, bytes]:
    manifest = {'version': 7, 'source': 'bundled-benign-programs',
                'verification': 'native-gdb-hybrid', 'excluded_challenges': blocked.challenges,
                'toolchain': observed['toolchain'], 'debugger': observed['debugger']}
    files = {}
    for split, start, scale in [('train', 0, 1), ('validation', 50, 10)]:
        builds = observed[split]['builds']
        cross = observed[split]['cross']
        if len(builds) != 100 // scale or len(cross['cases']) != 40 // scale:
            raise ValueError('Unexpected number of native builds.')
        blocked.check_split(builds + cross['cases'])
        counts = Counter()
        families = set()
        lines = []
        for group in (_state_rows(builds, blocked, start), cross_examples(cross, split)):
            for row in group:
                key = _canonical(json.loads(row['messages'][1]['content']))
                if key in blocked.prompts:
                    raise ValueError(f'Duplicate or held-out {row["category"]} prompt.')
                blocked.prompts.add(key)
                families.add(row['family'])
                counts[row['category']] += 1
                lines.append(json.dumps(row, separators=(',', ':')).encode() + b'\n')
        if counts != {k: n // scale for k, n in _MIX.items()} or len(families) != 90 // scale:
            raise ValueError(f'Incorrect {split} mix: {counts}')
        data = b''.join(lines)
        manifest[split] = {'rows': len(lines), 'families': sorted(families), 'categories': counts,
                           'sha256': hashlib.sha256(data).hexdigest()}
        files[f'{split}.jsonl'] = data
    files['manifest.json'] = json.dumps(manifest, indent=2).encode() + b'\n'
    return files


def _capture_all():
    gcc, objdump = _native_tools()
    gdb = _path_tool('gdb.exe')
    if gdb is None:
        raise ValueError('V7 requires GNU GDB on PATH.')
    with TemporaryDirectory(prefix='veyra-v7-') as temp:
        root = Path(temp)
        version = _run([gdb, '--version'], root, 'Checking GDB', keep_stdout=True)
        observed = {'toolchain': _toolchain(gcc, objdump, root),
                    'debugger': version.decode(errors='replace').splitlines()[0]}
        plans = [('train', range(50)), ('validation', range(50, 55))]
        for split, _ in plans:
            observed[split] = {'cross': capture_cross_split(split)}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for split, indices in plans:
                groups = pool.map(lambda i: capture_hybrid(i, (gcc, objdump, gdb), root), indices)
                observed[split]['builds'] = [b for pair in groups for b in pair]
    return observed


def build_hybrid(output: Path, benchmark: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    blocked = exclusions(benchmark)
    observed = _capture_all()
    # Save the captures before rendering so a rejected row need not trigger another batch.
    output.mkdir(parents=True)
    (output / 'observations.json').write_bytes(json.dumps(observed).encode())
    return _export(output, _render(observed, blocked))


def _export(output, files):
    with ZipFile(output / _ZIP, 'x', compression=ZIP_DEFLATED) as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return json.loads(files['manifest.json'])


def validate_hybrid(output: Path, benchmark: Path) -> dict:
    observed = json.loads(read_bytes(output / 'observations.json', _LIMIT))
    files = _render(observed, exclusions(benchmark))
    with ZipFile(output / _ZIP) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError('Unexpected v7 archive members.')
        for name, data in files.items():
            if archive.getinfo(name).file_size != len(data) or archive.read(name) != data:
                raise ValueError(f'V7 archive differs from native observations: {name}')
    return json.loads(files['manifest.json'])
