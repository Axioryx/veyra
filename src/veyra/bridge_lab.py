"""Capture and independently check the bundled Windows x64 bridge fixtures."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from typing import Literal

from .behaviour_lab import (
    _COMPILE_TIMEOUT_SECONDS,
    _binary_digest,
    _disassemble,
    _native_tools,
    _run,
    _toolchain,
)
from .branch_bench import _compact
from .bridge_contract import Answer, Case, Claim, Evidence, Kind, PathClaims, Slot, Task, Value

_SPLITS = ('train', 'validation', 'holdout')
_SOURCE = Path(__file__).resolve().parents[2] / 'evaluation' / 'fixtures' / 'bridge_lab'
_ENTRY = 'fixture_entry'
_FIRST = 'stage_first'
_MIDDLE = 'stage_middle'
_FINAL = 'stage_final'
_STAGES = (_FIRST, _MIDDLE, _FINAL)
_APIS = ('stub_open', 'stub_take', 'stub_close')
_MIN, _MAX = -(2**31), 2**31 - 1
_FLAGS = (
    '-m64', '-std=c17', '-Wall', '-Wextra', '-Werror', '-fno-optimize-sibling-calls',
    '-fno-tree-vectorize', '-Wl,--no-insert-timestamp',
)


@dataclass(frozen=True, slots=True)
class _SlotSpec:
    """Declarative description of one output slot, aligned with a fixture's wire.

    It replaces the per-family fact-builder branches for cross-function fixtures:
    the slot's value comes from the observed row by wire position, ``supports``
    names the helper symbols it depends on (the entry is prepended automatically),
    and ``inversion`` marks its role under the inversion view ('recorded' for a
    value read straight off the recorded-result card, 'inferred' for one recovered
    through the caller). New holdout families declare these instead of needing new
    builder code.
    """

    slot: str
    kind: Kind
    description: str
    supports: tuple[str, ...] = ()
    inversion: str | None = None


@dataclass(frozen=True, slots=True)
class _Fixture:
    family: str
    split: Literal['train', 'validation', 'holdout']
    optimization: str
    helpers: tuple[str, ...]
    inputs: tuple[int, ...]
    other: tuple[int, ...]
    wire: tuple[str, ...]
    layout: str
    oracle: Callable[[int], tuple[int, ...]]
    buffer_size: int = 0
    facts: tuple[_SlotSpec, ...] | None = None

    @property
    def track(self) -> Literal['compiled', 'cross-function']:
        return 'compiled' if self.buffer_size else 'cross-function'


# The Python oracles do not consume C source, disassembly, or native output. The
# native records, not these functions, are used to construct the reference labels.
def _ramp(x: int) -> tuple[int, ...]:
    if abs(x) > 100:
        return (0, 0, 0, 0, 0, -34)
    direction = -1 if x < 0 else 1
    cells = tuple(x + direction * k for k in (1, 3, 6, 10))
    return (*cells, sum(cells), direction * 9)


def _pipeline(x: int) -> tuple[int, ...]:
    first = x // 4
    middle = (first ^ 5) if first % 2 else first - 3
    final = 7 + middle if middle >= 0 else abs(middle) * 2
    return first, middle, final, final ^ (x % 16)


def _window(x: int) -> tuple[int, ...]:
    initial = (-7, 3, -1, 6, 0)
    if x not in range(6):
        return (*initial, 0, -22, -1)
    positives = [x + cell for cell in initial[:x] if cell > 0]
    used = len(positives)
    return (*positives, *initial[used:], used, used, 0)


def _ledger(x: int) -> tuple[int, ...]:
    key = x // 2
    if key not in range(16):
        return key, -9, 0, 0, 0, 1, -50
    handle = 2 * key + 5
    count = x % 8 - 1
    taken = (handle % 8) * count - 3 if count in range(1, 5) else -5
    closed = -2 if handle % 4 == 1 else 4
    return key, handle, count, taken, closed, 3, taken + closed if taken >= 0 else -60


def _stride(x: int) -> tuple[int, ...]:
    cells = [-8, -5, -2, 1, 4, 7]
    if abs(x) > 3:
        return (*cells, -34, -1)
    indices = (5, 3, 1) if x < 0 else (0, 2, 4)
    for step, index in enumerate(indices, 1):
        cells[index] += step * (x + step - 1)
    return (*cells, -1 if x < 0 else 1, cells[1] - cells[4])


def _dispatch(x: int) -> tuple[int, ...]:
    bits = x % (2**32)
    first = 9 * (bits // (2**29)) - bits % 64
    middle = first + 13 if first < 0 else pow(first, 2, 97)
    final = middle - 31 if middle >= 8 else 4 + 3 * middle
    return first, middle, final, (final - 18) * (-1 if x % 2 else 1)


def _cells(count: int) -> tuple[str, ...]:
    return tuple(f'cell_{i}' for i in range(count))


_STAGE_WIRE = ('first', 'middle', 'final', 'result')
_FIXTURES = (
    _Fixture('prefix-ramp', 'train', 'O1', ('fill_ramp',),
             (-100, -3, 0, 6, 100, 101), (-101, -1, 23),
             (*_cells(4), 'sum', 'result'),
             'The output holds four signed cells, followed by the sum. The caller supplies a '
             'zero-initialized output buffer, including on a bounded error path.', _ramp, 4),
    _Fixture('signed-pipeline', 'train', 'O2', ('run_middle', *_STAGES),
             (_MIN, -9, 0, 17, _MAX), (-17, -4, 28), _STAGE_WIRE,
             'The output holds the returns of stage_first, stage_middle, and stage_final, '
             'in that order. run_middle is an intermediate caller.', _pipeline),
    _Fixture('window-filter', 'validation', 'O1', ('init_window', 'compact_window'),
             (-1, 0, 2, 5, 6), (-8, 1, 4), (*_cells(5), 'used', 'status', 'result'),
             'The output holds the complete five-cell window after compaction, including '
             'unchanged trailing cells, followed by its used count and the compaction status.',
             _window, 5),
    _Fixture('stub-ledger', 'validation', 'O2', _APIS,
             (-3, 2, 3, 7, 31, 32), (-1, 4, 6, 30),
             ('open_key', 'open_result', 'take_count', 'take_result', 'close_result',
              'call_count', 'result'),
             'The three stub functions are pure local stand-ins. stub_open receives the key; '
             'stub_take receives the opened handle and count; stub_close receives the same '
             'handle. Use the string "not-called" for arguments and returns of calls that do '
             'not execute. '
             'Report the ordered sequence of names for calls that actually execute.', _ledger),
    _Fixture('stride-weave', 'holdout', 'O2', ('init_cells', 'weave'),
             (-4, -3, -1, 0, 3, 4), (-2, 1, 2), (*_cells(6), 'route', 'result'),
             'The output holds the complete six-cell array in increasing address order and '
             'then the weave return code. Cells are signed 32-bit values.', _stride, 6),
    _Fixture('bounded-dispatch', 'holdout', 'O1', _STAGES,
             (_MIN, -29, 0, 18, 63, _MAX), (-64, -1, 22, 35), _STAGE_WIRE,
             'The output holds the returns of stage_first, stage_middle, and stage_final, '
             'in that order. The entry applies its own signed postprocessing.', _dispatch),
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(path: Path, value: dict) -> str:
    data = (json.dumps(value, ensure_ascii=True, indent=2) + '\n').encode('ascii')
    path.write_bytes(data)
    return _digest(data)


def _observe(binary: Path, fixture: _Fixture) -> dict[int, tuple[int, ...]]:
    inputs = (*fixture.inputs, *fixture.other)
    captured = _run([binary, *map(str, inputs)], binary.parent,
                    f'Running bundled fixture {fixture.family}', keep_stdout=True)
    lines = captured.splitlines()
    if len(lines) != len(inputs):
        raise ValueError(f'Unexpected native observation count for {fixture.family}.')

    observations = {}
    for x, line in zip(inputs, lines, strict=True):
        record = json.loads(line)
        if (not isinstance(record, list) or len(record) != len(fixture.wire) + 1
                or any(type(value) is not int for value in record) or record[0] != x):
            raise ValueError(f'Malformed native observation for {fixture.family}, input {x}.')
        values = tuple(record[1:])
        if values != fixture.oracle(x):
            raise ValueError(f'Native values disagree with the oracle for {fixture.family}, input {x}.')
        observations[x] = values
    return observations


def _compile(gcc: Path, objdump: Path, directory: Path, fixture: _Fixture, toolchain: str,
             driver: bytes, *, opaque_return: int | None = None, opaque_stage: int | None = None,
             ) -> tuple[str, dict[int, tuple[int, ...]], dict]:
    directory.mkdir()
    origin = _SOURCE / f'{fixture.family}.c'
    source = origin.read_bytes()
    (directory / 'fixture.c').write_bytes(source)
    (directory / 'driver.h').write_bytes(driver)
    binary = directory / 'fixture.exe'
    flags = [*_FLAGS, f'-{fixture.optimization}', f'-frandom-seed={fixture.family}']
    if opaque_return is not None:
        flags.append(f'-DOPAQUE_RETURN={opaque_return}')
    if opaque_stage is not None:
        flags.append(f'-DOPAQUE_STAGE={opaque_stage}')
    command = [*flags, 'fixture.c', '-o', binary.name]
    _run([gcc, *command], directory, f'Building bundled fixture {fixture.family}',
         timeout=_COMPILE_TIMEOUT_SECONDS)
    binary_sha = _binary_digest(binary, fixture.family)
    listing = _disassemble(objdump, binary, (_ENTRY, *fixture.helpers), fixture.family)
    listing_data = (listing + '\n').encode('utf-8')
    (directory / 'disassembly.txt').write_bytes(listing_data)
    observations = _observe(binary, fixture)
    obs_sha = _json(directory / 'observations.json', {
        'version': 1, 'family': fixture.family, 'binary_sha256': binary_sha,
        'method': 'Native execution of the retained PE; all fields checked against a Python oracle.',
        'fields': list(fixture.wire),
        'observations': [{'input': x, 'values': dict(zip(fixture.wire, row, strict=True))}
                         for x, row in observations.items()],
    })
    return listing, observations, {
        'family': fixture.family, 'track': fixture.track, 'compiler': toolchain,
        'architecture': 'x86-64', 'format': 'PE32+', 'optimization': fixture.optimization,
        'command': ['gcc', *command],
        'source_origin': f'evaluation/fixtures/bridge_lab/{origin.name}',
        'source': f'{fixture.family}/fixture.c', 'source_sha256': _digest(source),
        'driver': f'{fixture.family}/driver.h', 'driver_sha256': _digest(driver),
        'binary': f'{fixture.family}/{binary.name}', 'binary_sha256': binary_sha,
        'disassembly': f'{fixture.family}/disassembly.txt',
        'disassembly_sha256': _digest(listing_data),
        'observations': f'{fixture.family}/observations.json', 'observations_sha256': obs_sha,
    }


@dataclass(frozen=True, slots=True)
class _Fact:
    id: str
    kind: Kind
    description: str
    value: Value
    supports: tuple[str, ...]
    inversion: str | None = None


def _fact(slot: str, kind: Kind, description: str, value: Value, *supports: str,
          inversion: str | None = None) -> _Fact:
    return _Fact(slot, kind, description, value, (_ENTRY, *supports), inversion)


def _spec_facts(fixture: _Fixture, row: tuple[int, ...]) -> list[_Fact]:
    """Build facts from a fixture's declarative slot specs (cross-function only)."""
    index = {name: i for i, name in enumerate(fixture.wire)}
    return [_fact(spec.slot, spec.kind, spec.description, row[index[spec.slot]],
                  *spec.supports, inversion=spec.inversion)
            for spec in fixture.facts]


def _compiled_facts(fixture: _Fixture, row: tuple[int, ...]) -> list[_Fact]:
    buffer = _fact('buffer', 'buffer', 'Entire output array in index order.',
                   list(row[:fixture.buffer_size]), *fixture.helpers)
    if fixture.family == 'prefix-ramp':
        state = [_fact('sum', 'memory', 'Sum field copied to the output buffer.',
                       row[4], *fixture.helpers)]
    elif fixture.family == 'window-filter':
        state = [
            _fact('used', 'memory', 'Number of cells retained; zero on an invalid count.',
                  row[5], *fixture.helpers),
            _fact('status', 'termination', 'Signed compaction return code.',
                  row[6], *fixture.helpers),
        ]
    else:
        state = [_fact('route', 'branch', 'Signed weave return code identifying the direction '
                       'or bounded error.', row[6], 'weave')]
    return [buffer, *state, _fact('result', 'outcome', 'Signed EAX at entry return.',
                                  row[-1], *fixture.helpers)]


def _stage_facts(fixture: _Fixture, row: tuple[int, ...]) -> list[_Fact]:
    nested = ('run_middle',) if fixture.family == 'signed-pipeline' else ()
    stages = [
        _fact(slot, 'helper_return', f'Signed return of {symbol}.', row[i], *nested, *_STAGES[:i+1],
              inversion='inferred' if slot == 'final' else None)
        for i, (slot, symbol) in enumerate(zip(_STAGE_WIRE[:-1], _STAGES, strict=True))
    ]
    result = _fact('result', 'outcome', 'Signed EAX at entry return.', row[-1], *fixture.helpers,
                   inversion='recorded')
    return [*stages, result]


def _ledger_facts(row: tuple[int, ...]) -> list[_Fact]:
    key, handle, count, taken, closed, call_count, result = row
    opened, take, close = _APIS
    proceeded = call_count == 3
    take_deps = (opened, take) if proceeded else (opened,)
    close_deps = (opened, close) if proceeded else (opened,)
    result_deps = _APIS if proceeded and taken >= 0 else take_deps
    not_called = 'not-called'
    passed_handle = handle if proceeded else not_called
    return [
        _fact('open_key', 'api', 'Signed key passed to stub_open.', key),
        _fact('open_result', 'helper_return', 'Signed stub_open return.', handle, opened),
        _fact('take_handle', 'api', 'Signed handle passed to stub_take.', passed_handle, opened),
        _fact('take_count', 'api', 'Signed count passed to stub_take.',
              count if proceeded else not_called, opened),
        _fact('take_result', 'helper_return', 'Signed stub_take return.',
              taken if proceeded else not_called, *take_deps),
        _fact('close_handle', 'api', 'Signed handle passed to stub_close.', passed_handle, opened),
        _fact('close_result', 'helper_return', 'Signed stub_close return.',
              closed if proceeded else not_called, *close_deps),
        _fact('calls', 'api', 'Ordered names of the calls that executed.',
              list(_APIS[:call_count]), opened),
        _fact('result', 'outcome', 'Signed EAX at entry return.', result, *result_deps),
    ]


def _listing_evidence(listing: str, withheld: str | None) -> tuple[str, list[Evidence], dict]:
    blocks, evidence, support = [], [], {}
    for block in listing.split('\n\n'):
        symbol = block.split('<', 1)[1].split('>', 1)[0]
        if symbol == withheld:
            blocks.append(f'<{symbol}>: [function body withheld]')
            continue
        lines = [_compact(line) for line in block.splitlines()]
        blocks.append('\n'.join(lines))
        # Evidence text has a separate size cap; keep whole instruction lines in each part.
        chunks = ['']
        for line in lines:
            if len(chunks[-1]) + len(line) + 1 > 1600:
                chunks.append(line)
            else:
                chunks[-1] = f'{chunks[-1]}\n{line}' if chunks[-1] else line
        ids = [f'fn.{symbol}' if i == 0 else f'fn.{symbol}.{i+1}'
               for i in range(len(chunks))]
        evidence.extend(Evidence(id=id_, kind='static', text=part)
                        for id_, part in zip(ids, chunks, strict=True))
        support[symbol] = ids
    return '\n\n'.join(blocks), evidence, support


def _ordered_writes(fixture: _Fixture, row: tuple[int, ...]) -> list[int]:
    # Each destination is written at most once within these routines. Their
    # observed final cells and route/count therefore preserve every stored value.
    if fixture.family == 'prefix-ramp':
        return list(row[:4]) if row[-1] != -34 else []
    if fixture.family == 'window-filter':
        return list(row[:row[5]])
    route = row[6]
    return list(row[5::-2] if route == -1 else row[:6:2]) if route != -34 else []


def _case(fixture: _Fixture, listing: str, observations: dict[int, tuple[int, ...]],
          toolchain: str, inputs: tuple[int, ...], view: str, withheld: str | None = None) -> Case:
    assembly, evidence, support = _listing_evidence(listing, withheld)
    layout = ('Windows x64 ABI. Signed input enters ECX, the output pointer enters RDX, '
              f'and the signed return is EAX. {fixture.layout}')
    gap = f'body.{withheld}' if withheld else None
    proposals = {}
    writes = {}
    if view in ('audit-clean', 'audit-corrupt'):
        writer = fixture.helpers[-1]
        layout += (f' Audit the untrusted proposed values written into the cells by {writer} '
                   'in chronological order; exclude other fields, initialization and copies. '
                   'Return the first differing one-based write number and actual value (null '
                   'if that write did not occur); return null for both if the trace agrees.')
        for i, x in enumerate(inputs):
            writes[x] = _ordered_writes(fixture, observations[x])
            proposal = writes[x].copy()
            if view == 'audit-corrupt':
                if proposal:
                    proposal[(i + 1) % len(proposal)] += 1
                else:
                    proposal.append(1)
            proposals[x] = proposal
        evidence.append(Evidence(id='proposal', kind='card', text=json.dumps(proposals)))
    if view == 'inversion':
        layout += (' The recorded-result card contains actual EAX values for these inputs. '
                   'Use the caller to infer the hidden final return; distinguish it from the '
                   'directly recorded entry result.')
        evidence.append(Evidence(id='recorded-result', kind='recorded', text=json.dumps({
            x: observations[x][-1] for x in inputs
        })))
    evidence.append(Evidence(id='layout', kind='card', text=layout))
    paths, slots = [], []
    for x in inputs:
        row = observations[x]
        if proposals:
            mismatch = next(((i, correct) for i, (correct, given) in
                             enumerate(zip_longest(writes[x], proposals[x]), 1)
                             if correct != given), (None, None))
            facts = [
                _fact('first_error', 'trace_audit', 'First incorrect one-based write number.',
                      mismatch[0], *fixture.helpers),
                _fact('correct_value', 'trace_audit', 'Actual value at that cell.',
                      mismatch[1], *fixture.helpers),
            ]
        elif fixture.facts:
            facts = _spec_facts(fixture, row)
        elif fixture.buffer_size:
            facts = _compiled_facts(fixture, row)
        elif fixture.family == 'stub-ledger':
            facts = _ledger_facts(row)
        else:
            facts = _stage_facts(fixture, row)
        if not slots:
            slots = [Slot(id=fact.id, kind=fact.kind, description=fact.description)
                     for fact in facts]
        claims = []
        for fact in facts:
            if view == 'inversion' and fact.inversion:
                observed = fact.inversion == 'recorded'
                citations = ['recorded-result'] if observed else [*support[_ENTRY], 'recorded-result']
                claims.append(Claim(slot=fact.id, value=fact.value,
                                    mode='known' if observed else 'inferred', citations=citations))
            elif withheld in fact.supports:
                caller = ('run_middle' if fixture.family == 'signed-pipeline'
                          and withheld in (_FIRST, _MIDDLE) else _ENTRY)
                claims.append(Claim(slot=fact.id, value=None, mode='unknown',
                                    citations=support[caller], gap=gap))
            else:
                citations = [id_ for symbol in fact.supports for id_ in support[symbol]]
                if proposals:
                    citations.append('proposal')
                claims.append(Claim(slot=fact.id, value=fact.value,
                                    mode='inferred', citations=citations))
        paths.append(PathClaims(input=x, claims=claims))
    return Case(
        family=fixture.family, group=fixture.family, view=view,
        task=Task(id=f'{fixture.family}.{view}', track=fixture.track, architecture='x86-64',
                  compiler=toolchain, optimization=fixture.optimization, inputs=list(inputs),
                  entry=_ENTRY, disassembly=assembly, evidence=evidence, slots=slots,
                  withheld={gap: f'The body of {withheld} is not supplied.'} if gap else {}),
        reference=Answer(paths=paths),
    )


def _cases(fixture: _Fixture, listing: str, observed: dict[int, tuple[int, ...]],
           toolchain: str) -> list[Case]:
    views = [('intact', fixture.inputs, None),
             ('reversed', fixture.inputs[::-1], None),
             ('counterfactual', fixture.other, None)]
    if fixture.buffer_size:
        views.extend((view, fixture.inputs, None) for view in ('audit-clean', 'audit-corrupt'))
    else:
        helpers = _APIS if fixture.family == 'stub-ledger' else _STAGES
        views.extend((view, fixture.inputs, helper) for view, helper in zip(
            ('missing-first', 'missing-middle', 'missing-final'), helpers, strict=True,
        ))
        if fixture.family == 'bounded-dispatch':
            views.append(('inversion', fixture.inputs, _FINAL))
    return [_case(fixture, listing, observed, toolchain, inputs, view, withheld)
            for view, inputs, withheld in views]


def capture_bridge(output: Path) -> dict[str, list[Case]]:
    """Compile and execute only bundled fixtures, then retain artifacts under a fresh path."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Bridge capture destination already exists: {output}')
    gcc, objdump = _native_tools()
    driver = (_SOURCE / 'driver.h').read_bytes()
    cases: dict[str, list[Case]] = {split: [] for split in _SPLITS}
    with TemporaryDirectory(prefix='veyra-bridge-') as temp:
        root = Path(temp)
        toolchain = _toolchain(gcc, objdump, root)
        for split in _SPLITS:
            directory = root / split
            directory.mkdir()
            families = []
            for fixture in _FIXTURES:
                if fixture.split != split:
                    continue
                listing, observations, manifest = _compile(
                    gcc, objdump, directory / fixture.family, fixture, toolchain, driver,
                )
                native_cases = _cases(fixture, listing, observations, toolchain)
                cases[split].extend(native_cases)
                families.append({**manifest, 'task_ids': [case.task.id for case in native_cases]})
            _json(directory / 'manifest.json', {
                'version': 1, 'split': split, 'toolchain': toolchain, 'families': families,
            })
        copytree(root, output)
    return cases
