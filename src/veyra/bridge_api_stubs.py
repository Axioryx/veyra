"""Compile only bundled benign API stand-ins and export the live mixed-remainder curriculum."""

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from .bridge_contract import Answer, Case, Claim, Evidence, PathClaims, Slot, Task
from .bridge_lab import (
    _APIS,
    _ENTRY,
    _SOURCE,
    _compile,
    _Fixture,
    _listing_evidence,
    _native_tools,
    _toolchain,
)
from .bridge_package import _mode_first_answer
from .bridge_prefix import API_STUB_LAYOUT, LEDGER_CONTINUATION_CONTRACT, verifier_contract
from .bridge_runner import (
    _claim_index,
    _claim_limit,
    _evidence_ids,
    _mixed_batch_limit,
    _mixed_proof,
    _remainder_groups,
    _request_messages,
    _request_plan,
    _view,
)
from .bridge_selective import _excluded
from .bridge_suite import SPLITS, _append, _rows, _sha, check_split_leakage, encoded, write_new_json
from .bridge_verify import score_case

_INPUTS = (-33, -24, -17, -9, -4, -1, 0, 1, 3, 4, 6, 7, 11, 12, 17, 20, 25, 31)
_RETURNS = (-9, 18)
_PHASES = ('first', 'middle', 'final')
_WIRE = ('open_key', 'open_result', 'take_handle', 'take_count', 'take_result',
         'close_handle', 'close_result', 'sequence', 'result')
_SLOTS = [
    Slot(id='open_key', kind='api', description='Signed key argument at stub_open.'),
    Slot(id='open_result', kind='helper_return', description='Signed return from stub_open.'),
    Slot(id='take_handle', kind='api', description='Signed handle at stub_take, or "not-called".'),
    Slot(id='take_count', kind='api', description='Signed count at stub_take, or "not-called".'),
    Slot(id='take_result', kind='helper_return', description='Signed return from stub_take, or "not-called".'),
    Slot(id='close_executes', kind='branch', description='Does stub_close execute? Give a boolean only if proved.'),
    Slot(id='close_handle_source', kind='helper', description=(
        'If stub_close executes, name the function that produced the exact handle it receives. '
        'Use "not-called" only when the visible path proves it never executes.')),
    Slot(id='close_handle', kind='api', description='Signed handle at stub_close, or "not-called".'),
    Slot(id='close_result', kind='helper_return', description='Signed return from stub_close, or "not-called".'),
    Slot(id='calls', kind='api', description='Ordered names of local stubs that execute.'),
    Slot(id='result', kind='outcome', description='Signed EAX at wrapper return.'),
]
_SEQUENCES = {1: (0,), 123: (0, 1, 2), 132: (0, 2, 1)}


@dataclass(frozen=True)
class _Wrapper:
    family: str
    split: Literal['train', 'validation']
    optimization: str
    key: Callable[[int], int]
    opened: Callable[[int], int]
    count: Callable[[int], int]
    take: Callable[[int, int], int]
    close: Callable[[int], int]
    finish: Callable[[int, int, int], tuple[int, tuple[int, ...]]]
    fail: int
    input_gate: Callable[[int], bool] | None = None
    close_first: bool = False
    development: tuple[tuple[int, ...], ...] = ()

    def oracle(self, x: int, *, omitted: int | None = None, replacement: int = 0):
        key = self.key(x)
        handle = replacement if omitted == 0 else self.opened(key)
        active = handle >= 0 if self.input_gate is None else self.input_gate(x)
        if not active:
            return key, handle, 0, 0, 0, 0, 0, 1, self.fail
        n = self.count(x)
        t = replacement if omitted == 1 else self.take(handle, n)
        c = replacement if omitted == 2 else self.close(handle)
        return key, handle, handle, n, t, handle, c, 132 if self.close_first else 123, self.finish(x, t, c)[0]


_WRAPPERS = (
    _Wrapper('api-meter', 'train', 'O1', lambda x: (x >> 2) - 1,
             lambda k: -7 if k < 0 else 2 * k + 3, lambda x: (x & 3) - 2,
             lambda h, n: h + 3 * n - 4, lambda h: 2 * h + 5,
             lambda x, t, c: (t - 2 * c, (1, 2)) if x & 4 else (t + 9, (1,)), -101),
    _Wrapper('api-sampler', 'train', 'O2', lambda x: (x ^ 5) & 31, lambda k: k - 12,
             lambda x: (x & 7) + 1, lambda h, n: 5 * h - n, lambda h: 11 - 3 * h,
             lambda x, t, c: (c + 17, (2,)) if x & 2 else (t - c, (1, 2)),
             103, input_gate=lambda x: not x & 8, close_first=True),
    _Wrapper('api-latch', 'validation', 'O1', lambda x: (x & 31) - 7,
             lambda k: -4 if k < 0 else (k ^ 6) + 2, lambda x: (x >> 3) + 2,
             lambda h, n: 2 * (h + n) + 1, lambda h: 7 - h,
             lambda x, t, c: (c ^ 13, (2,)) if x < 0 else (t + 2 * c, (1, 2)), -217,
             development=((1, 12), (-9, 12), (12, -9))),
    _Wrapper('api-window', 'validation', 'O2', lambda x: ((x & 63) >> 1) ^ 11,
             lambda k: 3 * k - 5, lambda x: (x & 15) - 6, lambda h, n: 2 * h - n - 3,
             lambda h: h + 19, lambda x, t, c: (t + 8, (1,)) if x & 4 else (c ^ 27, (2,)),
             211, input_gate=lambda x: x >= 0, development=((-9, 6), (3, 6), (6, 3))),
)


def _observed(row: tuple[int, ...]) -> dict:
    values = dict(zip(_WIRE, row, strict=True))
    seq = _SEQUENCES[values.pop('sequence')]
    values['calls'] = [_APIS[i] for i in seq]
    values['close_executes'] = 2 in seq
    for field in ('take_handle', 'take_count', 'take_result', 'close_handle', 'close_result'):
        if (1 if field.startswith('take_') else 2) not in seq:
            values[field] = 'not-called'
    return values


def _dependencies(wrapper: _Wrapper, x: int, omitted: int, intact: dict) -> dict[str, tuple[int, ...]]:
    route = (0,) if wrapper.input_gate is None else ()
    if not intact['close_executes'] and not (omitted == 0 and route):
        return {s.id: (0,) if s.id == 'open_result' else () if s.id == 'open_key' else route
                for s in _SLOTS}
    return {
        'open_key': (), 'open_result': (0,), 'take_handle': (0,), 'take_count': route,
        'take_result': (0, 1), 'close_executes': route, 'close_handle_source': (),
        'close_handle': (0,), 'close_result': (0, 2), 'calls': route,
        'result': (0, *wrapper.finish(x, 0, 0)[1]),
    }


def _path(wrapper, omitted, x, intact, witnesses, citations, anchor):
    values = [_observed(rows[x]) for rows in witnesses]
    known = _observed(intact[x])
    dependencies = _dependencies(wrapper, x, omitted, known)
    claims = []
    for slot in _SLOTS:
        name = slot.id
        needed = dependencies[name]
        if name == 'close_handle_source':
            # As a conditional fact, this is the visible dataflow into the close call, not
            # a claim that the call or an integer handle is observed on both native runs.
            value = _APIS[0] if any(v['close_executes'] for v in values) else 'not-called'
        elif omitted in needed:
            if all(v[name] == values[0][name] for v in values[1:]):
                raise ValueError(f'{wrapper.family}/{x}/{name}: no native divergence for the gap.')
            claims.append(Claim(slot=name, mode='unknown', value=None,
                                gap=f'body.{_APIS[omitted]}', citations=[anchor]))
            continue
        else:
            value = known[name]
            if any(v[name] != value for v in values):
                raise ValueError(f'{wrapper.family}/{x}/{name}: native result changed despite proof.')
        support = [*citations[_ENTRY], *(entry for i in needed for entry in citations[_APIS[i]])]
        claims.append(Claim(slot=name, mode='inferred', value=value, citations=support))
    return PathClaims(input=x, claims=claims)


def _projection(case: Case):
    view, reason = _view(case.task, 'mixed-remainder', None)
    if view is None:
        raise ValueError(f'{case.task.id}: {reason}')
    visible, _ = _evidence_ids(view)
    contract = verifier_contract(case.task, visible)
    proof, probes = _mixed_proof(contract, view) if contract is not None else (None, {})
    if proof is None or set(probes) != set(view.inputs):
        raise ValueError(f'{case.task.id}: incomplete mixed prefix or missing visible opaque call.')
    return view, visible, contract, _claim_index(proof)


def _reduced_rows(case: Case):
    view, visible, contract, prefix = _projection(case)
    gold = _claim_index(case.reference)
    for x, claims in _claim_index(contract.answer).items():
        for s, claim in claims.items():
            expected = gold[x][s]
            if (expected.mode != claim.mode or type(expected.value) is not type(claim.value)
                    or expected.value != claim.value):
                raise ValueError(f'{case.task.id}/{x}/{s}: verifier fact contradicted native reference.')
    _, groups = _remainder_groups(view, prefix, contract.anchors)
    limit = _mixed_batch_limit(view, 768) or _claim_limit(768)
    for group, anchor in groups:
        for task in _request_plan(group, limit):
            answer = Answer(paths=[PathClaims(input=x, claims=[gold[x][s.id] for s in task.slots])
                                   for x in task.inputs])
            projected = case.model_copy(update={'task': task, 'reference': answer})
            if not score_case(projected, answer, visible_evidence=visible)['exact']:
                raise ValueError(f'{case.task.id}: a reduced label has no visible support.')
            messages = _request_messages(task, prefix=prefix, anchor=anchor)
            messages.append({'role': 'assistant', 'content': _mode_first_answer(answer)})
            yield {'task': case.task.id, 'family': case.family, 'category': case.view,
                   'messages': messages}


def _capture(wrapper, root, gcc, objdump, compiler, driver):
    family_dir = root / 'artifacts' / wrapper.split / wrapper.family
    family_dir.parent.mkdir(parents=True, exist_ok=True)
    reference = _Fixture(wrapper.family, wrapper.split, wrapper.optimization, _APIS, _INPUTS,
                         (), _WIRE, '', wrapper.oracle)
    _, intact, record = _compile(gcc, objdump, family_dir, reference, compiler, driver)
    provenance = [record | {'directory': family_dir.relative_to(root).as_posix()}]
    cases = []
    for omitted, (phase, symbol) in enumerate(zip(_PHASES, _APIS, strict=True)):
        witnesses = []
        for i, replacement in enumerate(_RETURNS):
            directory = family_dir / f'{phase}-witness-{i}'
            witness = replace(reference, oracle=partial(wrapper.oracle, omitted=omitted,
                                                        replacement=replacement))
            listing, observed, record = _compile(gcc, objdump, directory, witness,
                                                compiler, driver, opaque_return=replacement,
                                                opaque_stage=omitted + 1)
            exposed, cards, ids = _listing_evidence(listing, symbol)
            if not witnesses:
                assembly, evidence, citations = exposed, cards, ids
            elif exposed != assembly:
                raise ValueError(f'{wrapper.family}/{phase}: witness changed visible instructions.')
            witnesses.append(observed)
            provenance.append(record | {'directory': directory.relative_to(root).as_posix(),
                                        'omission': phase, 'replacement': replacement})
        pattern = re.compile(rf'(?m)^@[0-9a-f]+: call @[0-9a-f]+ <{symbol}>$')
        (anchor,) = [card.id for card in evidence if pattern.search(card.text)]
        evidence.append(Evidence(id='layout', kind='card', text=API_STUB_LAYOUT))
        active = [x for x in _INPUTS if omitted == 0 or _observed(intact[x])['close_executes']]
        if wrapper.development:
            selected = [wrapper.development[omitted]]
        else:
            # Keep both orderings in train, and ensure no input is silently dropped.
            pairs = [tuple(active[i:i+2]) for i in range(0, len(active), 2)]
            selected = [pair for block in pairs for pair in (block, block[::-1])[:len(block)]]
        for i, inputs in enumerate(selected):
            if not set(inputs) <= set(active):
                raise ValueError(f'{wrapper.family}/{phase}: requested input cannot reach the omission.')
            task = Task(id=f'{wrapper.family}.missing-{phase}.{i}', track='cross-function',
                        architecture='x86-64', compiler=compiler, optimization=wrapper.optimization,
                        entry=_ENTRY, inputs=list(inputs), disassembly=assembly, evidence=evidence,
                        withheld={f'body.{symbol}': LEDGER_CONTINUATION_CONTRACT}, slots=_SLOTS)
            answer = Answer(paths=[_path(wrapper, omitted, x, intact, witnesses, citations, anchor)
                                   for x in inputs])
            cases.append(Case(task=task, reference=answer, family=wrapper.family,
                              group=wrapper.family, view=f'missing-{phase}'))
    return cases, provenance


def export_api_stubs(benchmark: Path, output: Path, *, exclude: Sequence[Path] = ()) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    old, old_sources, old_binaries, challenges = _excluded((benchmark, *exclude))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='veyra-api-stubs-', dir=output.parent) as work:
        root = Path(work) / 'suite'
        root.mkdir()
        gcc, objdump = _native_tools()
        compiler = _toolchain(gcc, objdump, root)
        driver = (_SOURCE / 'driver.h').read_bytes()
        splits = {s: [] for s in SPLITS}
        sources = {s: {} for s in SPLITS}
        binaries = {s: {} for s in SPLITS}
        records = []
        for wrapper in _WRAPPERS:
            cases, provenance = _capture(wrapper, root, gcc, objdump, compiler, driver)
            for case in cases:
                if not score_case(case, case.reference)['exact']:
                    raise ValueError(f'{case.task.id}: invalid native-grounded reference.')
            splits[wrapper.split].extend(cases)
            records.extend(provenance)
            sources[wrapper.split][wrapper.family] = (_SOURCE / f'{wrapper.family}.c').read_text()
            binaries[wrapper.split][wrapper.family] = [a['binary_sha256'] for a in provenance]
            if len(set(binaries[wrapper.split][wrapper.family])) != 7:
                raise ValueError(f'{wrapper.family}: expected seven distinct native builds.')
        leakage = check_split_leakage(dict(splits, prior=old), sources=dict(sources, prior=old_sources),
                                      binaries=dict(binaries, prior=old_binaries))
        stats = {}
        for split, cases in splits.items():
            _append(root / split / 'tasks.jsonl', _rows(c.task.model_dump() for c in cases))
            _append(root / split / 'key.jsonl', _rows(
                {'id': c.task.id, **c.model_dump(exclude={'task'})} for c in cases))
            requests = [row for c in cases for row in _reduced_rows(c)]
            if requests:
                _append(root / split / 'reduced.jsonl', _rows(requests))
            stats[split] = {'rows': len(cases), 'families': sorted({c.family for c in cases}),
                            'views': dict(Counter(c.view for c in cases)), 'reduced_rows': len(requests)}
        write_new_json(root / 'native-provenance.json', {
            'observations': len(_INPUTS) * len(records), 'artifacts': records,
            'method': 'Executed bundled PE witnesses; checked every observation against an independent oracle.',
        })
        files = {p.relative_to(root).as_posix(): _sha(p.read_bytes()) for p in root.rglob('*') if p.is_file()}
        manifest = {'format': 1, 'protocol': 'bridge-v7', 'purpose': 'compiled-api-stubs', 'seed': 0,
                    'splits': stats, 'leakage': leakage, 'excluded_suites': challenges,
                    'files': files, 'challenge': _sha(encoded(files))}
        write_new_json(root / 'manifest.json', manifest)
        root.rename(output)
    return manifest
