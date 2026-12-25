"""Compile bundled benign programs and prove mixed omission labels with native witnesses."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from .behaviour_lab import _native_tools, _toolchain
from .bridge_contract import Answer, Case, Claim, Evidence, Kind, PathClaims, Slot, Task
from .bridge_lab import _ENTRY, _SOURCE, _compile, _Fixture, _listing_evidence
from .bridge_mixed_examples import MixedExample, MixedExamples
from .bridge_verify import score_case

_INPUTS = (-(1 << 31), -69, -27, -17, -16, -1, 0, 4, 9, 15, 33, (1 << 31) - 1)
_RETURNS = (-41, 23, (1 << 31) - 1)
_DEMO_INPUT = -27
_ENTRY_ID = f'fn.{_ENTRY}'


def _quantize(x: int, *, hidden: int) -> tuple[int, ...]:
    return x // 8, hidden


def _lane(x: int, *, hidden: int) -> tuple[int, ...]:
    independent = (x & 6) - 5
    return independent, hidden ^ independent


def _route(x: int, *, hidden: int) -> tuple[int, ...]:
    prior = x // 4 + 4
    return prior, hidden, -19 if prior < 0 else prior ^ hidden


@dataclass(frozen=True)
class _Recipe:
    family: str
    phase: str
    hidden: str
    helper: str | None
    slots: tuple[tuple[str, Kind], ...]
    oracle: Callable[..., tuple[int, ...]]
    demo_note: str


_RECIPES = (
    _Recipe('demo-pe-quantize', 'first', 'opaque_quantize', None,
            (('argument', 'api'), ('result', 'outcome')), _quantize,
            'Argument is ECX at the call; result is EAX at entry return'),
    _Recipe('demo-pe-lane', 'middle', 'opaque_lane', 'side_lane',
            (('independent', 'helper_return'), ('result', 'outcome')), _lane,
            'Caller invokes side_lane(saved x) after the opaque call; result XORs both returns'),
    _Recipe('demo-pe-signed-route', 'final', 'opaque_route', 'prepare_route',
            (('prior', 'helper_return'), ('hidden', 'helper_return'), ('result', 'outcome')), _route,
            'Caller saves prior, then returns -19 if prior is negative, else prior XOR hidden'),
)


def _gap_call(listing: str, symbol: str) -> Evidence:
    calls = re.findall(rf'(?m)^(@[0-9a-f]+): (call @[0-9a-f]+ <{re.escape(symbol)}>)$', listing)
    if len(calls) != 1:
        raise ValueError(f'Expected exactly one visible call to {symbol}.')
    address, text = calls[0]
    return Evidence(id='gap', kind='instruction', address=address, text=text)


def _example(recipe: _Recipe, compiler: str, assembly: str, evidence: list[Evidence],
             x: int, observations: list[dict[int, tuple[int, ...]]]) -> MixedExample:
    witnesses = tuple(dict(zip((s for s, _ in recipe.slots), rows[x], strict=True))
                      | {'hidden_return': hidden}
                      for hidden, rows in zip(_RETURNS, observations, strict=True))
    first_slot = recipe.slots[0][0]
    support = [_ENTRY_ID, f'fn.{recipe.helper}'] if recipe.helper else [_ENTRY_ID]
    proven = {first_slot}
    if recipe.phase == 'final' and witnesses[0]['prior'] < 0:
        proven.add('result')
    claims = []
    gap = f'body.{recipe.hidden}'
    for slot, _ in recipe.slots:
        values = {record[slot] for record in witnesses}
        if slot in proven:
            if len(values) != 1:
                raise ValueError(f'{recipe.family}/{x}: {slot} changes with the hidden body.')
            claims.append(Claim(slot=slot, mode='inferred', value=values.pop(), citations=support))
        else:
            if len(values) != len(_RETURNS):
                raise ValueError(f'{recipe.family}/{x}: no distinct witnesses for {slot}.')
            claims.append(Claim(slot=slot, mode='unknown', value=None, gap=gap, citations=['gap']))
    task = Task(id=f'{recipe.family}-{_INPUTS.index(x)}', track='cross-function',
                architecture='x86-64', compiler=compiler, optimization='O2', inputs=[x],
                entry=_ENTRY, disassembly=assembly, evidence=evidence,
                slots=[Slot(id=s, kind=k) for s, k in recipe.slots],
                withheld={gap: 'The hidden helper returns normally under the Windows x64 ABI '
                               'without modifying caller memory; no return value is supplied.'})
    answer = Answer(paths=[PathClaims(input=x, claims=claims)])
    case = Case(task=task, reference=answer, family=recipe.family, view=recipe.phase)
    if not score_case(case, answer)['exact']:
        raise ValueError(f'{task.id}: unscoped citation or invalid claim.')
    return MixedExample(case, recipe.phase, witnesses)


@dataclass(frozen=True)
class CompiledDemo:
    case: Case
    text: str

    def prompt(self) -> str:
        return self.text


def _demo(recipe: _Recipe, row: MixedExample) -> CompiledDemo:
    task = row.case.task
    path, = row.case.reference.paths
    evidence = {e.id: e for e in task.evidence}
    if recipe.helper:
        helper = evidence[f'fn.{recipe.helper}']
        ops = [line.split(': ', 1)[-1] for line in helper.text.splitlines()[1:]
               if not line.split(': ', 1)[-1].startswith(('ret', 'nop', 'xchg'))]
        excerpt = f'{helper.id}: {"; ".join(ops)}. {_ENTRY_ID}: {recipe.demo_note}'
    else:
        shift = re.search(r'(?m)^@[0-9a-f]+: (sar ecx,\s*0x3)$', evidence[_ENTRY_ID].text)
        if not shift:
            raise ValueError('Required signed argument-shift instruction is absent from PE example.')
        excerpt = f'{_ENTRY_ID}: {shift[1]} before the call. {recipe.demo_note}'
    gap = evidence['gap']
    solution = '; '.join(f'{c.slot}={c.mode} {json.dumps(c.value)}, cite {"+".join(c.citations)}'
                         + (f', gap {c.gap}' if c.gap else '') for c in path.claims)
    text = (f'Worked Windows x64 example, not this task: ECX={path.input}. {excerpt}. '
            f'gap at {gap.address}: {gap.text}; body withheld, normal return. '
            f'Solution: {solution}. Do not use example citations in the current task.')
    return CompiledDemo(row.case, text)


@dataclass(frozen=True)
class CompiledExamples:
    entries: tuple[MixedExample, ...]
    selected: dict[str, CompiledDemo]
    artifacts: tuple[dict, ...]

    def demos(self) -> dict[str, CompiledDemo]:
        return self.selected

    def payload(self) -> bytes:
        return MixedExamples(self.entries).payload()

    def manifest(self, payload: bytes) -> dict:
        return {
            'version': 1, 'split': 'compiled-development-examples', 'rows': len(self.entries),
            'native_counterfactuals': sum(len(e.witnesses) for e in self.entries),
            'families': sorted({e.case.family for e in self.entries}),
            'format': 'Windows x64 PE32+', 'file': 'examples.jsonl',
            'sha256': sha256(payload).hexdigest(),
            'demonstrations': {phase: demo.case.task.id for phase, demo in self.selected.items()},
            'demo_prompt_sha256': {phase: sha256(demo.text.encode()).hexdigest()
                                   for phase, demo in self.selected.items()},
            'artifacts': self.artifacts,
        }


def _capture(root: Path) -> CompiledExamples:
    gcc, objdump = _native_tools()
    toolchain = _toolchain(gcc, objdump, root)
    driver = (_SOURCE / 'driver.h').read_bytes()
    variants = [root / 'artifacts' / f'witness-{i}' for i in range(len(_RETURNS))]
    for variant in variants:
        variant.mkdir(parents=True)
    entries, selected, artifacts = [], {}, []
    for recipe in _RECIPES:
        observations = []
        visible = None
        binaries = set()
        helpers = (recipe.hidden, recipe.helper) if recipe.helper else (recipe.hidden,)
        for hidden, directory in zip(_RETURNS, variants, strict=True):
            fixture = _Fixture(recipe.family, 'train', 'O2', helpers, _INPUTS, (),
                               tuple(s for s, _ in recipe.slots), recipe.demo_note,
                               partial(recipe.oracle, hidden=hidden))
            listing, observed, artifact = _compile(gcc, objdump, directory / recipe.family,
                                                   fixture, toolchain, driver, opaque_return=hidden)
            public, cards, _ = _listing_evidence(listing, recipe.hidden)
            if visible is None:
                visible = public
            elif visible != public:
                raise ValueError(f'{recipe.family}: the counterfactual changed visible instructions.')
            binaries.add(artifact['binary_sha256'])
            observations.append(observed)
            artifacts.append(artifact | {'directory': directory.relative_to(root).as_posix(),
                                         'opaque_return': hidden})
        if len(binaries) != len(_RETURNS):
            raise ValueError(f'{recipe.family}: duplicate native implementation variants.')
        cards.extend([_gap_call(visible, recipe.hidden), Evidence(
            id='layout', kind='card', text='Windows x64 ABI: signed input in ECX. ' + recipe.demo_note,
        )])
        for x in _INPUTS:
            row = _example(recipe, toolchain, visible, cards, x, observations)
            entries.append(row)
            if x == _DEMO_INPUT:
                selected[recipe.phase] = _demo(recipe, row)
    return CompiledExamples(tuple(entries), selected, tuple(artifacts))


def build_compiled_examples() -> CompiledExamples:
    with TemporaryDirectory(prefix='veyra-compiled-examples-') as work:
        return _capture(Path(work))


def export_compiled_examples(output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix='veyra-compiled-examples-') as work:
        root = Path(work)
        catalog = _capture(root)
        payload = catalog.payload()
        manifest = catalog.manifest(payload)
        (root / manifest['file']).write_bytes(payload)
        (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        copytree(root, output)
    return manifest
