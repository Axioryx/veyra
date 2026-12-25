"""Build a separate SFT corpus from bundled, independently checked Windows PE fixtures."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from .bridge_compiled_examples import _gap_call
from .bridge_contract import Answer, Case, Claim, Evidence, PathClaims, Slot, Task
from .bridge_lab import (
    _ENTRY,
    _SOURCE,
    _STAGES,
    _compile,
    _Fixture,
    _listing_evidence,
    _native_tools,
    _toolchain,
)
from .bridge_suite import (
    SPLITS,
    _append,
    _artifacts,
    _manifest,
    _records,
    _rows,
    _sha,
    _task_shape,
    check_split_leakage,
    encoded,
    write_new_json,
)
from .bridge_verify import score_case

_INPUTS = (-(1 << 31), -133, -129, -65, -33, -24, -17, -16, -9, -4, -3, -1,
           0, 1, 2, 3, 4, 7, 8, 15, 16, 23, 61, (1 << 31) - 1)
_WITNESSES = (-43, 19)
_WIRE = ('first', 'middle', 'final', 'result')
_CONTRACT = 'The helper body is not supplied. It returns normally and does not modify caller memory.'
_SLOTS = [Slot(id=name, kind='helper_return', description=f'Signed return from {symbol}.')
          for name, symbol in zip(_WIRE[:3], _STAGES, strict=True)] + [
    Slot(id='result', kind='outcome', description='Signed EAX when fixture_entry returns.'),
]


@dataclass(frozen=True, slots=True)
class _Recipe:
    family: str
    split: str
    optimization: str
    first: Callable[[int], int]
    middle: Callable[[int], int]
    final: Callable[[int], int]
    outcome: Callable[[int, int, int, int], tuple[int, tuple[int, ...]]]
    middle_from_first: bool = False
    final_from: int | None = None

    def oracle(self, x: int, *, omitted: int | None, replacement: int) -> tuple[int, ...]:
        a = replacement if omitted == 0 else self.first(x)
        b = replacement if omitted == 1 else self.middle(a if self.middle_from_first else x)
        c = replacement if omitted == 2 else self.final(x if self.final_from is None
                                                        else (a, b)[self.final_from])
        return a, b, c, self.outcome(x, a, b, c)[0]

    def supports(self, x: int) -> tuple[tuple[int, ...], ...]:
        # Dependencies are derived from the authored rule, not witness agreement.
        middle = (0, 1) if self.middle_from_first else (1,)
        final = (2,) if self.final_from is None else (*((0,), middle)[self.final_from], 2)
        stages = ((0,), middle, final)
        _, result = self.outcome(x, 0, 0, 0)  # Route selection observes only the concrete input.
        return *stages, tuple(sorted({stage for producer in result for stage in stages[producer]}))


def _route(x: int, a: int, b: int, c: int) -> tuple[int, tuple[int, ...]]:
    match x & 3:
        case 0:
            return b - 18, (1,)
        case 1:
            return a + c, (0, 2)
        case 2:
            return -(c ^ 11), (2,)
        case _:
            return a - 12, (0,)


_RECIPES = (
    _Recipe('selective-signed-route', 'train', 'O1', lambda x: (x >> 3) - 2,
            lambda a: 5 * a + 3, lambda x: (x & 31) - 12,
            lambda x, a, b, c: (c ^ 21, (2,)) if x < 0 else (b - 9, (1,)),
            middle_from_first=True),
    _Recipe('selective-parity-mask', 'train', 'O2', lambda x: (x & 63) - 17,
            lambda x: (x >> 3) ^ 12, lambda x: 3 * (x & 15) - 20,
            lambda x, a, b, c: (b - c + a, (0, 1, 2)) if x & 1 else (b - c, (1, 2))),
    _Recipe('selective-lane-compose', 'train', 'O2', lambda x: (x >> 2) + 17,
            lambda x: (x & 127) - 54, lambda b: 3 * b - 29,
            lambda x, a, b, c: (c + 6, (2,)) if x & 2 else (a ^ 42, (0,)), final_from=1),
    _Recipe('selective-multi-route', 'train', 'O1', lambda x: (x & 31) ^ 23,
            lambda x: (x >> 5) + 26, lambda x: (x & 127) - 45, _route),
    _Recipe('selective-offset-compose', 'validation', 'O1', lambda x: (x & 31) - 18,
            lambda x: (x >> 7) - 61, lambda a: 7 - 5 * a,
            lambda x, a, b, c: (c + b, (1, 2)) if x & 8 else (b ^ 103, (1,)), final_from=0),
    _Recipe('selective-bit-contribution', 'validation', 'O2', lambda x: 7 * (x & 15) - 35,
            lambda x: (x >> 4) ^ 19, lambda x: (x & 127) >> 2,
            lambda x, a, b, c: (a + b - (c & 4), (0, 1, 2)) if x & 16 else (a + b, (0, 1))),
)


def _paths(recipe, omitted, observations, citations):
    paths = {}
    for x in _INPUTS:
        claims = []
        for i, (slot, dependencies) in enumerate(zip(_WIRE, recipe.supports(x), strict=True)):
            values = {rows[x][i] for rows in observations}
            unknown = omitted in dependencies
            if (unknown and len(values) < 2) or (not unknown and len(values) != 1):
                raise ValueError(f'{recipe.family}/{x}/{slot}: witnesses disagree with dependencies.')
            if unknown:
                claim = Claim(slot=slot, mode='unknown', value=None,
                              gap=f'body.{_STAGES[omitted]}', citations=['gap'])
            else:
                support = [*citations[_ENTRY], *(e for s in dependencies
                                                for e in citations[_STAGES[s]])]
                claim = Claim(slot=slot, mode='inferred', value=values.pop(), citations=support)
            claims.append(claim)
        paths[x] = PathClaims(input=x, claims=claims)
    return paths


def _view_cases(recipe, compiler, omitted, assembly, evidence, paths):
    view = 'intact' if omitted is None else f'missing-{_WIRE[omitted]}'
    withheld = {} if omitted is None else {f'body.{_STAGES[omitted]}': _CONTRACT}
    # Pair across result status where possible, then reverse every pair within its family.
    ordered = sorted(_INPUTS, key=lambda x: paths[x].claims[-1].mode == 'unknown')
    half = len(ordered) // 2
    for index, pair in enumerate(zip(ordered[:half], ordered[half:], strict=True)):
        for order, inputs in enumerate((pair, pair[::-1])):
            task = Task(id=f'{recipe.family}.{view}.{index}.{order}', track='cross-function',
                        architecture='x86-64', entry=_ENTRY, compiler=compiler,
                        optimization=recipe.optimization, inputs=list(inputs), disassembly=assembly,
                        evidence=evidence, withheld=withheld, slots=_SLOTS)
            answer = Answer(paths=[paths[x] for x in inputs])
            case = Case(task=task, family=recipe.family, group=recipe.family, view=view,
                        reference=answer)
            if not score_case(case, answer)['exact']:
                raise ValueError(f'{task.id}: invalid native-grounded reference.')
            yield case


def _capture(recipe, root, gcc, objdump, compiler, driver):
    family_root = root / 'artifacts' / recipe.split / recipe.family
    family_root.parent.mkdir(parents=True, exist_ok=True)
    artifacts, cases = [], []
    for omitted in (None, 0, 1, 2):
        hidden = None if omitted is None else _STAGES[omitted]
        observations = []
        for index, replacement in enumerate((None,) if hidden is None else _WITNESSES):
            directory = family_root if hidden is None else family_root / f'{hidden}-witness-{index}'
            fixture = _Fixture(recipe.family, recipe.split, recipe.optimization, _STAGES, _INPUTS,
                               (), _WIRE, '', partial(recipe.oracle, omitted=omitted,
                                                      replacement=replacement or 0))
            listing, rows, artifact = _compile(
                gcc, objdump, directory, fixture, compiler, driver, opaque_return=replacement,
                opaque_stage=None if omitted is None else omitted + 1,
            )
            current, cards, ids = _listing_evidence(listing, hidden)
            if not observations:
                assembly, evidence, citations = current, cards, ids
            elif current != assembly:
                raise ValueError(f'{recipe.family}: witness replacement changed visible evidence.')
            observations.append(rows)
            artifacts.append(artifact | {'directory': directory.relative_to(root).as_posix(),
                                         'omitted': hidden, 'opaque_return': replacement})
        if hidden is not None:
            evidence.append(_gap_call(assembly, hidden))
        evidence.append(Evidence(id='layout', kind='card', text=(
            'Windows x64 ABI: ECX is the signed input, EAX is the signed return. The entry '
            'stores the first, middle, and final helper returns in order through RDX.')))
        paths = _paths(recipe, omitted, observations, citations)
        cases.extend(_view_cases(recipe, compiler, omitted, assembly, evidence, paths))
    if len({a['binary_sha256'] for a in artifacts}) != len(artifacts):
        raise ValueError(f'{recipe.family}: expected distinct counterfactual PE binaries.')
    return cases, artifacts


def _excluded(roots: Sequence[Path]):
    cases, sources, binaries, seen, challenges = [], {}, {}, set(), []
    for root in roots:
        manifest = _manifest(root)
        challenges.append(manifest['challenge'])
        for source in (root / 'artifacts').rglob('fixture.c'):
            sources[source.parent.name] = source.read_text(encoding='utf-8')
        for binary in (root / 'artifacts').rglob('fixture.exe'):
            binaries.setdefault(binary.parent.name, []).append(_sha(binary.read_bytes()))
        for split in SPLITS:
            for row in _records(root / split / 'tasks.jsonl'):
                task = Task.model_validate(row)
                shape = _task_shape(task)
                if shape not in seen:
                    seen.add(shape)
                    family = task.id.partition('.')[0]
                    task = task.model_copy(update={'id': f'excluded-{len(cases)}'})
                    cases.append(Case(task=task, family=family, reference=Answer(paths=[])))
    return cases, sources, binaries, challenges


def export_selective(benchmark: Path, output: Path, *, exclude: Sequence[Path] = ()) -> dict:
    """Generate fresh supervised train/validation splits without ingesting holdout labels."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    archived, old_sources, old_binaries, challenges = _excluded((benchmark, *exclude))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='veyra-selective-', dir=output.parent) as scratch:
        root = Path(scratch) / 'suite'
        root.mkdir()
        gcc, objdump = _native_tools()
        compiler = _toolchain(gcc, objdump, root)
        driver = (_SOURCE / 'driver.h').read_bytes()
        splits = {split: [] for split in SPLITS}
        artifacts = []
        for recipe in _RECIPES:
            rows, records = _capture(recipe, root, gcc, objdump, compiler, driver)
            splits[recipe.split].extend(rows)
            artifacts.extend(records)
        sources, binaries = _artifacts(root)
        for record in artifacts:
            family = record['family']
            split = next(r.split for r in _RECIPES if r.family == family)
            if record['omitted'] is not None:
                binaries[split][family].append(record['binary_sha256'])
        leakage = check_split_leakage(dict(splits, excluded=archived),
                                      sources=dict(sources, excluded=old_sources),
                                      binaries=dict(binaries, excluded=old_binaries))
        stats = {}
        for split, cases in splits.items():
            _append(root / split / 'tasks.jsonl', _rows(c.task.model_dump() for c in cases))
            _append(root / split / 'key.jsonl', _rows(
                {'id': c.task.id, **c.model_dump(exclude={'task'})} for c in cases))
            stats[split] = {
                'rows': len(cases), 'families': sorted({c.family for c in cases}),
                'views': dict(Counter(c.view for c in cases)),
                'claims': dict(Counter(claim.mode for c in cases for p in c.reference.paths
                                       for claim in p.claims)),
            }
        write_new_json(root / 'native-provenance.json', {
            'method': 'Native observations checked against independent arithmetic and dependencies.',
            'observations': len(_INPUTS) * len(artifacts), 'artifacts': artifacts,
        })
        files = {p.relative_to(root).as_posix(): _sha(p.read_bytes()) for p in root.rglob('*')
                 if p.is_file()}
        manifest = {'format': 1, 'protocol': 'bridge-v7', 'purpose': 'selective-abstention-sft',
                    'seed': 0, 'splits': stats, 'leakage': leakage, 'files': files,
                    'excluded_suites': challenges, 'challenge': _sha(encoded(files))}
        write_new_json(root / 'manifest.json', manifest)
        root.rename(output)
    return manifest
