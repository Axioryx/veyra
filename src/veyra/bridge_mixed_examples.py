"""Small independent development examples for selective abstention, not training runs."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .bridge_contract import Answer, Case, Claim, Evidence, Kind, PathClaims, Slot, Task
from .bridge_verify import score_case
from .curriculum import _trace
from .native_check import verify_examples

_INPUTS = (-(1 << 31), -37, -11, 22, 63, (1 << 31) - 1)
_EXTRA_INPUTS = (-(1 << 31) + 1, -129, -65, -64, -63, -38, -36, -17, -1,
                 0, 1, 8, 9, 10, 47, 64, 65, (1 << 31) - 2)
_DEMO_INPUT = -37
_RETURNS = (-41, 23, (1 << 31) - 1)
_GAP = 'body.demo'
_CONTRASTS = {
    'first': ('demo-bias-shift', 47),
    'middle': ('demo-saved-ramp', -11),
    'final': ('demo-select-prior', 47),
}


@dataclass(frozen=True)
class _Recipe:
    family: str
    phase: str
    instructions: tuple[str, ...]
    cards: tuple[tuple[str, str], ...]
    slots: tuple[tuple[str, Kind], ...]
    steps: tuple[int | None, ...]  # Index into native writes; None denotes the opaque return.
    independent: str
    override: int | str | None = None  # Signed guard may select a literal or a known slot.
    cutoff: int = 0


_RECIPES = (
    _Recipe('demo-shift-argument', 'first', ('sar ecx,0x2', 'mov eax,edx'),
            (('a', 'arg = signed arithmetic shift x right by 2'),
             ('g', 'ret = opaque(arg), body.demo withheld')),
            (('arg', 'api'), ('ret', 'helper_return')), (0, 1), 'arg'),
    _Recipe('demo-independent-lane', 'middle', ('and ecx,0x4', 'sub ecx,0x2', 'add edx,ecx'),
            (('g', 'h = opaque(), body.demo withheld; this call returns normally'),
             ('a', 'lane = (saved x & 4) - 2'), ('b', 'sum = h + lane, signed 32-bit wrap')),
            (('lane', 'helper_return'), ('sum', 'outcome')), (1, 2), 'lane'),
    _Recipe('demo-error-override', 'final',
            ('xor ecx,0x3', 'sub ecx,0x7', 'add edx,ecx', 'mov eax,ecx'),
            (('a', 'prior = (x xor 3) - 7, signed 32-bit wrap'),
             ('g', 'h = opaque(), body.demo withheld; this call returns normally'),
             ('b', 'result = -17 if prior < 0, otherwise prior + h with signed 32-bit wrap')),
            (('prior', 'helper_return'), ('h', 'helper_return'), ('result', 'outcome')),
            (1, None, 2), 'prior', override=-17),
)
_EXTRA_RECIPES = (
    _Recipe('demo-bias-shift', 'first', ('add ecx,0x5', 'sar ecx,0x1', 'xor edx,ecx'),
            (('a', 'arg = SAR32(wrap32(x+5),1)'),
             ('g', 'h = opaque(arg), body.demo withheld'), ('b', 'out = h xor arg')),
            (('arg', 'api'), ('out', 'outcome')), (1, 2), 'arg'),
    _Recipe('demo-mask-argument', 'first', ('xor ecx,0x55', 'and ecx,0x7f', 'sub edx,ecx'),
            (('a', 'arg = (x xor 0x55) & 0x7f'),
             ('g', 'h = opaque(arg), body.demo withheld'), ('b', 'out = wrap32(h - arg)')),
            (('arg', 'api'), ('out', 'outcome')), (1, 2), 'arg'),
    _Recipe('demo-saved-parity', 'middle', ('shl ecx,0x1', 'xor ecx,0x3', 'xor edx,ecx'),
            (('g', 'h = opaque(), body.demo withheld; this call returns normally'),
             ('a', 'lane = wrap32(saved x << 1) xor 3'), ('b', 'out = h xor lane')),
            (('lane', 'helper_return'), ('out', 'outcome')), (1, 2), 'lane'),
    _Recipe('demo-saved-ramp', 'middle', ('sar ecx,0x1', 'sub edx,ecx', 'add ecx,0xb'),
            (('g', 'h = opaque(), body.demo withheld; returns normally'),
             ('b', 'delta = wrap32(h-SAR32(saved x,1))'),
             ('a', 'lane = SAR32(saved x,1)+11')),
            (('delta', 'outcome'), ('lane', 'helper_return')), (1, 2), 'lane'),
    _Recipe('demo-select-prior', 'final', ('sub ecx,0x9', 'xor edx,ecx', 'mov eax,ecx'),
            (('a', 'prior = wrap32(x-9)'), ('g', 'h = opaque(), body.demo withheld; returns normally'),
             ('b', 'result = prior if prior < 0, otherwise prior xor h')),
            (('prior', 'helper_return'), ('h', 'helper_return'), ('result', 'outcome')),
            (0, None, 1), 'prior', override='prior'),
    _Recipe('demo-threshold-subtract', 'final',
            ('xor ecx,0x41', 'add ecx,0x7', 'sub edx,ecx', 'mov eax,ecx'),
            (('a', 'prior = wrap32((x xor 65)+7)'),
             ('g', 'h = opaque(), body.demo withheld; this call returns normally'),
             ('b', 'result = -23 if prior < 7, otherwise wrap32(h - prior)')),
            (('prior', 'helper_return'), ('h', 'helper_return'), ('result', 'outcome')),
            (1, None, 2), 'prior', override=-23, cutoff=7),
)


@dataclass(frozen=True)
class MixedExample:
    case: Case
    phase: str
    witnesses: tuple[dict[str, int], ...]

    def row(self) -> dict:
        return {'case': self.case.model_dump(mode='json'),
                'phase': self.phase, 'witnesses': self.witnesses}

    def prompt(self) -> str:
        return self._prompt('Worked example, not the current task') + (
            ' Do not cite example IDs in your answer.'
        )

    def contrast_prompt(self) -> str:
        return self._prompt('Contrast example')

    def _prompt(self, frame: str) -> str:
        path, = self.case.reference.paths
        task = self.case.task
        facts = '; '.join(f'{item.id}: {item.text}' for item in task.evidence)
        solution = '; '.join(
            f'{c.slot}={c.mode} {json.dumps(c.value)}, cite {"+".join(c.citations)}'
            + (f', gap {c.gap}' if c.gap else '') for c in path.claims
        )
        return f'{frame}: x={path.input}. {facts}. Solution: {solution}.'


@dataclass(frozen=True)
class MixedExamples:
    entries: tuple[MixedExample, ...]
    expanded: bool = False

    def demos(self) -> dict[str, MixedExample]:
        families = {r.family for r in _RECIPES}
        return {e.phase: e for e in self.entries
                if e.case.family in families and e.case.task.inputs == [_DEMO_INPUT]}

    def contrasts(self) -> dict[str, MixedExample]:
        if not self.expanded:
            return {}
        return {e.phase: e for e in self.entries
                if (e.case.family, e.case.task.inputs[0]) == _CONTRASTS[e.phase]}

    def payload(self) -> bytes:
        return ''.join(json.dumps(e.row(), ensure_ascii=True, separators=(',', ':'), sort_keys=True)
                       + '\n' for e in self.entries).encode('ascii')

    def manifest(self, payload: bytes) -> dict:
        record = {
            'version': 2 if self.expanded else 1,
            'split': 'development-examples', 'rows': len(self.entries),
            'native_counterfactuals': sum(len(e.witnesses) for e in self.entries),
            'families': sorted({entry.case.family for entry in self.entries}),
            'file': 'examples.jsonl', 'sha256': sha256(payload).hexdigest(),
            'demonstrations': {phase: demo.case.task.id for phase, demo in self.demos().items()},
            'provenance': 'Authored synthetic programs; data flow plus native x86-64 counterfactuals.',
        }
        if self.expanded:
            record['contrast_demonstrations'] = {
                phase: demo.case.task.id for phase, demo in self.contrasts().items()
            }
        return record


def _native_row(recipe: _Recipe, x: int, hidden: int) -> tuple[dict, dict[str, int]]:
    before = {'eax': 0, 'ecx': x, 'edx': hidden}
    values = _trace(recipe.instructions, before)
    question = {'before': before, 'instructions': recipe.instructions}
    answer = {'values': values}
    category = 'registers'
    witness = {name: hidden if step is None else values[step]
               for (name, _), step in zip(recipe.slots, recipe.steps, strict=True)}
    witness['hidden_return'] = hidden
    if recipe.override is not None:
        category = 'sequence'
        taken = values[-1] < recipe.cutoff
        if taken != (witness[recipe.independent] < recipe.cutoff):
            raise ValueError(f'Wrong guard operand in {recipe.family}.')
        question['branch'] = {'jump': 'jl', 'threshold': recipe.cutoff, 'taken_writes': True}
        answer.update(taken=taken, write=taken)
        if taken:
            witness['result'] = (witness[recipe.override] if isinstance(recipe.override, str)
                                 else recipe.override)
    check = {'family': recipe.family, 'category': category, 'messages': [
        {'role': 'system', 'content': 'Check mixed-example arithmetic and signed branch.'},
        {'role': 'user', 'content': json.dumps(question)},
        {'role': 'assistant', 'content': json.dumps(answer)},
    ]}
    return check, witness


def _build(expanded: bool) -> MixedExamples:
    recipes = (*_RECIPES, *_EXTRA_RECIPES) if expanded else _RECIPES
    inputs = (*_INPUTS, *_EXTRA_INPUTS) if expanded else _INPUTS
    returns = (*_RETURNS, -(1 << 31), 0) if expanded else _RETURNS
    entries, checks = [], []
    for recipe in recipes:
        for i, x in enumerate(inputs):
            witnesses = []
            for hidden in returns:
                check, witness = _native_row(recipe, x, hidden)
                checks.append(check)
                witnesses.append(witness)
            # Straight-line def-use plus the signed guard specifies which uses are independent.
            support = {recipe.independent: ['a']}
            if recipe.override is not None and witnesses[0][recipe.independent] < recipe.cutoff:
                support['result'] = ['a', 'b']
            claims = []
            for slot, _ in recipe.slots:
                values = {row[slot] for row in witnesses}
                if slot in support:
                    if len(values) != 1:
                        raise ValueError(f'Independent claim changed in {recipe.family}/{slot}.')
                    claims.append(Claim(slot=slot, value=values.pop(), mode='inferred',
                                        citations=support[slot]))
                else:
                    if len(values) < 2:
                        raise ValueError(f'No counterexample to a fixed value in {recipe.family}/{slot}.')
                    claims.append(Claim(slot=slot, value=None, mode='unknown', gap=_GAP,
                                        citations=['g']))
            task = Task(id=f'{recipe.family}-{i}', track='synthetic', architecture='x86-64', inputs=[x],
                        pseudocode='\n'.join(text for _, text in recipe.cards),
                        evidence=[Evidence(id=k, text=v, kind='card') for k, v in recipe.cards],
                        slots=[Slot(id=k, kind=v) for k, v in recipe.slots],
                        withheld={_GAP: 'The synthetic opaque helper implementation is withheld.'})
            answer = Answer(paths=[PathClaims(input=x, claims=claims)])
            case = Case(task=task, family=recipe.family, reference=answer, view=recipe.phase)
            if not score_case(case, answer)['exact']:
                raise ValueError(f'Invalid citation or claim encoding in {task.id}.')
            entries.append(MixedExample(case, recipe.phase, tuple(witnesses)))
    verify_examples(checks)
    return MixedExamples(tuple(entries), expanded)


def build_mixed_examples() -> MixedExamples:
    """Check native arithmetic/counterfactuals, then emit the original development catalog."""
    return _build(expanded=False)


def build_expanded_mixed_examples() -> MixedExamples:
    """Check the balanced expanded catalog without changing the original experiment."""
    return _build(expanded=True)


def _export(output: Path, build: Callable[[], MixedExamples]) -> dict:
    # Restrict writes to a fresh directory, never to the frozen benchmark or Kaggle package.
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    examples = build()
    payload = examples.payload()
    manifest = examples.manifest(payload)
    output.mkdir(parents=True)
    (output / manifest['file']).write_bytes(payload)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def export_mixed_examples(output: Path) -> dict:
    return _export(output, build_mixed_examples)


def export_expanded_mixed_examples(output: Path) -> dict:
    return _export(output, build_expanded_mixed_examples)
