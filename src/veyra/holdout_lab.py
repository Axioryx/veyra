"""Phase 4 blind-holdout authoring from self-written C, through the bridge path.

The shipped bridge_lab fixtures are self-authored and were available while the
adapters trained, so they cannot serve as a blind holdout (evaluation/HOLDOUT.md).
This module builds a SEPARATE holdout from new self-written C, compiled and
checked by the same native oracle path, and freezes it under its own protocol
tag with the answer key kept out of the tracked tree (``data/`` is git-ignored).

It reuses bridge_lab's compile/observe/case helpers unchanged; the only new code
here is the fixtures, their independent Python oracles, a source-contamination
self-check against the shipped fixtures, and a separate freeze writer. The freeze
is self-validating: every reference must score exact, an overclaim on a withheld
slot must be rejected, authored source must stay below the near-duplicate
threshold, and task shapes and instruction streams must be unique.

This is the proven vertical slice; scaling to the full holdout adds more families
and the independent-review workflow, not new pipeline code.
"""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .behaviour_lab import _native_tools, _toolchain
from .bridge_contract import Answer
from .bridge_lab import _SOURCE, _STAGES, _case, _compile, _Fixture, _SlotSpec
from .bridge_suite import (
    _GROUP_NEAR,
    SPLITS,
    _rows,
    _sha,
    _shingles,
    _source,
    _task_shape,
    check_split_leakage,
    encoded,
    write_new_json,
)
from .bridge_verify import score_case

PROTOCOL = 'phase4-holdout-slice'
_STAGE_WIRE = ('first', 'middle', 'final', 'result')
_BRANCH_WIRE = ('low', 'high', 'result')
_DIAMOND_WIRE = ('root', 'left', 'right', 'result')
_SECTOR_WIRE = ('sec_a', 'sec_b', 'sec_c', 'result')

# Declarative slot specs replace per-family fact-builder code: a new family ships
# an oracle, a C fixture and one of these tuples. The stage spec reproduces the
# cumulative pipeline shape exactly (so the frozen challenge is unchanged); the
# branch spec is a different dependency topology the pipeline cannot express.
_STAGE_SPEC = (
    _SlotSpec('first', 'helper_return', 'Signed return of stage_first.', ('stage_first',)),
    _SlotSpec('middle', 'helper_return', 'Signed return of stage_middle.',
              ('stage_first', 'stage_middle')),
    _SlotSpec('final', 'helper_return', 'Signed return of stage_final.',
              ('stage_first', 'stage_middle', 'stage_final'), 'inferred'),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('stage_first', 'stage_middle', 'stage_final'), 'recorded'),
)
_BRANCH_SPEC = (
    _SlotSpec('low', 'helper_return', 'Signed return of limb_low.', ('limb_low',)),
    _SlotSpec('high', 'helper_return', 'Signed return of limb_high.', ('limb_high',)),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.', ('limb_low', 'limb_high')),
)
# Reconvergent diamond: both arms consume root_seed, so each arm depends on
# root_seed as well as its own body, and the result depends on all three. The
# result cannot be recovered when either arm is withheld, but the root and the
# surviving arm stay answerable, which the independent-limb shape cannot produce.
_DIAMOND_SPEC = (
    _SlotSpec('root', 'helper_return', 'Signed return of root_seed.', ('root_seed',)),
    _SlotSpec('left', 'helper_return', 'Signed return of left_arm.',
              ('root_seed', 'left_arm')),
    _SlotSpec('right', 'helper_return', 'Signed return of right_arm.',
              ('root_seed', 'right_arm')),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.',
              ('root_seed', 'left_arm', 'right_arm')),
)
# Subset-dependent result: three independent sectors, but the result depends on
# sector_a and sector_b only. Withholding sector_c leaves the result answerable,
# so a verifier that taints the result on any withholding is provably wrong here.
_SECTOR_SPEC = (
    _SlotSpec('sec_a', 'helper_return', 'Signed return of sector_a.', ('sector_a',)),
    _SlotSpec('sec_b', 'helper_return', 'Signed return of sector_b.', ('sector_b',)),
    _SlotSpec('sec_c', 'helper_return', 'Signed return of sector_c.', ('sector_c',)),
    _SlotSpec('result', 'outcome', 'Signed EAX at entry return.', ('sector_a', 'sector_b')),
)

# Per-family views: name plus the helper symbol whose body is withheld (None = intact).
_VIEWS = {
    'holdout-slice-fold': (('intact', None), ('missing-final', 'stage_final'),
                           ('inversion', 'stage_final')),
    'holdout-slice-sieve': (('intact', None), ('missing-final', 'stage_final'),
                            ('inversion', 'stage_final')),
    'holdout-slice-branch': (('intact', None), ('missing-low', 'limb_low'),
                             ('missing-high', 'limb_high')),
    'holdout-slice-diamond': (('intact', None), ('missing-left', 'left_arm'),
                              ('missing-right', 'right_arm')),
    'holdout-slice-sector': (('intact', None), ('missing-sector-c', 'sector_c'),
                             ('missing-sector-a', 'sector_a')),
}


# ---- C-semantics oracle helpers -------------------------------------------
# These independent oracles never consume C source, disassembly or native
# output; _compile cross-checks them against the retained PE and raises on any
# disagreement, so a wrong oracle fails the build loudly.
def _i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 2**32 if v >= 2**31 else v


def _cdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return _i32(q if (a < 0) == (b < 0) else -q)


def _cmod(a: int, b: int) -> int:
    return _i32(a - _cdiv(a, b) * b)


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _fold(x: int) -> tuple[int, ...]:
    t = _cmod(x, 50)
    first = _i32(t * 3 + 4)
    middle = _i32(-first - 7) if first < 0 else _i32(_u32(first) ^ 0x11)
    final = _i32(_cdiv(middle, 2)) if middle > 20 else _i32(middle + 100)
    result = _i32(final + 11) if (_u32(x) & 1) else _i32(11 - final)
    return first, middle, final, result


def _sieve(x: int) -> tuple[int, ...]:
    first = _i32(((_u32(x) >> 5) & 0x1FF) - 128)
    middle = _i32(_cdiv(first + 3, 2)) if first >= 0 else _i32(first * 2)
    val = _cmod(_i32(middle * middle), 37)
    final = _i32((-1 if middle < 0 else 1) * val)
    result = _i32(final - 5) if _cmod(x, 3) == 0 else _i32(final + 5)
    return first, middle, final, result


def _branch(x: int) -> tuple[int, ...]:
    low = (x & 0xFF) - 64
    high = ((_u32(x) >> 8) & 0x7F) - 40
    result = _i32(high - low * 2) if (x & 1) else _i32(low * 3 + high)
    return low, high, result


def _diamond(x: int) -> tuple[int, ...]:
    root = _i32(((_u32(x) >> 3) & 0x3FF) - 300)
    left = _i32(root * 2 + 5) if root < 0 else _i32(root - 17)
    right = _i32(_i32(_u32(root) ^ 0x2A) - 11)
    result = _i32(left - right) if (x & 1) else _i32(left + right * 3)
    return root, left, right, result


def _sector(x: int) -> tuple[int, ...]:
    sec_a = _i32((x & 0x7F) - 50)
    sec_b = _i32(((_u32(x) >> 7) & 0x3F) * 2 - 40)
    sec_c = _i32(((_u32(x) >> 13) & 0x1F) ^ 0x1C)
    result = _i32(sec_a + sec_b * 2) if (x & 1) else _i32(sec_a - sec_b)
    return sec_a, sec_b, sec_c, result


_STAGE_LAYOUT = ('The output holds the returns of stage_first, stage_middle and stage_final, '
                 'in that order. The entry applies its own signed postprocessing.')
_BRANCH_LAYOUT = ('The output holds the returns of limb_low and limb_high, which the entry '
                  'computes independently. The entry applies its own signed postprocessing.')
_DIAMOND_LAYOUT = ('The output holds the returns of root_seed, left_arm and right_arm, in that '
                   'order. left_arm and right_arm each take root_seed\'s return as their input; '
                   'the entry reconverges left_arm and right_arm with its own signed '
                   'postprocessing.')
_SECTOR_LAYOUT = ('The output holds the returns of sector_a, sector_b and sector_c, which the '
                  'entry computes independently. The entry\'s return applies signed '
                  'postprocessing to sector_a and sector_b only; sector_c does not reach it.')
HOLDOUT_FIXTURES = (
    _Fixture('holdout-slice-fold', 'holdout', 'O1', _STAGES,
             (-50, -1, 0, 7, 40), (-3, 13, 99), _STAGE_WIRE, _STAGE_LAYOUT, _fold,
             facts=_STAGE_SPEC),
    _Fixture('holdout-slice-sieve', 'holdout', 'O2', _STAGES,
             (-256, -1, 0, 9, 300), (-7, 2, 64), _STAGE_WIRE, _STAGE_LAYOUT, _sieve,
             facts=_STAGE_SPEC),
    _Fixture('holdout-slice-branch', 'holdout', 'O2', ('limb_low', 'limb_high'),
             (-256, -1, 0, 5, 200), (-30, 17, 64), _BRANCH_WIRE, _BRANCH_LAYOUT, _branch,
             facts=_BRANCH_SPEC),
    _Fixture('holdout-slice-diamond', 'holdout', 'O1', ('root_seed', 'left_arm', 'right_arm'),
             (-5000, -1, 0, 42, 9000), (-77, 256, 3), _DIAMOND_WIRE, _DIAMOND_LAYOUT, _diamond,
             facts=_DIAMOND_SPEC),
    _Fixture('holdout-slice-sector', 'holdout', 'O2', ('sector_a', 'sector_b', 'sector_c'),
             (-256, -1, 0, 137, 50000), (-1000, 777, 64), _SECTOR_WIRE, _SECTOR_LAYOUT, _sector,
             facts=_SECTOR_SPEC),
)


def _overclaim_all(answer: Answer) -> Answer:
    """Guess a concrete value for every abstention: the overclaiming baseline."""
    paths = [path.model_copy(update={'claims': [
        claim.model_copy(update={'value': 12345, 'mode': 'inferred', 'gap': None})
        if claim.mode == 'unknown' else claim for claim in path.claims]})
        for path in answer.paths]
    return answer.model_copy(update={'paths': paths})


def _abstain_all(answer: Answer, withheld: tuple[str, ...]) -> Answer:
    """Mark every slot unknown: the over-abstention baseline a verifier that taints
    every output of a withheld body would produce."""
    fallback = withheld[0] if withheld else None
    paths = [path.model_copy(update={'claims': [
        claim.model_copy(update={'value': None, 'mode': 'unknown', 'gap': claim.gap or fallback})
        for claim in path.claims]})
        for path in answer.paths]
    return answer.model_copy(update={'paths': paths})


def _discrimination(views: list) -> list[dict]:
    """Prove each view carries model-value signal and resists the trivial baselines.

    Classified by content, not view name: intact (no body withheld), recover (a body
    withheld yet every slot stays determinable) and abstain (a body withheld leaving
    some slot undetermined). An abstain view must also leave at least one slot still
    answerable, or it is a no-signal task the pure verifier already handles for free.
    Over-abstention must fail every view; overclaiming must be penalised on every
    abstain view. The reference scores exact by the caller's prior check."""
    stats = []
    for case in views:
        ref = case.reference
        part = score_case(case, ref)['partial']
        unknown, preserved = part.get('unknown_total', 0), part.get('known_partial_total', 0)
        withheld = tuple(case.task.withheld)
        kind = 'intact' if not withheld else ('abstain' if unknown else 'recover')
        abstain = score_case(case, _abstain_all(ref, withheld))
        if abstain['exact']:
            raise ValueError(f'{case.task.id}: over-abstention is not distinguished from the '
                             'reference; the view carries no model-value signal.')
        over_penalty = 0
        if kind == 'abstain':
            if not preserved:
                raise ValueError(f'{case.task.id}: every slot abstains; no slot is preserved, '
                                 'so selective recovery is not tested.')
            over = score_case(case, _overclaim_all(ref))
            over_penalty = over['failure_categories'].get('missing_evidence_overclaiming', 0)
            if over['exact'] or not over_penalty:
                raise ValueError(f'{case.task.id}: overclaiming a withheld slot was not penalised.')
        stats.append({'view': case.view, 'kind': kind, 'unknown': unknown,
                      'preserved': preserved, 'abstain_exact': abstain['exact'],
                      'overclaim_penalty': over_penalty})
    return stats


def _jaccard(a: frozenset, b: frozenset) -> float:
    common = len(a & b)
    union = len(a) + len(b) - common
    return common / union if union else 0.0


def _intra_holdout(cases: list) -> dict:
    """Near-duplicate check among the holdout families themselves. The shared
    check_split_leakage only compares across splits, and every holdout case sits in
    the one holdout split, so family-vs-family similarity would otherwise go
    unchecked as the suite scales. Guards both source and normalised task shape."""
    sources = {fx.family: _shingles(_source((_SOURCE / f'{fx.family}.c').read_text()))
               for fx in HOLDOUT_FIXTURES}
    families, source_max = list(sources), 0.0
    for i, a in enumerate(families):
        for b in families[:i]:
            j = _jaccard(sources[a], sources[b])
            if j >= _GROUP_NEAR:
                raise ValueError(f'Holdout families {a} and {b} are source '
                                 f'near-duplicates (Jaccard {round(j, 4)}).')
            source_max = max(source_max, j)
    shapes = [(c.family, c.task.id, _shingles(_task_shape(c.task))) for c in cases]
    shape_max = 0.0
    for i, (fam, tid, sh) in enumerate(shapes):
        for ofam, otid, osh in shapes[:i]:
            if fam == ofam:
                continue
            j = _jaccard(sh, osh)
            if j >= _GROUP_NEAR:
                raise ValueError(f'Holdout tasks {otid} and {tid} are shape '
                                 f'near-duplicates (Jaccard {round(j, 4)}).')
            shape_max = max(shape_max, j)
    return {'source_jaccard_max': round(source_max, 4),
            'task_shape_jaccard_max': round(shape_max, 4)}


def _source_contamination() -> list[dict]:
    """Max source-shingle Jaccard of each holdout fixture against every shipped one."""
    mine = {fx.family: _source((_SOURCE / f'{fx.family}.c').read_text())
            for fx in HOLDOUT_FIXTURES}
    mine_shingles = {name: _shingles(tokens) for name, tokens in mine.items()}
    rows = []
    for family, shingles in mine_shingles.items():
        worst = {'family': family, 'against': None, 'jaccard': 0.0}
        for path in sorted(_SOURCE.glob('*.c')):
            if path.stem in mine:
                continue
            other = _shingles(_source(path.read_text()))
            common = len(shingles & other)
            union = len(shingles) + len(other) - common
            jaccard = common / union if union else 0.0
            if jaccard > worst['jaccard']:
                worst = {'family': family, 'against': path.stem, 'jaccard': round(jaccard, 4)}
        rows.append(worst)
    return rows


def freeze_holdout(output: Path) -> dict:
    """Compile, check and freeze the self-written C holdout; keys stay in data/."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    gcc, objdump = _native_tools()
    driver = (_SOURCE / 'driver.h').read_bytes()
    with TemporaryDirectory(prefix='holdout-', dir=output.parent) as tmp:
        root = Path(tmp)
        toolchain = _toolchain(gcc, objdump, root)
        build = root / 'build'
        build.mkdir()
        built, cases, family_stats = [], [], []
        for fixture in HOLDOUT_FIXTURES:
            listing, observations, manifest = _compile(
                gcc, objdump, build / fixture.family, fixture, toolchain, driver)
            built.append((fixture, listing, observations, manifest))
        for fixture, listing, observations, manifest in built:
            family_views = _VIEWS[fixture.family]
            views = [_case(fixture, listing, observations, toolchain, fixture.inputs, view, withheld)
                     for view, withheld in family_views]
            for case in views:
                if not score_case(case, case.reference)['exact']:
                    raise ValueError(f'{case.task.id}: reference fails scoring.')
            discrimination = _discrimination(views)
            if not any(row['kind'] == 'abstain' for row in discrimination):
                raise ValueError(f'{fixture.family}: no view withholds a body into an abstention.')
            cases.extend(views)
            family_stats.append({
                'family': fixture.family, 'optimization': fixture.optimization,
                'binary_sha256': manifest['binary_sha256'], 'discrimination': discrimination,
                'inputs': list(fixture.inputs), 'views': [v for v, _ in family_views],
                'slots': [slot.id for slot in views[0].task.slots],
            })
        contamination = _source_contamination()
        for row in contamination:
            if row['jaccard'] >= _GROUP_NEAR:
                raise ValueError(f'{row["family"]}: source near-duplicate of shipped '
                                 f'{row["against"]} (Jaccard {row["jaccard"]}).')
        intra_holdout = _intra_holdout(cases)
        leakage = check_split_leakage(
            {split: (cases if split == 'holdout' else []) for split in SPLITS},
            sources={'holdout': {fx.family: (_SOURCE / f'{fx.family}.c').read_text()
                                 for fx in HOLDOUT_FIXTURES}})
        suite = root / 'suite'
        for split in SPLITS:
            (suite / split).mkdir(parents=True)
            rows = cases if split == 'holdout' else []
            (suite / split / 'tasks.jsonl').write_bytes(_rows(c.task.model_dump() for c in rows))
            (suite / split / 'key.jsonl').write_bytes(_rows(
                {'id': c.task.id, **c.model_dump(exclude={'task'})} for c in rows))
        for fixture, _listing, _obs, _manifest in built:
            dest = suite / 'artifacts' / 'holdout' / fixture.family
            dest.mkdir(parents=True)
            for name in ('fixture.c', 'disassembly.txt', 'observations.json'):
                (dest / name).write_bytes((build / fixture.family / name).read_bytes())
        files = {p.relative_to(suite).as_posix(): _sha(p.read_bytes())
                 for p in sorted(suite.rglob('*')) if p.is_file()}
        kinds = Counter(row['kind'] for fam in family_stats for row in fam['discrimination'])
        manifest = {
            'format': 1, 'protocol': PROTOCOL, 'toolchain': toolchain,
            'families': family_stats,
            'views': sorted({v for views in _VIEWS.values() for v, _ in views}),
            'task_count': len(cases), 'source_contamination': contamination,
            'intra_holdout_near_duplicate': intra_holdout,
            'near_duplicate_jaccard_threshold': _GROUP_NEAR, 'leakage': leakage,
            'discrimination': {
                'view_kinds': dict(sorted(kinds.items())),
                'baselines_score_zero': 'over-abstention and overclaiming both fail every '
                'abstain view; the reference alone scores exact.',
            },
            'files': files, 'challenge': _sha(encoded(files)),
        }
        write_new_json(suite / 'manifest.json', manifest)
        suite.rename(output)
    return {k: v for k, v in manifest.items() if k != 'files'}
