"""V10: rebalance the V9 route targets so committed slots dominate.

V9 (:mod:`veyra.curriculum_route`) already does the thing the holdout needed -- it
defers the integer to the verifier and emits only a symbolic route -- yet it collapsed
to near-universal abstention on the blind holdout (over-abstention 0.856, concentrated
100% in intact views, every intact slot marked ``mode:unknown`` with valid JSON). So
value deferral was not the missing piece.

The measured cause is the **training-target balance**. In V9's ``train`` split the route
slots are ~41.7% ``null`` (abstain) against ~58.3% routed (commit): ``calls`` is 0% null,
but ``missing`` is ~83% null, because hiding one body nulls it *and* the null propagates
to every downstream body (~2.5 null slots per missing task), and ``missing`` is half the
chained-call training. :mod:`veyra.evaluation` HOLDOUT.md targets only ~20% genuine-gap
unknowns, so V9 is roughly twice over-weighted toward abstention -- enough to teach
``mode:unknown`` as the default, which then fires on every determinable slot.

V10 keeps V9's design unchanged -- same symbolic routing, same verifier owning the
numbers, ``null`` still reserved for a real cited gap -- and changes only the mix in the
*trained* splits: it subsamples the ``missing`` category to :data:`MISSING_KEEP` of its
rows while keeping all ``calls`` rows, pulling the route null share down toward the ~20%
the holdout expects. The ``benchmark`` split is evaluation data and is left byte-identical
to V9's, so V10 reuses V9's frozen benchmark and its freeze/run/score module unchanged and
adds only a training archive.

This is a row-subsampling change, not a question change. :func:`generate` walks the exact
same V6 category/RNG stream as V6/V8/V9 and advances ``seen`` on every task, so the
questions stay the frozen tasks; the only difference is that most ``missing`` rows are not
*emitted*. Every emitted row is a V9 row unchanged, so each target still reconstructs the
exact V6 answer (asserted in :mod:`veyra.curriculum_route`); nothing is fabricated.

The behavioural claim -- that a ~20% null share stops the over-abstention -- is a
hypothesis until a retrained adapter is scored against the same frozen holdout. No
training runs locally; this module only produces the rebalanced data and a test pins the
null share it yields.
"""

from collections import Counter
from math import ceil
from random import Random

from .behaviour_bench import _digest
from .curriculum import (
    _FAMILIES,
    MIX,
    SPLITS,
    _task,
)
from .curriculum_route import (
    MODEL,
    ROUTED,
    SYSTEM,
    _json,
    _target,
    resolve_calls,
    v6_answer,
)
from .curriculum_route import generate as _generate_v9

VERSION = 10

# Fraction of each family's ``missing`` rows to emit in the trained splits. The rest are
# still walked (so the question/RNG stream is byte-identical to V6/V8/V9) but not trained
# on. 0.3 lands the route null share near the ~20% the holdout composition expects; see
# ``tests/test_curriculum_v10.py`` for the measured value.
MISSING_KEEP = 0.3

# The rebalance is a *training*-distribution fix, so it applies only to the splits the model
# learns from. The ``benchmark`` split is evaluation data and stays byte-identical to V9's,
# so V10 reuses V9's frozen benchmark and its whole freeze/run/score bench module unchanged.
_REBALANCED_SPLITS = ('train', 'validation')

__all__ = ['MISSING_KEEP', 'MODEL', 'ROUTED', 'VERSION', 'describe', 'generate',
           'resolve_calls', 'v6_answer']


def _keep(split: str, category: str, j: int, size: int) -> bool:
    """Whether to emit row ``j`` of ``size`` (down-samples ``missing`` in trained splits)."""
    if category != 'missing' or split not in _REBALANCED_SPLITS:
        return True
    return j < ceil(MISSING_KEEP * size)


def generate(split: str, seen: set[str]) -> list[dict]:
    """V10 rows: V9's routed/audit rows with the ``missing`` category down-sampled.

    Mirrors :func:`veyra.curriculum_route.generate` exactly -- same family order, same
    ``Random('veyra-6/...')`` stream, same ``seen`` advance on every task -- and differs
    only in gating the ``missing`` rows through :func:`_keep`, so the emitted rows are a
    strict subset of V9's and the questions remain the frozen V6 tasks. A non-rebalanced
    split (the evaluation ``benchmark``) is delegated to V9 so it stays byte-identical.
    """
    if split not in _REBALANCED_SPLITS:
        return _generate_v9(split, seen)
    start, count, per_family = SPLITS[split]
    rows = []
    for number, family in enumerate(_FAMILIES[start:start + count]):
        rng = Random(f'veyra-6/{family.name}')  # Same stream as V6/V9: identical questions.
        for category, quota in MIX.items():
            size = quota * per_family // 100
            for j in range(size):
                index = (number * size + j) % quota
                if category == 'arithmetic' and per_family == 20:
                    index = (index * 7) % quota
                for _ in range(64):
                    question, answer = _task(family, category, index, rng)
                    key = _digest(question)
                    if key not in seen:
                        break
                else:
                    raise ValueError('Cannot generate a unique curriculum task.')
                seen.add(key)
                if category not in MODEL or not _keep(split, category, j, size):
                    continue
                target = _target(category, question, answer)
                rows.append({'family': family.name, 'category': category, 'messages': [
                    {'role': 'system', 'content': SYSTEM[category]},
                    {'role': 'user', 'content': _json(question)},
                    {'role': 'assistant', 'content': _json(target)},
                ]})
    Random('veyra-10/' + split).shuffle(rows)
    return rows


def describe(rows):
    return {'version': VERSION, 'rows': len(rows),
            'families': sorted({r['family'] for r in rows}),
            'categories': dict(sorted(Counter(r['category'] for r in rows).items()))}
