"""V10 is V9's route curriculum with the ``missing`` category down-sampled to pull the
route null (abstain) share from ~42% down toward the ~20% the blind holdout expects. These
tests pin that rebalance and prove it is a pure row-subsampling change: the questions stay
the frozen V6 tasks and every emitted target still reconstructs its exact V6 answer.
"""

import json
from collections import Counter

from veyra.curriculum_route import MODEL
from veyra.curriculum_route import generate as generate_v9
from veyra.curriculum_route_bench import freeze
from veyra.curriculum_v10 import ROUTED, VERSION, describe, v6_answer
from veyra.curriculum_v10 import generate as generate_v10
from veyra.curriculum_v10_archive import build_archive, validate_archive


def _route_null_share(rows):
    null = routed = 0
    for row in rows:
        if row['category'] not in ROUTED:
            continue
        route = json.loads(row['messages'][2]['content'])['route']
        for slot in ('first', 'second', 'caller'):
            if route[slot] is None:
                null += 1
            else:
                routed += 1
    return null, routed


def test_v10_route_null_share_is_rebalanced_in_the_trained_splits():
    """The whole point of V10: route abstain slots drop from V9's ~42% to ~20%."""
    for split in ('train', 'validation'):
        n9, r9 = _route_null_share(generate_v9(split, set()))
        n10, r10 = _route_null_share(generate_v10(split, set()))
        share9 = n9 / (n9 + r9)
        share10 = n10 / (n10 + r10)
        assert share9 > 0.40, (split, share9)  # V9 is the over-abstaining baseline.
        # HOLDOUT.md targets ~20% genuine-gap unknowns; land in a band around it.
        assert 0.15 <= share10 <= 0.24, (split, share10)
        assert share10 < share9


def test_v10_benchmark_split_is_byte_identical_to_v9():
    """The rebalance is training-only; the evaluation benchmark must not change."""
    assert generate_v10('benchmark', set()) == generate_v9('benchmark', set())


def test_v10_keeps_all_calls_and_audit_but_fewer_missing_than_v9():
    cats9 = Counter(r['category'] for r in generate_v9('train', set()))
    cats10 = Counter(r['category'] for r in generate_v10('train', set()))
    assert cats10['calls'] == cats9['calls']  # every commit-only example kept
    assert cats10['audit'] == cats9['audit']  # comprehension signal untouched
    assert 0 < cats10['missing'] < cats9['missing']  # down-sampled, not removed


def test_v10_questions_are_a_strict_subset_of_v9s_frozen_tasks():
    """V10 must not invent or alter any task -- only emit fewer of V9's rows."""
    for split in ('train', 'validation', 'benchmark'):
        q9 = Counter(r['messages'][1]['content'] for r in generate_v9(split, set()))
        v10 = generate_v10(split, set())
        q10 = Counter(r['messages'][1]['content'] for r in v10)
        assert set(q10) <= set(q9)
        assert len(set(q10)) == len(v10)  # no duplicate questions within V10 either


def test_v10_targets_reduce_to_v6_answers():
    """Every emitted V10 target still reconstructs the exact V6 label (nothing fabricated)."""
    for split in ('benchmark', 'validation'):
        v9 = {}
        for r in generate_v9(split, set()):
            v9[r['messages'][1]['content']] = (r['category'],
                                               json.loads(r['messages'][2]['content']))
        for row in generate_v10(split, set()):
            question = row['messages'][1]['content']
            assert question in v9 and v9[question][0] == row['category']
            target = json.loads(row['messages'][2]['content'])
            assert target == v9[question][1]  # emitted row is byte-identical to V9's
            resolved = v6_answer(row['category'], json.loads(question), target)
            # The resolved V6 answer must match what V9 already asserted for this task.
            assert resolved == v6_answer(row['category'], json.loads(question),
                                         v9[question][1])


def test_v10_archive_native_checked_reproducible_and_down_sampled(tmp_path):
    """Build/validate round-trips, is x86-checked, and carries the rebalanced row counts."""
    bench = tmp_path / 'v9bench'
    freeze(bench)  # V10 reuses V9's frozen benchmark unchanged.
    archive = tmp_path / 'v10.zip'
    manifest = build_archive(bench, archive)
    assert manifest == validate_archive(bench, archive)  # deterministic, native-checked
    assert manifest['version'] == 10
    assert manifest['routed'] == ['calls', 'missing']
    # Trained splits: all calls/audit kept, missing down-sampled to 30% -> 18 rows/family.
    assert manifest['train']['rows'] == 1800  # vs V9's 2500
    assert manifest['train']['categories'] == {'audit': 500, 'calls': 1000, 'missing': 300}
    assert manifest['validation']['rows'] == 180  # vs V9's 250
    val = set(manifest['validation']['families'])
    train = set(manifest['train']['families'])
    assert val.isdisjoint(train)  # family partition preserved


def test_v10_is_deterministic_and_self_describes():
    first = generate_v10('train', set())
    second = generate_v10('train', set())
    assert first == second
    meta = describe(first)
    assert meta['version'] == VERSION == 10
    assert set(meta['categories']) <= set(MODEL)
