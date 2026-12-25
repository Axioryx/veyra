from copy import deepcopy

import pytest

from veyra.behaviour_lab import _native_tools, _path_tool
from veyra.hybrid_bench import Exclusions
from veyra.hybrid_corpus import _audit, _verify_build
from veyra.hybrid_cross import _families, _samples, capture_cross_split, cross_examples
from veyra.hybrid_lab import capture_hybrid
from veyra.state_controls import _operands
from veyra.transition_corpus import _verify_step


def test_audit_labels_first_wrong_checkpoint_without_mutating_reference():
    reference = [4, -7, 28]
    bad, label = _audit(reference, 1)
    assert reference == [4, -7, 28]
    assert bad[:1] + bad[2:] == [4, 28]
    assert bad[1] != reference[1]
    assert label == {'first_error': 2, 'correct_value': -7}
    assert _audit(reference, 4) == (reference, {'first_error': None, 'correct_value': None})


def test_rejects_native_holdout_listing_relocated_under_another_family():
    original = {'family': 'held', 'binary_sha256': 'a', 'runs': [],
                'disassembly': 'caller\n\n@12 <helper>:\n@12: sub eax,0x2\n\nreport'}
    blocked = Exclusions()
    blocked.exclude([original])
    copy = {**original, 'family': 'training', 'binary_sha256': 'b',
            'disassembly': original['disassembly'].replace('@12', '@53')}
    with pytest.raises(ValueError, match='reused.*listing'):
        blocked.check_split([copy])


def test_scaled_lea_reads_both_registers_and_wraps_to_signed_dword():
    listing = ('caller\n\n@10 <transform_input>:\n@10: mov eax,0x7fffffff\n'
               '@15: lea eax,[rax+rcx*4-0x1]\n@19: ret\n\nreport')
    _, instruction, before = list(_operands(listing, 2, {'@10': 2**31 - 1, '@15': 0}))[1]
    _verify_step(instruction, before, -2147483642)
    with pytest.raises(ValueError, match='disagrees with its source operands'):
        _verify_step(instruction, before, -2147483643)


@pytest.mark.parametrize('split', ['train', 'validation', 'benchmark'])
def test_every_call_recipe_provides_distinct_inputs_for_both_branches(split):
    for name, recipe, params, _, pairs in _families(split):
        samples = list(_samples(recipe, params, pairs))
        assert len({x for x, _ in samples}) == 2 * pairs, name
        for i in range(0, len(samples), 2):
            assert {path[2] for _, path in samples[i:i + 2]} == {'left', 'right'}, name


@pytest.fixture
def windows_tools():
    gdb = _path_tool('gdb.exe')
    if gdb is None:
        pytest.skip('Requires Windows x64 MinGW and GDB')
    try:
        return (*_native_tools(), gdb)
    except ValueError as exc:
        pytest.skip(str(exc))


def test_batch_captures_both_branch_outcomes_and_rejects_corrupt_labels(windows_tools, tmp_path):
    for variant, build in zip(('o0', 'o2'), capture_hybrid(49, windows_tools, tmp_path), strict=True):
        _verify_build(build, 49, variant)
        runs = build['runs']
        assert len(runs) == len({run['input'] for run in runs}) == 48
        assert {run['outcome'] for run in runs} == {'write', 'no_write'}
        tampered = deepcopy(build)
        run = tampered['runs'][0]
        run['taken'] = not run['taken']
        with pytest.raises(ValueError, match='independent reference'):
            _verify_build(tampered, 49, variant)


def test_cross_regenerates_independent_labels(windows_tools):
    capture = capture_cross_split('benchmark')
    case = capture['cases'][0]
    next(cross_examples(capture, 'benchmark'))
    case['observations'][0]['routed'] += 1
    with pytest.raises(ValueError, match='disagree with the reference'):
        next(cross_examples(capture, 'benchmark'))
