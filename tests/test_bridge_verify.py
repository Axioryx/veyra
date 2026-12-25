import sys

import pytest
from pydantic import ValidationError

from veyra.behaviour_lab import _path_tool
from veyra.bridge_contract import Answer, Case, Claim
from veyra.bridge_reconstruct import compare_reconstruction
from veyra.bridge_suite import check_split_leakage
from veyra.bridge_verify import score_case


@pytest.fixture
def case():
    task = {'id': 'native-1', 'track': 'cross-function', 'architecture': 'x86-64',
            'inputs': [-3, 2], 'disassembly': '@10: mov eax,ecx\n@12: call @30\n@17: add eax,0x2',
            'evidence': [{'id': f'i{a}', 'kind': 'instruction', 'address': f'@{a}', 'text': text}
                         for a, text in [('10', 'mov eax,ecx'), ('12', 'call @30'),
                                         ('17', 'add eax,0x2')]],
            'slots': [{'id': k, 'kind': kind} for k, kind in (
                ('first', 'register'), ('route', 'helper'), ('second', 'helper_return'),
                ('result', 'outcome'))],
            'symbols': {'helpers': ['helper_a', 'helper_b']}}
    def path(x):
        return {'input': x, 'claims': [
            {'slot': slot, 'value': value, 'mode': 'inferred', 'citations': [address],
             'symbols': ['helper_a'] if slot == 'route' else []}
            for slot, value, address in [
                ('first', x, 'i10'), ('route', 'helper_a', 'i12'),
                ('second', x, 'i12'), ('result', x + 2, 'i17')]]}
    return Case.model_validate({'family': 'native', 'task': task,
                                'reference': {'paths': [path(x) for x in task['inputs']]}})


def test_full_path_and_correct_outcome_with_wrong_reasoning(case):
    assert score_case(case, case.reference)['exact']
    bad = case.reference.model_copy(deep=True)
    bad.paths[0].claims[0].value = 7
    score = score_case(case, bad)
    assert not score['exact'] and score['partial']['slots_exact'] == 7
    assert score['failure_categories'] == {'register_state_loss': 1,
                                           'correct_outcome_wrong_reasoning': 1}
    assert score['mismatches'][0]['expected'] == -3


def test_wrong_helper_and_invented_api_fail_even_with_equal_values(case):
    bad = case.reference.model_copy(deep=True)
    claim = bad.paths[0].claims[1]
    claim.value, claim.symbols = 'helper_b', ['helper_b', 'InventedApi']
    score = score_case(case, bad)
    assert score['partial']['outcome_paths_correct'] == 2
    for reason in ('wrong_helper_selection', 'invented_symbol', 'correct_outcome_wrong_reasoning'):
        assert score['failure_categories'][reason] == 1


@pytest.mark.parametrize('cut,remaining', [(0, 0), (2, 4)])
def test_missing_helper_preserves_exactly_known_prefix(case, cut, remaining):
    case.task.withheld = {'missing': 'Required body intentionally withheld.'}
    for path in case.reference.paths:
        for claim in path.claims[cut:]:
            claim.mode, claim.value, claim.gap, claim.symbols = 'unknown', None, 'missing', []
    good = score_case(case, case.reference)
    assert good['exact'] and good['partial'].get('known_partial_preserved', 0) == remaining
    changed = case.reference.model_copy(deep=True)
    target = changed.paths[0].claims[cut]
    target.value, target.mode = 0, 'inferred'
    bad = score_case(case, changed)
    assert bad['failure_categories']['missing_evidence_overclaiming'] == 1
    if cut:
        changed.paths[0].claims[0].mode = 'unknown'
        changed.paths[0].claims[0].value = None
        assert score_case(case, changed)['failure_categories']['failure_to_preserve_known_partial_results'] == 1


def test_citations_must_exist_be_visible_and_justify_the_claim(case):
    changed = case.reference.model_copy(deep=True)
    changed.paths[0].claims[0].citations = ['i17', '@dead']
    score = score_case(case, changed)
    assert score['citation_errors'][0]['reason'] == 'Citation not in evidence.'
    changed.paths[0].claims[0].citations = ['i17']
    assert not score_case(case, changed)['exact']
    hidden = score_case(case, case.reference, visible_evidence={'i10', 'i12'})
    assert not hidden['exact'] and len(hidden['citation_errors']) == 2
    case.task.evidence[0].address = '@ffff'
    with pytest.raises(ValueError, match='not in the supplied listing'):
        score_case(case, case.reference)


def test_audit_fails_on_falsely_accepted_trace(case):
    case.task.slots[0].kind = 'trace_audit'
    case.task.slots[0].id = 'first_error'
    for path in case.reference.paths:
        path.claims[0].slot = 'first_error'
        path.claims[0].value = 1
    answer = case.reference.model_copy(deep=True)
    claim = answer.paths[0].claims[0]
    claim.value = None
    assert score_case(case, answer)['failure_categories']['trace_audit_false_acceptance'] == 1
    claim.mode = 'unknown'
    failures = score_case(case, answer)['failure_categories']
    assert 'trace_audit_false_acceptance' not in failures
    assert failures['trace_audit_error'] == 1


def test_reversed_requested_order_requires_corresponding_answer_order(case):
    reversed_answer = Answer(paths=case.reference.paths[::-1])
    assert score_case(case, reversed_answer)['failure_categories']['output_format_failure'] == 1
    case.task.inputs.reverse()
    case.reference = reversed_answer
    assert score_case(case, reversed_answer)['exact']


def test_strict_schema_rejects_untyped_values_and_unknown_fields():
    with pytest.raises(ValidationError):
        Claim.model_validate({'slot': 'a', 'mode': 'inferred', 'citations': [], 'value': {'a': 1}})
    with pytest.raises(ValidationError):
        Answer.model_validate({'version': 1, 'paths': [], 'unknown': True})


def test_leakage_rejects_family_relocations_compiler_variants_and_near_duplicate_sources(case):
    other = case.model_copy(deep=True)
    other.task.id, other.task.optimization = 'native-2', 'O2'
    with pytest.raises(ValueError, match='family crosses split'):
        check_split_leakage({'train': [case], 'holdout': [other]})
    other.family = 'other'
    with pytest.raises(ValueError, match='Compiled artifact crosses split'):
        check_split_leakage({'train': [case], 'holdout': [other]},
                            binaries={'train': {'native': ['digest']}, 'holdout': {'other': ['digest']}})
    with pytest.raises(ValueError, match='Duplicate normalised task'):
        check_split_leakage({'train': [case], 'holdout': [other]})
    other.task.inputs = [-4, 3]
    with pytest.raises(ValueError, match='Duplicate normalised instructions'):
        check_split_leakage({'train': [case], 'holdout': [other]})
    original = 'int f(int x) {' + ''.join(f' int unique{i} = x + {i};' for i in range(30)) + '}'
    with pytest.raises(ValueError, match='Near-duplicate source'):
        check_split_leakage({'train': [], 'holdout': []}, sources={
            'train': {'native': original}, 'holdout': {'other': original.replace('unique9', 'other9')},
        })


def test_noncompiling_and_untrusted_reconstruction_rejected_before_gcc(case):
    incomplete = 'uint32_t reconstruct(uint32_t x) { return x + ; }'
    external = 'uint32_t reconstruct(uint32_t x) { return system(x); }'
    for text in (incomplete, external):
        assert compare_reconstruction(case, text, 'result')['status'] == 'rejected_source'


@pytest.mark.skipif(sys.platform != 'win32' or not _path_tool('gcc.exe'), reason='Needs MinGW x64')
def test_native_differential_checks_each_input_not_only_aggregate(case):
    prefix = 'uint32_t reconstruct(uint32_t x) { return x + '
    assert compare_reconstruction(case, prefix + '2; }', 'result')['exact']
    result = compare_reconstruction(case, prefix + '1; }', 'result')
    assert result['status'] == 'compared' and not result['exact']
    assert [c['predicted_u32'] for c in result['cases']] == [2**32 - 2, 3]
