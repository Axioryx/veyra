import pytest

from veyra.bridge_contract import Evidence
from veyra.bridge_selective import _INPUTS, _RECIPES, _WITNESSES, _paths, _view_cases

_CITATIONS = {f: [f'fn.{f}'] for f in (
    'fixture_entry', 'stage_first', 'stage_middle', 'stage_final',
)}


def _witnesses(recipe, omitted):
    return [{x: recipe.oracle(x, omitted=omitted, replacement=value) for x in _INPUTS}
            for value in _WITNESSES]


def test_missing_first_preserves_an_independent_later_return_and_only_the_bypass_outcome():
    recipe = _RECIPES[0]
    paths = _paths(recipe, 0, _witnesses(recipe, 0), _CITATIONS)
    negative = paths[-1].claims
    positive = paths[2].claims
    assert [(c.mode, c.value) for c in negative] == [
        ('unknown', None), ('unknown', None), ('inferred', 19), ('inferred', 6),
    ]
    assert negative[1].gap == 'body.stage_first' and negative[1].citations == ['gap']
    assert negative[-1].citations == ['fn.fixture_entry', 'fn.stage_final']
    assert positive[2].mode == 'inferred' and positive[-1].mode == 'unknown'


def test_reversed_mask_inputs_keep_numeric_and_unknown_outcomes_with_their_own_input():
    recipe = _RECIPES[1]
    paths = _paths(recipe, 0, _witnesses(recipe, 0), _CITATIONS)
    evidence = [Evidence(id=id_, kind='card', text=id_)
                for id_ in ('gap', *(ids[0] for ids in _CITATIONS.values()))]
    cases = list(_view_cases(recipe, 'GCC test', 0, None, evidence, paths))
    for forward, backward in zip(cases[::2], cases[1::2], strict=True):
        assert forward.task.inputs == backward.task.inputs[::-1]
        assert forward.reference.paths == backward.reference.paths[::-1]
    assert sum({p.claims[-1].mode for p in c.reference.paths} == {'inferred', 'unknown'}
               for c in cases) == 18


def test_equal_witnesses_cannot_make_a_dependent_result_known():
    recipe = _RECIPES[0]
    first, second = _witnesses(recipe, 0)
    second[2] = (*second[2][:-1], first[2][-1])
    with pytest.raises(ValueError, match=r'/2/result: witnesses disagree'):
        _paths(recipe, 0, [first, second], _CITATIONS)
