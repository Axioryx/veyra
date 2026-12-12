import json

import pytest

from veyra.branch_corpus import _assembly_key, _example, _grounded_rows, _partition


def _row(family='weighted-product', digest='a' * 64, *, wrong_citation=False):
    shift = 2 if family == 'exact-grade' else 3
    assembly = f'@101: shr eax,0x{shift}\n@104: cmp eax,0x4\n@106: jbe @10c\n@108: ret'
    predictions = [
        {'input': 54, 'operand': 6, 'taken': False, 'outcome': 'no_write'},
        {'input': 32, 'operand': 4, 'taken': True, 'outcome': 'write'},
    ]
    return _example(family, digest, 'o0', 'branch-01', assembly, predictions,
                    ('@104', '@108' if wrong_citation else '@106', 'jbe'))


def test_corpus_partitions_entire_families_and_deduplicates_input_pairs():
    train, dev = _row(), _row('exact-grade', 'b' * 64)
    assert _partition({'train': [train], 'validation': [dev]}, set(), set(), set()) == {
        'train': {'rows': 1, 'families': ['weighted-product']},
        'validation': {'rows': 1, 'families': ['exact-grade']},
    }
    with pytest.raises(ValueError, match='family crosses'):
        _partition({'train': [train], 'validation': [dev, train]}, set(), set(), set())
    with pytest.raises(ValueError, match='Duplicate branch-training example'):
        _partition({'train': [train, train], 'validation': [dev]}, set(), set(), set())


@pytest.mark.parametrize(('families', 'binaries'), [({'weighted-product'}, set()),
                                                    (set(), {'a' * 64})])
def test_corpus_rejects_holdout_family_or_binary(families, binaries):
    rows = {'train': [_row()], 'validation': [_row('exact-grade', 'b' * 64)]}
    with pytest.raises(ValueError, match='overlaps the frozen holdout'):
        _partition(rows, families, binaries, set())


def test_corpus_cannot_label_the_wrong_instruction_as_the_jump():
    rows = {'train': [_row(wrong_citation=True)], 'validation': [_row('exact-grade', 'b' * 64)]}
    with pytest.raises(ValueError, match='adjacent CMP and jump'):
        _partition(rows, set(), set(), set())


def test_corpus_rejects_relocated_holdout_code():
    rows = {'train': [_row()], 'validation': [_row('exact-grade', 'b' * 64)]}
    relocated = '@901: shr eax,0x3\n@904: cmp eax,0x4\n@906: jbe @90c\n@908: ret'
    with pytest.raises(ValueError, match='disassembly overlaps the frozen holdout'):
        _partition(rows, set(), set(), {_assembly_key(relocated)})


def _triplet(family, digest):
    register = 'eax' if family == 'weighted-product' else 'ecx'
    evidence = (
        '@100 <process_input>:\n@100: call @110 <transform_input>\n\n'
        f'@110 <transform_input>:\n@110: mov {register},ecx\n@112: ret\n\n'
        f'@120 <should_report>:\n@120: cmp {register},0x4\n@122: jbe @12a'
    )
    observed = [{'input': value, 'helper_return': operand, 'operand': operand,
                 'taken': taken, 'outcome': outcome}
                for value, operand, taken, outcome in ((54, 6, False, 'no_write'),
                                                       (32, 4, True, 'write'))]
    citation = ('@120', '@122', 'jbe')
    full = _example(family, digest, 'o0', 'branch-01', evidence, observed, citation)
    return [full, *_grounded_rows(family, digest, 'o0', 1, evidence, observed, citation)]


def test_different_helpers_cannot_share_a_masked_listing_across_splits():
    train, val = _triplet('weighted-product', 'a' * 64), _triplet('exact-grade', 'b' * 64)
    for row in val:
        row.messages[1].content = row.messages[1].content.replace('cmp ecx', 'cmp eax')
    with pytest.raises(ValueError, match=r'weighted-product \(train\) and exact-grade \(validation\)'):
        _partition({'train': train, 'validation': val}, set(), set(), set(), grounded=True)


def test_grounded_variants_hide_only_the_helper_and_keep_visible_citations():
    train, val = _triplet('weighted-product', 'a' * 64), _triplet('exact-grade', 'b' * 64)
    assert _partition({'train': train, 'validation': val}, set(), set(), set(),
                      grounded=True)['train']['rows'] == 3
    masked_task = json.loads(train[1].messages[1].content)
    masked_answer = json.loads(train[1].messages[2].content)
    assert '<transform_input>: [function body unavailable]' in masked_task['disassembly']
    assert '@110: mov' not in masked_task['disassembly']
    assert masked_answer['jump_address'] == '@122'
    assert masked_answer['predictions'][0] == {
        'input': 54, 'operand': None, 'taken': None, 'outcome': 'abstain',
    }
    wrong = json.loads(train[2].messages[2].content)
    wrong['predictions'][0]['helper_return'] = 4
    train[2].messages[2].content = json.dumps(wrong)
    with pytest.raises(ValueError, match='Intermediate values disagree'):
        _partition({'train': train, 'validation': val}, set(), set(), set(), grounded=True)
