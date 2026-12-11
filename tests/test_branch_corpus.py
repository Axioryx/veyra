import pytest

from veyra.branch_corpus import _assembly_key, _example, _partition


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
