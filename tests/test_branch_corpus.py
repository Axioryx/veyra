import json

import pytest

from veyra.branch_corpus import _assembly_key, _example, _grounded_rows, _partition
from veyra.branch_trace import observed_steps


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


def test_register_trace_keeps_only_signed_destination_and_skips_untaken_path():
    lines = [
        '0000000140000100 <transform_input>:',
        '140000100: mov eax,ecx',
        '140000102: test eax,eax',
        '140000104: jne 140000109 <transform_input+0x9>',
        '140000106: mov eax,0x2',
        '140000109: imul rdx,rdx,0x10',
        '14000010d: ret',
    ]
    raw = (
        b'VEYRA_STEP 0 4294967295 9 111 33 44\r\n'
        b'VEYRA_STEP 2 4294967295 9 111 33 44\r\n'
        b'VEYRA_STEP 4 4294967295 9 111 33 44\r\n'
        b'VEYRA_STEP 9 4294967295 9 8589934592 33 44\r\n'
        b'VEYRA_RET 13 -1\r\n'
    )
    assert observed_steps(lines, raw) == [
        ('@100', -1), ('@102', None), ('@104', None), ('@109', 8589934592), ('@10d', -1),
    ]


def _execution_rows():
    evidence = (
        '@100 <process_input>:\n@100: call @110 <transform_input>\n\n'
        '@110 <transform_input>:\n@110: mov eax,ecx\n@112: ret\n\n'
        '@120 <should_report>:\n@120: cmp eax,0xa\n@122: jl @12a'
    )
    observations = [
        {'input': x, 'steps': [('@110', x), ('@112', x)], 'helper_return': x,
         'operand': x, 'taken': x < 10, 'report_return': int(x < 10),
         'outcome': 'write' if x < 10 else 'no_write'} for x in (9, 10)
    ]
    citation = ('@120', '@122', 'jl')
    args = ('weighted-product', 'a' * 64, 'o0')
    return [_example(*args, 'branch-01', evidence, observations, citation),
            *_grounded_rows(*args, 1, evidence, observations, citation)]


@pytest.mark.parametrize(('index', 'bad', 'error'), [
    (3, {'steps': [['@112', 9]]}, 'trace path'),
    (3, {'steps': [['@110', 9]]}, 'Incomplete'),
    (3, {'steps': [['@110', 9], ['@112', 10]]}, 'Trace return'),
    (2, {'report_return': 0}, 'branch and file'),
    (2, {'taken': False}, 'branch and file'),
])
def test_execution_targets_reject_skipped_steps_and_inconsistent_chain(index, bad, error):
    rows = _execution_rows()
    _partition({'train': rows}, set(), set(), set(), grounded=True, execution=True)
    assert all('steps' not in row.messages[1].content for row in rows)
    assert 'should_report' not in rows[3].messages[1].content
    label = rows[index].messages[2]
    payload = json.loads(label.content)
    payload['predictions'][0].update(bad)
    label.content = json.dumps(payload)
    with pytest.raises(ValueError, match=error):
        _partition({'train': rows}, set(), set(), set(), grounded=True, execution=True)
