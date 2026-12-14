import json
import shutil
from platform import machine

import pytest

from veyra.native_check import verify_examples

_NEEDS_GCC = pytest.mark.skipif(
    not shutil.which('gcc') or machine().lower() not in {'amd64', 'x86_64'},
    reason='native verification requires x86-64 GCC',
)
_MIN, _MAX = -2147483648, 2147483647
_BEFORE = {'eax': 2, 'ecx': 1, 'edx': 99}
_AUDIT = {'instructions': ['add eax,ecx', 'mov edx,eax', 'sub edx,0x8'], 'before': _BEFORE}
_CALL = {
    'input': 8,
    'first': ['lea eax,[rcx-0x9]'],
    'second': ['mov eax,ecx', 'imul eax,0x3'],
    'caller': ['xor eax,edx', 'add eax,ecx'],
}


def _row(category, prompt, label):
    return {
        'family': 'native-test',
        'category': category,
        'messages': [
            {'role': 'system', 'content': 'Evaluate the synthetic instructions.'},
            {'role': 'user', 'content': json.dumps(prompt)},
            {'role': 'assistant', 'content': json.dumps(label)},
        ],
    }


def _branch(jump, threshold, taken_writes):
    return {'jump': jump, 'threshold': threshold, 'taken_writes': taken_writes}


def _arithmetic_rows():
    return [
        _row('arithmetic', {'instruction': 'add eax,0x1', 'before': {'eax': _MAX}},
             {'value': _MIN}),
        _row('arithmetic', {'instruction': 'lea eax,[rcx-0x9]', 'before': {'ecx': _MIN}},
             {'value': 2147483639}),
        _row('arithmetic', {'instruction': 'lea edx,[rdx-0x80000000]', 'before': {'edx': -1}},
             {'value': _MAX}),
        _row('registers', {
            'instructions': [
                'sar eax,0x1', 'mov edx,eax', 'imul ecx,edx', 'or ecx,0x1', 'shl ecx,0x1f',
                'xor eax,edx', 'and edx,0x7', 'sub eax,ecx',
            ],
            'before': {'eax': -3, 'ecx': _MIN, 'edx': 0},
        }, {'values': [-2, -2, 0, 1, _MIN, 0, 6, _MIN]}),
    ]


def _branch_rows():
    rows = []
    for jump, results in {
        'jl': (True, False, False),
        'jle': (True, True, False),
        'jg': (False, False, True),
        'jge': (False, True, True),
        'je': (False, True, False),
        'jne': (True, False, True),
    }.items():
        for (operand, threshold), taken in zip(
            [(_MIN, _MAX), (_MIN, _MIN), (_MAX, _MIN)], results, strict=True
        ):
            for polarity in (False, True):
                rows.append(_row('branch', {
                    'operand': operand, 'branch': _branch(jump, threshold, polarity),
                }, {'taken': taken, 'write': taken is polarity}))
    rows.append(_row('sequence', {
        'instructions': ['mov ecx,0x1', 'sub eax,ecx'],
        'before': {'eax': _MIN, 'ecx': 0, 'edx': 0},
        'branch': _branch('jl', 0, False),
    }, {'values': [1, _MAX], 'taken': False, 'write': True}))
    return rows


def _call_rows():
    return [
        _row('calls', _CALL, {'returns': [-1, -3], 'result': 10}),
        _row('missing', {**_CALL, 'first': None}, {'returns': [None, None], 'result': None}),
        _row('missing', {**_CALL, 'second': None}, {'returns': [-1, None], 'result': None}),
    ]


def _audit_rows():
    return [
        _row('audit', {**_AUDIT, 'trace': [3, 3, -5]}, {'first_error': None, 'correct_value': None}),
        _row('audit', {**_AUDIT, 'trace': [3, 4, 7]}, {'first_error': 2, 'correct_value': 3}),
    ]


@_NEEDS_GCC
def test_native_labels_cover_each_category_in_one_batch():
    verify_examples([*_arithmetic_rows(), *_branch_rows(), *_call_rows(), *_audit_rows()])


@_NEEDS_GCC
@pytest.mark.parametrize(('category', 'prompt', 'label'), [
    ('branch', {'operand': -1, 'branch': _branch('jl', 0, False)}, {'taken': 1, 'write': False}),
    ('registers', _AUDIT, {'values': [2, 3, -5]}),
    ('audit', {**_AUDIT, 'trace': [3, 4, 7]}, {'first_error': 3, 'correct_value': -5}),
], ids=['int-for-bool', 'wrong-intermediate', 'wrong-audit-index'])
def test_rejects_corruption_even_with_other_fields_correct(category, prompt, label):
    with pytest.raises(ValueError, match=rf'row 2: {category} label disagrees'):
        verify_examples([
            _row('arithmetic', {'instruction': 'mov eax,0x1', 'before': {}}, {'value': 1}),
            _row(category, prompt, label),
        ])


@pytest.mark.parametrize(('instruction', 'before', 'message'), [
    ('sar eax,0x0', {'eax': 2}, 'hexadecimal immediate'),
    ('lea eax,[rax+0x80000000]', {'eax': 2}, 'hexadecimal immediate'),
    ('mov eax,ecx', {}, 'uninitialized register ecx'),
    ('mov eax,0x1\nret', {}, 'invalid x86 instruction'),
    ('add eax,0x1', {'eax': True}, 'signed int32'),
])
def test_rejects_invalid_instruction_prompts(instruction, before, message):
    with pytest.raises(ValueError, match=rf'row 1: .*{message}'):
        verify_examples([_row('arithmetic', {'instruction': instruction, 'before': before},
                              {'value': 1})])


def test_rejects_duplicate_json_keys_and_malformed_trace():
    row = _row('arithmetic', {'instruction': 'mov eax,0x1', 'before': {}}, {'value': 1})
    row['messages'][2]['content'] = '{"value": 2, "value": 1}'
    with pytest.raises(ValueError, match='duplicate JSON object key'):
        verify_examples([row])
    with pytest.raises(ValueError, match='one int32 per instruction'):
        verify_examples([_row('audit', {**_AUDIT, 'trace': [3, 3]},
                              {'first_error': None, 'correct_value': None})])
    with pytest.raises(ValueError, match='expected a signed int32'):
        verify_examples([_row('audit', {**_AUDIT, 'trace': [3, 3, True]},
                              {'first_error': 3, 'correct_value': -5})])
