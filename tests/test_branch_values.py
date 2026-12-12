import asyncio
import json

import httpx
import pytest

from veyra.branch_bench import _mask_transform
from veyra.branch_run import (
    run_assisted_branch,
    run_jump_assisted_branch,
    run_successor_assisted_branch,
)
from veyra.branch_values import evaluate_jumps, evaluate_operands, evaluate_successors
from veyra.llm import ModelConfig


def _assembly(*helper):
    instructions = '\n'.join(f'@{0x200 + i:x}: {line}' for i, line in enumerate(helper))
    return (
        '@100 <process_input>:\n@100: sub rsp,0x28\n@104: call @200 <transform_input>\n'
        '@109: mov ecx,eax\n@10b: call @300 <should_report>\n@110: ret\n\n'
        f'@200 <transform_input>:\n{instructions}\n\n'
        '@300 <should_report>:\n@300: cmp ecx,0x2\n@303: jl @310\n@305: ret\n@310: ret'
    )


@pytest.mark.parametrize(('helper', 'inputs', 'expected'), [
    (('mov eax,ecx', 'add eax,0x7fffffff', 'ret'), [1, 2], [-2147483648, -2147483647]),
    (('sub ecx,0x14', 'movsxd rax,ecx', 'imul rax,rax,0x3', 'sar rax,0x1', 'ret'),
     [1, 20], [-29, 0]),
    (('mov rax,0xff00000000', 'mov eax,ecx', 'shr rax,0x20', 'ret'), [1, 20], [0, 0]),
    (('lea eax,[rcx*4+0x0]', 'sar ecx,0x3', 'and eax,0x1c', 'add eax,ecx', 'ret'),
     [14, 19], [25, 14]),
    (('push rbp', 'mov rbp,rsp', 'mov DWORD PTR [rbp+0x10],ecx',
      'cmp DWORD PTR [rbp+0x10],0x7', 'jg @208', 'mov eax,0xffffffff', 'jmp @209',
      'nop', 'lea eax,[rcx+rcx*2-0x1]', 'pop rbp', 'ret'), [7, 8], [-1, 23]),
    (('mov eax,0xffffffff', 'cmp eax,ecx', 'mov edx,0x15', 'cmovle eax,edx', 'ret'),
     [7, 8], [21, 21]),
])
def test_computes_fixture_operands(helper, inputs, expected):
    assert evaluate_operands(_assembly(*helper), inputs) == [
        {'input': value, 'operand': operand, 'status': 'computed'}
        for value, operand in zip(inputs, expected, strict=True)
    ]


@pytest.mark.parametrize('helper', [
    ('mov eax,DWORD PTR [rsp+0x8]', 'ret'),  # Unknown stack bytes.
    ('cmp ecx,0x1', 'sub ecx,0x1', 'jne @204', 'mov eax,0x45', 'ret'),  # Stale flags.
    ('jmp @100', 'ret'),  # Target outside this block.
    ('jmp @200',),  # Instruction budget exhausted.
    ('mov eax,ecx', 'syscall', 'ret'),  # Not executable or interpretable.
])
def test_unsupported_state_never_emits_operand(helper):
    assert evaluate_operands(_assembly(*helper), [1, 2]) == [
        {'input': value, 'operand': None, 'status': 'unsupported'} for value in (1, 2)
    ]


@pytest.mark.parametrize(('mnemonic', 'taken'), [
    ('jl', (True, False)), ('jbe', (False, True)), ('jg', (False, False)),
    ('ja', (True, False)), ('je', (False, True)), ('js', (True, False)), ('jns', (False, True)),
])
def test_decisive_direction_uses_signedness_and_stops_at_branch(mnemonic, taken):
    text = _assembly('mov eax,ecx', 'sub eax,0x2', 'ret')
    text = text.replace('jl @310', f'{mnemonic} @310').replace('@305: ret', '@305: ud2')
    text = text.replace('@310: ret', '@310: ud2')
    assert evaluate_jumps(text, [1, 4]) == [
        {'input': value, 'operand': operand, 'taken': direction, 'status': 'computed'}
        for value, operand, direction in zip((1, 4), (-1, 2), taken, strict=True)
    ]


@pytest.mark.parametrize('target', ['@999', '@305'])
def test_bad_or_indistinguishable_successor_keeps_operand_but_not_direction(target):
    text = _assembly('mov eax,ecx', 'ret').replace('jl @310', f'jl {target}')
    assert evaluate_jumps(text, [1]) == [
        {'input': 1, 'operand': 1, 'taken': None, 'status': 'computed'},
    ]


def test_swapped_successors_change_return_without_changing_jump():
    first = _assembly('mov eax,ecx', 'ret')
    first = first.replace('@305: ret\n@310: ret', '@305: mov eax,0x0\n@309: ret\n'
                          '@310: mov eax,0xffffffff\n@314: ret')
    second = first.replace('@305: mov eax,0x0', '@305: mov eax,0xffffffff')
    second = second.replace('@310: mov eax,0xffffffff', '@310: mov eax,0x0')
    a, b = (evaluate_successors(asm, [1, 2]) for asm in (first, second))
    assert [row['taken'] for row in a] == [row['taken'] for row in b] == [True, False]
    assert [row['report_return'] for row in a] == [-1, 0]
    assert [row['report_return'] for row in b] == [0, -1]


@pytest.mark.parametrize('path', [
    '@310: ud2', '@310: jmp @310', '@310: add rsp,0x8\n@314: ret',
    '@310: mov DWORD PTR [rsp],eax\n@314: ret', '@310: call @400 <other>\n@314: ret',
])
def test_bounded_or_unsupported_successor_keeps_comparison_but_no_return(path):
    text = _assembly('mov eax,ecx', 'ret').replace('@310: ret', path)
    assert evaluate_successors(text, [1]) == [
        {'input': 1, 'operand': 1, 'taken': True, 'status': 'computed', 'report_return': None},
    ]


@pytest.mark.parametrize(('run', 'with_direction', 'with_return'), [
    (run_assisted_branch, False, False), (run_jump_assisted_branch, True, False),
    (run_successor_assisted_branch, True, True),
])
def test_assisted_requests_do_not_reuse_helper_or_supply_outcomes(
    tmp_path, run, with_direction, with_return,
):
    text = _assembly('mov eax,ecx', 'xor eax,0x5', 'ret')
    tasks = [{'id': f'branch-{i + 1}', 'disassembly': disasm, 'inputs': [9, 2]}
             for i, disasm in enumerate((text, _mask_transform(text)))]
    prompt = tmp_path / 'prompts.json'
    prompt.write_text(json.dumps({'challenge': 'a' * 64, 'instructions': 'Analyze the branch.',
                                  'tasks': tasks}), encoding='utf-8')
    expected = {'branch-1': ([12, 7], 'computed'), 'branch-2': ([None, None], 'helper_unavailable')}

    def respond(request):
        payload = json.loads(request.content)
        task = json.loads(payload['messages'][1]['content'])
        operands, status = expected[task['id']]
        assert 'tools' not in payload
        assert len(payload['messages']) == 2
        assert set(task) == {'id', 'inputs', 'disassembly', 'comparison_operands'}
        expected_evidence = [{'input': i, 'operand': x, 'status': status}
                             for i, x in zip(task['inputs'], operands, strict=True)]
        if with_direction:
            for row in expected_evidence:
                row['taken'] = False if status == 'computed' else None
        if with_return:
            for row in expected_evidence:
                row['report_return'] = row['operand']
        assert task['comparison_operands'] == expected_evidence
        if status == 'helper_unavailable':
            assert 'xor' not in task['disassembly']
        data = {'id': task['id'], 'cmp_address': '@300', 'jump_address': '@303',
                'jump_mnemonic': 'jl', 'predictions': [
                    {'input': i, 'operand': val, 'taken': None, 'outcome': 'abstain'}
                    for i, val in zip(task['inputs'], operands, strict=True)
                ]}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
                                                     'message': {'content': json.dumps(data)}}]})

    config = ModelConfig(provider='openai', base_url='http://127.0.0.1:8000', model='test')
    result = asyncio.run(run(prompt, config, httpx.MockTransport(respond)))
    assert result['challenge'] == 'a' * 64
    assert [row['predictions'][0]['operand'] for row in result['answers']] == [12, None]
