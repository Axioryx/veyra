import asyncio
import json

import httpx
import pytest
from typer.testing import CliRunner

from veyra.cli import app
from veyra.cross_function_bench import run_cross_function
from veyra.llm import ModelConfig
from veyra.objdump_program import trace_function_returns

_LISTING = '''10 <first>:
 10: mov eax,ecx
 12: neg eax
 14: ret

20 <left>:
 20: lea eax,[rcx+0x7]
 23: ret

30 <right>:
 30: lea eax,[rcx-0x1]
 33: ret

40 <mix>:
 40: push rbx
 41: mov ebx,0x77
 46: call 10 <first>
 4b: pop rbx
 4c: ret

50 <entry>:
 50: push rsi
 51: push rbx
 52: mov ebx,ecx
 54: call 40 <mix>
 59: mov esi,eax
 5b: test al,0x1
 5d: mov ecx,eax
 5f: je 68 <entry+0x18>
 61: call 20 <left>
 66: jmp 6d <entry+0x1d>
 68: call 30 <right>
 6d: add eax,ebx
 6f: sub eax,esi
 71: pop rbx
 72: pop rsi
 73: ret'''
_MISSING = _LISTING[:_LISTING.index('20 <left>:')] + _LISTING[_LISTING.index('30 <right>:'):]


def test_nested_calls_restore_saved_values_and_use_the_low_byte():
    odd, even = trace_function_returns(_LISTING, [3, 256])
    assert [odd['result'], even['result']] == [10, 255]
    for path, route, arg, taken in ((odd, 'left', -3, False), (even, 'right', -256, True)):
        events = path['events']
        branch, = [event for event in events if event['kind'] == 'branch']
        assert branch['taken'] is taken
        assert branch['successor'] == ('@68' if taken else '@61')
        calls = [(e['function'], e['ecx']) for e in events if e['kind'] == 'call']
        assert calls == [('mix', -arg), ('first', -arg), (route, arg)]
        first, mix, last = [event for event in events if event['kind'] == 'return']
        assert first['eax'] == mix['eax'] == arg
        assert first['saved'] == {'ebx': 119}
        assert last['saved'] == {'ebx': -arg, 'esi': arg}


def test_missing_callee_stops_only_the_path_that_needs_it():
    odd, even = trace_function_returns(_MISSING, [3, 256])
    assert odd['result'] is None and odd['stop'] == '@61'
    assert odd['events'][-2]['function'] == 'left'
    assert odd['events'][-2]['ecx'] == -3
    assert 'unavailable' in odd['events'][-1]['detail']
    assert even['result'] == 255 and even['stop'] == '@73'


@pytest.mark.parametrize(('instruction', 'reason'), [
    ('call rax', 'indirect'), ('jmp 61', 'budget'), ('test al,0x100', 'outside'),
    ('sub rsp,0x8', 'stack state'), ('pop rbx', 'outside'), ('bswap eax', 'outside'),
])
def test_invalid_paths_do_not_invent_results(instruction, reason):
    listing = _LISTING.replace('call 20 <left>', instruction)
    path, = trace_function_returns(listing, [3])
    assert path['result'] is None
    assert reason in path['events'][-1]['detail']


def test_assistance_supplies_intermediates_but_not_final_or_hidden_returns(tmp_path):
    prompts = tmp_path / 'prompts.json'
    prompts.write_text(json.dumps({
        'challenge': 'a' * 64, 'instructions': 'Trace entry.',
        'tasks': [{'id': str(i), 'disassembly': text, 'inputs': [3, 256]}
                  for i, text in enumerate((_LISTING, _MISSING))],
    }), encoding='utf-8')
    report = tmp_path / 'evidence.json'
    result = CliRunner().invoke(app, ['benchmark', 'cross-function', 'evidence',
                                      str(prompts), str(report)])
    assert result.exit_code == 0, result.output
    tasks = json.loads(report.read_text())['tasks']
    assert [[row['result'] for row in t['paths']] for t in tasks] == [[10, 255], [None, 255]]

    requests = []

    def respond(request):
        _, user = json.loads(request.content)['messages']
        card = json.loads(user['content'])
        assert not {'disassembly', 'result', 'inputs', 'events', 'id'} & card.keys()
        requests.append(card)
        guess = {'first': card['input'], 'route': None, 'routed': None, 'result': None}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps(guess),
        }}]})

    answers = asyncio.run(run_cross_function(prompts, ModelConfig(provider='openai'),
                                             httpx.MockTransport(respond), evidence_assist=True))
    odd, even, blocked, control = requests
    assert control == even
    assert '255' not in json.dumps(even)
    assert even['entry_after_calls'] == ['add eax,ebx: EAX = -257 + 256',
                                         'sub eax,esi: EAX = -1 - (-256)']
    assert even['returns_by_function'] == {'first': [-256], 'mix': [-256], 'right': [-257]}
    assert 'blocked' not in even
    assert 'unavailable' in blocked['blocked']
    assert blocked['returns_by_function'] == {'first': [-3], 'mix': [-3], 'left': [None]}
    assert not blocked['entry_after_calls']
    assert odd['returns_by_function']['left'] == [4]
    assert odd['entry_after_calls'][-1] == 'sub eax,esi: EAX = 7 - (-3)'
    assert answers['mode'] == 'evidence-isolated'
    for task in answers['answers']:
        assert [row['first'] for row in task['predictions']] == [3, 256]
        assert all(row['result'] is None for row in task['predictions'])


def test_nested_dispatch_keeps_inner_and_outer_returns_distinct(tmp_path):
    listing = '''10 <first>:
 10: lea eax,[rcx-0x4]
 13: ret

20 <right>:
 20: mov eax,0xa
 25: sub eax,ecx
 27: ret

30 <mix>:
 30: call 10 <first>
 35: lea ecx,[rax+0x1]
 38: call 20 <right>
 3d: add eax,0x2
 40: ret

50 <entry>:
 50: push rbx
 51: mov ebx,ecx
 53: call 30 <mix>
 58: sub eax,ebx
 5a: pop rbx
 5b: ret'''
    prompts = tmp_path / 'prompts.json'
    prompts.write_text(json.dumps({
        'challenge': 'a' * 64, 'instructions': 'Trace entry.',
        'tasks': [
            {'id': 'nested', 'disassembly': listing, 'inputs': [9, 6]},
            {'id': 'blocked', 'inputs': [9, 6],
             'disassembly': listing[:listing.index('20 <right>:')] + listing[listing.index('30 <mix>:'):]},
        ],
    }), encoding='utf-8')

    requests = []

    def respond(request):
        requests.append(json.loads(json.loads(request.content)['messages'][1]['content']))
        guess = {'first': 5, 'route': 'right', 'routed': 6, 'result': 6}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps(guess),
        }}]})

    answers = asyncio.run(run_cross_function(prompts, ModelConfig(provider='openai'),
                                             httpx.MockTransport(respond), evidence_assist=True))
    a, b, blocked, _ = requests
    assert a['returns_by_function'] == {'first': [5], 'right': [4], 'mix': [6]}
    assert a['entry_after_calls'] == ['sub eax,ebx: EAX = 6 - 9']
    assert b['entry_after_calls'] == ['sub eax,ebx: EAX = 9 - 6']
    assert blocked['returns_by_function'] == {'first': [5], 'right': [None], 'mix': [None]}
    assert not blocked['entry_after_calls']
    assert '-3' not in json.dumps(a)
    # Bad model answers must remain bad, not be patched using the verifier.
    assert answers['answers'][0]['predictions'][0]['result'] == 6
