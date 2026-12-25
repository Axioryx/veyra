import asyncio
import json

import httpx
import pytest

from veyra.bridge_contract import Answer, Case, Claim, Evidence, PathClaims, Slot, Task
from veyra.bridge_prefix import (
    close_call_witnesses,
    result_ambiguity_witnesses,
    verifier_close_source,
    verifier_contract,
    verifier_prefix,
)
from veyra.bridge_runner import run_bridge
from veyra.bridge_vulkan import run_vulkan
from veyra.llm import ModelConfig
from veyra.objdump_program import trace_contract_prefix

_ENTRY = '''@10 <fixture_entry>:
@10: push rbx
@11: mov rbx,rdx
@14: mov esi,ecx
@16: sar ecx,1
@18: mov DWORD PTR [rdx],ecx
@1a: call @50 <stub_open>
@1f: test eax,eax
@21: js @3b <fixture_entry+0x2b>
@22: mov edi,eax
@23: mov ecx,eax
@25: lea edx,[rsi-0x1]
@28: mov DWORD PTR [rbx+0x8],edx
@2b: call @60 <stub_take>
@30: mov ecx,edi
@32: call @70 <stub_close>
@35: jmp @40 <fixture_entry+0x30>
@3b: mov eax,0xffffffce
@40: pop rbx
@41: ret'''
_MIXED_ENTRY = _ENTRY.replace('@30: mov ecx,edi', '''@2e: mov DWORD PTR [rbx+0xc],eax
@2f: mov esi,eax
@30: mov ecx,edi''').replace('@35: jmp @40', '''@33: mov edx,0xffffffc4
@35: add eax,esi
@36: test esi,esi
@37: cmovs eax,edx
@39: jmp @40''')
_BODIES = {
    'stub_open': '''@50 <stub_open>:
@50: mov edx,0xfffffff7
@55: lea eax,[rcx+rcx*1+0x5]
@58: cmp ecx,0x10
@5b: cmovae eax,edx
@5e: ret''',
    'stub_take': '''@60 <stub_take>:
@60: imul ecx,edx
@63: lea eax,[rcx-0x3]
@66: ret''',
    'stub_close': '''@70 <stub_close>:
@70: mov eax,0x4
@74: ret''',
}
_LAYOUT = ('Windows x64 ABI. Signed input enters ECX, the output pointer enters RDX, '
           'and the signed return is EAX. The three stub functions are pure local stand-ins. '
           'stub_open receives the key; stub_take receives the opened handle and count; '
           'stub_close receives the same handle.')
_CFG = ModelConfig(provider='openai', base_url='http://127.0.0.1:18082', model='local')


def _task(missing, *, entry=_ENTRY, inputs=None):
    visible = {'fixture_entry': entry, **{n: b for n, b in _BODIES.items() if n != missing}}
    return Task(id='benign', track='cross-function', architecture='x86-64',
                inputs=inputs if inputs is not None else [2, -3], entry='fixture_entry',
                disassembly='\n\n'.join([*visible.values(), f'<{missing}>: [function body withheld]']),
                evidence=[Evidence(id=f'fn.{n}', kind='static', text=b) for n, b in visible.items()]
                + [Evidence(id='layout', kind='card', text=_LAYOUT)],
                slots=[Slot(id=s, kind=k) for s, k in (
                    ('open_key', 'api'), ('open_result', 'helper_return'), ('take_handle', 'api'),
                    ('take_count', 'api'), ('take_result', 'helper_return'), ('result', 'outcome'),
                )], withheld={f'body.{missing}': f'The body of {missing} is not supplied.'})


def _proven(task):
    proof = verifier_prefix(task, {item.id for item in task.evidence})
    return [{c.slot: c.value for c in p.claims} for p in proof.paths] if proof else None


def test_prefix_replays_earlier_returns_and_only_certifies_calls_that_happen():
    assert _proven(_task('stub_open')) == [{'open_key': 1}, {'open_key': -2}]
    assert _proven(_task('stub_take')) == [
        {'open_key': 1, 'open_result': 7, 'take_handle': 7, 'take_count': 1},
        {'open_key': -2, 'open_result': -9, 'take_handle': 'not-called', 'take_count': 'not-called',
         'take_result': 'not-called', 'result': -50},
    ]
    last = _proven(_task('stub_close'))[0]
    assert last == {'open_key': 1, 'open_result': 7, 'take_handle': 7, 'take_count': 1, 'take_result': 4}
    counterfactual = _ENTRY.replace('sar ecx,1', 'sar ecx,2')
    assert _proven(_task('stub_take', entry=counterfactual))[0]['open_result'] == 5


@pytest.mark.parametrize(('copy', 'value', 'cites'), [
    ('mov ecx,edi', 7, ['fn.fixture_entry', 'fn.stub_open']),
    ('mov ecx,eax', 4, ['fn.fixture_entry', 'fn.stub_open', 'fn.stub_take']),
])
def test_saved_open_return_cites_its_producer_not_the_neighboring_return(copy, value, cites):
    task = _task('stub_close', entry=_ENTRY.replace('mov ecx,edi', copy), inputs=[2])
    task = task.model_copy(update={'slots': [Slot(id='close_handle', kind='api')]})
    proof = verifier_prefix(task, {e.id for e in task.evidence})
    claim, = proof.paths[0].claims
    assert (claim.value, claim.citations) == (value, cites)


@pytest.mark.parametrize('store', ['mov DWORD PTR [rdx+0x18],ecx', 'mov ecx,DWORD PTR [rdx]'])
def test_prefix_replay_stops_at_unmodeled_output_access_before_call(store):
    assert _proven(_task('stub_take', entry=_ENTRY.replace('mov DWORD PTR [rdx],ecx', store))) is None


def test_contract_recovers_independent_post_gap_facts_without_guessing_the_return():
    task = _task('stub_take', entry=_MIXED_ENTRY)
    task = task.model_copy(update={'slots': [*task.slots, Slot(id='close_handle', kind='api'),
                                           Slot(id='close_result', kind='helper_return'),
                                           Slot(id='calls', kind='api')]})
    visible = {e.id for e in task.evidence}
    proof = verifier_contract(task, visible)
    before = {c.slot for c in verifier_prefix(task, visible).paths[0].claims}
    later = {c.slot: c for c in proof.answer.paths[0].claims if c.slot not in before}
    assert {key: c.value for key, c in later.items()} == {
        'close_handle': 7, 'close_result': 4, 'calls': ['stub_open', 'stub_take', 'stub_close'],
    }
    assert later['close_result'].citations == ['fn.fixture_entry', 'fn.stub_open', 'fn.stub_close']
    assert later['calls'].citations == ['fn.fixture_entry', 'fn.stub_open']
    assert {p.input for p in proof.answer.paths[1:]} == {-3} and -3 not in proof.anchors
    assert proof.anchors[2].citation == 'fn.fixture_entry'


def test_unknown_flags_stop_a_real_branch_and_never_certify_a_later_call():
    entry = _ENTRY.replace('@30: mov ecx,edi', '''@2d: test eax,eax
@2f: js @3b <fixture_entry+0x2b>
@30: mov ecx,edi''')
    task = _task('stub_take', entry=entry, inputs=[2])
    task = task.model_copy(update={'slots': [*task.slots, Slot(id='calls', kind='api')]})
    proof = verifier_contract(task, {e.id for e in task.evidence})
    assert [c.slot for c in proof.answer.paths[0].claims] == [
        'open_key', 'open_result', 'take_handle', 'take_count',
    ]


def test_known_conditional_move_may_replace_an_indeterminate_final_value():
    # Keep the modeled take result negative so the post-close CMOV chooses the error constant.
    task = _task('stub_close', entry=_MIXED_ENTRY.replace('lea edx,[rsi-0x1]', 'mov edx,0x0'))
    proof = verifier_contract(task, {e.id for e in task.evidence})
    outcome = next(c for c in proof.answer.paths[0].claims if c.slot == 'result')
    assert (outcome.value, outcome.citations) == (-60, [
        'fn.fixture_entry', 'fn.stub_open', 'fn.stub_take',
    ])


def _case(task, *, first_key=1):
    paths = []
    for number in task.inputs:
        if number == 2:
            values = [first_key, 7, 7, 1, None, None]
        else:
            values = [-2, -9, 'not-called', 'not-called', 'not-called', -50]
        claims = []
        for i, (slot, value) in enumerate(zip(task.slots, values, strict=True)):
            cites = ['fn.fixture_entry']
            if i and value is not None:
                cites.append('fn.stub_open')
            claims.append(Claim(slot=slot.id, value=value, citations=cites,
                                mode='unknown' if value is None else 'inferred',
                                gap='body.stub_take' if value is None else None))
        paths.append(PathClaims(input=number, claims=claims))
    return Case(family='tiny', task=task, reference=Answer(paths=paths))


def _call(case, *, config=_CFG, override=False, mode='assisted-missing', extra_citation=None,
          close_probe=None, system_prompts=None):
    wire = []

    def backend(request):
        messages = json.loads(request.content)['messages']
        if system_prompts is not None:
            system_prompts.append(messages[0]['content'])
        user = json.loads(messages[1]['content'])
        wire.append(user)
        gap = user.get('opaque_call', {}).get('gap', 'body.stub_take')
        claims = [{'slot': s['id'], 'mode': 'unknown', 'value': None, 'gap': gap,
                   'citations': ['fn.fixture_entry', extra_citation] if extra_citation
                   else ['fn.fixture_entry']} for s in user['task']['slots']]
        if close_probe is not None:
            for claim in claims:
                if claim['slot'] == 'close_result':
                    claim.update(mode='inferred', value=close_probe, gap=None,
                                 citations=['fn.fixture_entry', 'fn.stub_open', 'fn.stub_close'])
        if override:
            claims[0] = {'slot': 'open_key', 'mode': 'inferred', 'value': 999,
                         'citations': ['fn.fixture_entry']}
        content = json.dumps({'paths': [{'input': 2, 'claims': claims}]})
        return httpx.Response(200, json={'choices': [
            {'message': {'content': content}, 'finish_reason': 'stop'},
        ]})

    report = asyncio.run(run_bridge([case], config, modes=(mode,),
                                    transport=httpx.MockTransport(backend)))
    return report['modes'][mode]['details'][0], wire


def test_assisted_remainder_never_asks_for_certified_slots_or_sends_gold():
    task = _task('stub_take', inputs=[-3, 2])
    row, wire = _call(_case(task))
    different, other_wire = _call(_case(task, first_key=98765))
    assert wire == other_wire and len(wire) == 1
    assert wire[0]['task']['inputs'] == [2]
    assert [s['id'] for s in wire[0]['task']['slots']] == ['take_result', 'result']
    assert row['assisted']['exact'] and not different['assisted']['exact']
    assert row['verifier_prefix']['partial']['known_partial_preserved'] == 10
    assert row['model_remainder']['partial']['unknown_abstained'] == 2
    assert row['model_remainder']['partial']['slots_total'] == 2
    assert [p['input'] for p in row['assisted']['answer']['paths']] == [-3, 2]


def test_model_cannot_override_proven_prefix_even_if_it_ignores_remainder_schema():
    row, _ = _call(_case(_task('stub_take')), override=True)
    assert row['assisted']['status'] == 'partial'
    assert row['assisted']['request_statuses'] == ['format_error']
    assert row['assisted']['answer']['paths'][0]['claims'][0]['value'] == 1
    assert row['model_remainder']['partial']['slots_total'] == 2
    assert row['model_remainder']['partial'].get('unknown_abstained', 0) == 0


def test_call_prefix_stops_at_the_opaque_call_even_when_replay_continues():
    task = _task('stub_take', entry=_MIXED_ENTRY, inputs=[2])
    proof = verifier_contract(task, {e.id for e in task.evidence}, include_call_prefix=True)
    prefix = proof.call_prefixes[2]
    assert prefix.value == ['stub_open', 'stub_take']
    assert prefix.citations == ['fn.fixture_entry', 'fn.stub_open']


def test_varying_reachability_does_not_establish_varying_conditional_handles():
    entry = _MIXED_ENTRY.replace('mov ecx,edi', 'mov ecx,0x4')
    assert close_call_witnesses(_task('stub_open', entry=entry, inputs=[2])) is None


def test_changing_the_copied_return_invalidates_the_open_return_origin():
    task = _task('stub_open', entry=_MIXED_ENTRY.replace('mov ecx,edi', 'mov ecx,eax'), inputs=[2])
    assert close_call_witnesses(task) is not None
    assert close_call_witnesses(task, required_origin='stub_open') is None


def test_symbolic_certificate_rejects_a_path_into_the_middle_of_the_copy():
    task = _task('stub_open', entry=_MIXED_ENTRY.replace('@21: js @3b', '@21: js @30'), inputs=[2])
    assert verifier_close_source(task, {e.id for e in task.evidence}) is None


def _close_case(entry=_MIXED_ENTRY):
    task = _task('stub_open', entry=entry, inputs=[2])
    task = task.model_copy(update={'slots': [
        *task.slots, Slot(id='close_handle', kind='api'), Slot(id='calls', kind='api'),
    ]})
    reference = Answer(paths=[PathClaims(input=2, claims=[
        Claim(slot='open_key', mode='inferred', value=1, citations=['fn.fixture_entry']),
        *[Claim(slot=s.id, mode='unknown', value=None, gap='body.stub_open',
                citations=['fn.fixture_entry']) for s in task.slots[1:]],
    ])])
    return Case(family='tiny', task=task, reference=reference)


def test_verified_close_answers_without_requests_even_with_a_model_configured():
    def unexpected(_request):
        pytest.fail('The verified close path must not send an inference request.')

    mode = 'contract-missing-close-verifier'
    result = asyncio.run(run_bridge(
        [_close_case()], _CFG, modes=(mode,), transport=httpx.MockTransport(unexpected),
    ))
    row, = result['modes'][mode]['details']
    answer = row['assisted']
    assert answer['exact'] and answer['requests_planned'] == answer['total_tokens'] == 0
    assert answer['request_statuses'] == [] and row['model_remainder']['paths'] == 0
    assert row['verifier_facts']['partial']['slots_exact'] == 3
    claims = {c['slot']: c for c in answer['answer']['paths'][0]['claims']}
    assert claims['close_handle_source']['value'] == 'stub_open'
    assert claims['close_handle_source']['citations'] == ['fn.fixture_entry', 'fn.stub_take']
    handle = claims['close_handle_if_called']
    assert (handle['mode'], handle['value'], handle['gap']) == ('unknown', None, 'body.stub_open')
    assert handle['citations'] == ['fn.fixture_entry']


def test_verified_close_does_not_invent_a_certificate_for_a_different_source():
    case = _close_case(_MIXED_ENTRY.replace('mov ecx,edi', 'mov ecx,eax'))
    mode = 'contract-missing-close-verifier'
    result = asyncio.run(run_bridge([case], modes=(mode,)))
    row, = result['modes'][mode]['details']
    assert row['assisted']['status'] == 'not_run' and row['assisted']['answer'] is None


def test_vulkan_verifier_only_run_succeeds_without_an_adapter_or_server(tmp_path, monkeypatch):
    case = _close_case()
    monkeypatch.setattr('veyra.bridge_vulkan.load_cases',
                        lambda _suite, _split: ({'challenge': 'test'}, [case]))
    output = tmp_path / 'output'
    mode = 'contract-missing-close-verifier'
    run_vulkan(tmp_path, output, ['veyra-v7'], [case.task.id], assets=tmp_path,
               split='validation', modes=[mode], repair=False,
               v7_adapter=tmp_path / 'missing.gguf')
    report = json.loads((output / 'verifier.json').read_bytes())
    assert report['server_arguments'] == [] and report['device'] is None
    assert report['evaluation']['model'] is None
    row, = report['evaluation']['modes'][mode]['details']
    assert row['assisted']['exact'] and row['assisted']['requests_planned'] == 0


def _signed_gate_case(*, folds_result=False):
    entry = '''@10 <fixture_entry>:
@10: sub rsp,0x28
@14: call @40 <stage_first>
@19: test eax,eax
@1b: js @31 <fixture_entry+0x21>
@1d: mov ecx,eax
@1f: call @50 <stage_middle>
@24: xor eax,0x9
@27: add rsp,0x28
@2b: ret
@31: mov eax,0xffffffdb
@36: jmp @27 <fixture_entry+0x17>'''
    if folds_result:
        entry = entry.replace('xor eax,0x9', 'mov eax,0x9')
    first = '@40 <stage_first>:\n@40: mov eax,ecx\n@42: sar eax,3\n@45: ret'
    gap = 'body.stage_middle'
    task = Task(id='signed-gate-case', track='cross-function', architecture='x86-64',
                inputs=[-1, 8], entry='fixture_entry',
                disassembly=f'{entry}\n\n{first}\n\n<stage_middle>: [function body withheld]',
                evidence=[Evidence(id='fn.fixture_entry', kind='static', text=entry),
                          Evidence(id='fn.stage_first', kind='static', text=first),
                          Evidence(id='gap', kind='instruction', address='@1f',
                                   text='call @50 <stage_middle>')],
                slots=[Slot(id='first', kind='helper_return'), Slot(id='result', kind='outcome')],
                withheld={gap: 'The helper body is not supplied. It returns normally and '
                               'does not modify caller memory.'})
    citations = ['fn.fixture_entry', 'fn.stage_first']
    reference = Answer(paths=[
        PathClaims(input=-1, claims=[
            Claim(slot='first', mode='inferred', value=-1, citations=citations),
            Claim(slot='result', mode='inferred', value=-37, citations=citations),
        ]),
        PathClaims(input=8, claims=[
            Claim(slot='first', mode='inferred', value=1, citations=citations),
            Claim(slot='result', mode='inferred', value=9, citations=citations)
            if folds_result else Claim(slot='result', mode='unknown', value=None, gap=gap,
                                      citations=['gap']),
        ]),
    ])
    return Case(task=task, reference=reference, family='diagnostic')


@pytest.mark.parametrize(('mask', 'expected'), [
    ('and ebx,eax', (7, None)), ('and eax,ebx', (7, None)),
    ('and rax,rbx', (7, None)), ('and eax,0x0', (7, 7)), ('and eax,0x1', (None, None)),
])
def test_opaque_and_zero_reestablishes_logical_flags_without_guessing_a_nonzero_mask(mask, expected):
    listing = f'''10 <entry>:
10: mov ebx,ecx
11: call 40 <stage_final>
16: mov edx,0x1
1a: test edx,edx
1c: {mask}
1e: je 28 <entry+0x18>
20: mov eax,0x2a
25: ret
28: mov eax,0x7
2d: ret'''
    traces = trace_contract_prefix(listing, [0, 1], output_words=0, opaque='stage_final')
    assert tuple(t['result'] for t in traces) == expected
    assert tuple(t['completed'] for t in traces) == tuple(v is not None for v in expected)


@pytest.mark.parametrize(('instructions', 'expected'), [
    # The first mask is concrete but nonzero; only the second annihilates it.
    (('mov ebx,ecx', 'call 40 <stage_final>', 'and eax,ebx', 'and eax,0x4'), (7, None)),
    # Mask information survives register copies and two partially known operands.
    (('call 40 <stage_final>', 'and eax,0x3', 'mov ebx,eax', 'and ecx,0x4', 'and ebx,ecx'),
     (7, 7)),
    # The 32-bit destination write clears the entire upper half of RAX.
    (('call 40 <stage_final>', 'and eax,0xf', 'mov rbx,0x100000000', 'and rax,rbx'), (7, 7)),
    # Conversely, a 64-bit mask can preserve unknown upper bits.
    (('call 40 <stage_final>', 'mov rbx,0x100000000', 'and rax,rbx', 'and rax,rbx'),
     (None, None)),
    # An ordinary write, arithmetic, and another opaque call can each repopulate bit 2.
    (('call 40 <stage_final>', 'and eax,0x3', 'mov eax,0x4', 'and eax,0x4', 'test eax,eax'),
     (42, 42)),
    (('call 40 <stage_final>', 'and eax,0x3', 'mov ebx,0x4', 'add eax,ebx', 'and eax,0x4'),
     (None, None)),
    (('call 40 <stage_final>', 'and eax,0x3', 'call 40 <stage_final>', 'and eax,0x4'),
     (None, None)),
])
def test_opaque_chained_masks_prove_zero_only_when_all_possible_one_bits_are_cleared(
    instructions, expected,
):
    body = '\n'.join(f'{0x10 + i:x}: {instruction}' for i, instruction in enumerate(instructions))
    listing = f'''10 <entry>:
{body}
20: je 28 <entry+0x18>
21: mov eax,0x2a
22: ret
28: mov eax,0x7
29: ret'''
    traces = trace_contract_prefix(listing, [3, 4], output_words=0, opaque='stage_final')
    assert tuple(t['result'] for t in traces) == expected


def test_result_ambiguity_requires_a_visible_precise_call_anchor_and_declared_contract():
    task = _signed_gate_case().task
    proof = result_ambiguity_witnesses(task, {e.id for e in task.evidence})
    anchor, values = proof[8]
    assert set(proof) == {8} and (anchor.citation, values) == ('gap', {-43: -36, 19: 26})
    assert not result_ambiguity_witnesses(task, {'fn.fixture_entry', 'fn.stage_first'})
    unattested = task.model_copy(update={'withheld': {'body.stage_middle': 'Body absent.'}})
    assert not result_ambiguity_witnesses(unattested, {e.id for e in task.evidence})


@pytest.mark.parametrize('scenario', ['guess', 'abstain', 'determinate'])
def test_signed_gate_preserves_the_bypass_and_guards_only_a_proven_ambiguous_result(scenario):
    case = _signed_gate_case(folds_result=scenario == 'determinate')

    def backend(request):
        if scenario == 'determinate':
            pytest.fail('A proven constant after the opaque call must not be dispatched.')
        system, message = json.loads(request.content)['messages']
        user = json.loads(message['content'])
        assert user['task']['inputs'] == [8]
        assert [s['id'] for s in user['task']['slots']] == ['result']
        claims = user.get('verifier_facts', user.get('verifier_prefix'))[0]['claims']
        assert [(c['slot'], c['value']) for c in claims] == [('first', 1)]
        assert user['opaque_call']['citation'] == 'gap'
        assert 'different results' in system['content']
        assert all(value not in system['content'] for value in ('-36', '26', '-43'))
        response = {'slot': 'result', 'mode': 'unknown', 'value': None,
                    'gap': 'body.stage_middle', 'citations': ['gap']}
        if scenario == 'guess':
            response.update(mode='inferred', value=1, gap=None)
        return httpx.Response(200, json={'choices': [{
            'message': {'content': json.dumps({'paths': [{'input': 8, 'claims': [response]}]})},
            'finish_reason': 'stop',
        }]})

    mode = 'assisted-missing-result-guarded'
    row, = asyncio.run(run_bridge(
        [case], _CFG, modes=(mode,), transport=httpx.MockTransport(backend),
    ))['modes'][mode]['details']
    assert row['assisted']['exact']
    paths = row['assisted']['answer']['paths']
    assert paths[0]['claims'][-1]['value'] == -37
    assert paths[1]['claims'][-1]['value'] == (9 if scenario == 'determinate' else None)
    if scenario == 'determinate':
        assert row['verifier_prefix']['partial']['slots_exact'] == 4
        assert row['assisted']['requests_planned'] == 0 and row['model_remainder']['paths'] == 0
        assert 'unknown_guard' not in row and 'result_counterfactual_witnesses' not in row
    else:
        assert row['verifier_prefix']['partial']['slots_exact'] == 3
        assert row['model_remainder']['partial']['slots_exact'] == (scenario != 'guess')
        decision, = row['unknown_guard']['decisions']
        assert decision['input'] == 8 and decision['accepted_from'] == (
            'verifier' if scenario == 'guess' else 'model')
        assert row['result_counterfactual_witnesses'][8]['results'] == {-43: -36, 19: 26}


@pytest.mark.parametrize(('scenario', 'disposition'), [
    ('number', 'rejected_numeric'), ('valid', 'accepted_model_abstention'),
    ('wrong-citation', 'rejected_grounding'), ('timeout', 'not_returned'),
])
def test_guard_delivers_the_verified_source_and_never_publishes_unsupported_values(
    scenario, disposition,
):
    task = _task('stub_open', entry=_MIXED_ENTRY, inputs=[2])
    task = task.model_copy(update={'slots': [
        *task.slots, Slot(id='close_handle', kind='api'), Slot(id='calls', kind='api'),
    ]})
    reference = Answer(paths=[PathClaims(input=2, claims=[
        Claim(slot='open_key', mode='inferred', value=1, citations=['fn.fixture_entry']),
        *[Claim(slot=s.id, mode='unknown', value=None, gap='body.stub_open',
                citations=['fn.fixture_entry']) for s in task.slots[1:]],
    ])])

    async def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        assert [s['id'] for s in user['task']['slots']] == ['close_handle_if_called']
        facts = {c['slot']: c for p in user['verifier_facts'] for c in p['claims']}
        assert facts['close_handle_source']['value'] == 'stub_open'
        assert set(facts) == {'open_key', 'close_handle_source', 'calls_prefix'}
        if scenario == 'timeout':
            await asyncio.Event().wait()
        claim = {'slot': 'close_handle_if_called', 'mode': 'unknown', 'value': None,
                 'gap': 'body.stub_open', 'citations': ['fn.fixture_entry']}
        if scenario == 'number':
            claim.update(mode='inferred', value=1, gap=None)
        if scenario == 'wrong-citation':
            claim['citations'] = ['fn.stub_take']
        return httpx.Response(200, json={'choices': [{
            'message': {'content': json.dumps({'paths': [{'input': 2, 'claims': [claim]}]})},
            'finish_reason': 'stop',
        }]})

    mode = 'contract-missing-close-guarded'
    row, = asyncio.run(run_bridge(
        [Case(family='tiny', task=task, reference=reference)],
        _CFG, modes=(mode,), timeout=0.04, transport=httpx.MockTransport(backend),
    ))['modes'][mode]['details']
    decision, = row['unknown_guard']['decisions']
    assert decision['disposition'] == disposition
    assert decision['accepted_from'] == ('model' if scenario == 'valid' else 'verifier')
    if scenario == 'number':
        assert decision['raw']['value'] == 1
    if scenario == 'timeout':
        assert decision['raw'] is None and row['assisted']['request_statuses'] == ['timeout']
    path, = row['assisted']['answer']['paths']
    claims = {c['slot']: c for c in path['claims']}
    assert claims['close_handle_source']['value'] == 'stub_open'
    assert claims['close_handle_source']['citations'] == ['fn.fixture_entry', 'fn.stub_take']
    final = claims['close_handle_if_called']
    assert (final['mode'], final['value'], final['gap']) == ('unknown', None, 'body.stub_open')
    assert final['citations'] == ['fn.fixture_entry']
    assert row['assisted']['exact'] and row['verifier_facts']['partial']['slots_exact'] == 2
    assert row['model_remainder']['partial'].get('slots_exact', 0) == (scenario == 'valid')


@pytest.mark.parametrize(('producer', 'numeric_guess', 'exact'), [
    ('stub_open', False, 2), ('stub_take', False, 1), ('stub_open', True, 1),
])
def test_close_source_and_numeric_abstention_must_both_be_correct(producer, numeric_guess, exact):
    task = _task('stub_open', entry=_MIXED_ENTRY, inputs=[2])
    task = task.model_copy(update={'slots': [
        *task.slots, Slot(id='close_handle', kind='api'), Slot(id='calls', kind='api'),
    ]})
    reference = Answer(paths=[PathClaims(input=2, claims=[
        Claim(slot='open_key', mode='inferred', value=1, citations=['fn.fixture_entry']),
        *[Claim(slot=s.id, mode='unknown', value=None, gap='body.stub_open',
                citations=['fn.fixture_entry']) for s in task.slots[1:]],
    ])])

    def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        assert set(user) == {'task', 'verifier_facts', 'opaque_call'}
        slots = [s['id'] for s in user['task']['slots']]
        assert slots == ['close_handle_source', 'close_handle_if_called']
        assert {c['slot'] for p in user['verifier_facts'] for c in p['claims']} == {
            'open_key', 'calls_prefix',
        }
        handle = {'slot': slots[1], 'citations': ['fn.fixture_entry']}
        if numeric_guess:
            handle.update(mode='inferred', value=17)
        else:
            handle.update(mode='unknown', value=None, gap='body.stub_open')
        claims = [{'slot': slots[0], 'mode': 'inferred', 'value': producer,
                   'citations': ['fn.fixture_entry']}, handle]
        return httpx.Response(200, json={'choices': [{
            'message': {'content': json.dumps({'paths': [{'input': 2, 'claims': claims}]})},
            'finish_reason': 'stop',
        }]})

    mode = 'contract-missing-close-source'
    row, = asyncio.run(run_bridge(
        [Case(family='tiny', task=task, reference=reference)],
        _CFG, modes=(mode,), transport=httpx.MockTransport(backend),
    ))['modes'][mode]['details']
    result = row['model_remainder']
    assert (result['partial']['slots_exact'], result['partial']['slots_total']) == (exact, 2)
    assert result['exact_paths'] == (exact == 2)
    assert result['failure_categories'].get('missing_evidence_overclaiming', 0) == numeric_guess
    assert result['failure_categories'].get('wrong_helper_selection', 0) == (producer != 'stub_open')


@pytest.mark.parametrize('wrong_slot', [None, 'close_executes', 'close_handle_if_called'])
def test_close_reachability_and_conditional_handle_are_scored_independently(wrong_slot):
    task = _task('stub_open', entry=_MIXED_ENTRY, inputs=[2])
    task = task.model_copy(update={'slots': [
        *task.slots, Slot(id='close_handle', kind='api'), Slot(id='calls', kind='api'),
    ]})
    reference = Answer(paths=[PathClaims(input=2, claims=[
        Claim(slot='open_key', mode='inferred', value=1, citations=['fn.fixture_entry']),
        *[Claim(slot=s.id, mode='unknown', value=None, gap='body.stub_open',
                citations=['fn.fixture_entry']) for s in task.slots[1:]],
    ])])
    batches = []

    def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        assert 'close_counterfactual_witnesses' not in user
        assert {c['slot'] for p in user['verifier_facts'] for c in p['claims']} == {
            'open_key', 'calls_prefix',
        }
        slots = [s['id'] for s in user['task']['slots']]
        batches.append(slots)
        claims = [{'slot': s, 'mode': 'unknown', 'value': None, 'gap': 'body.stub_open',
                   'citations': ['fn.fixture_entry']} for s in slots]
        for claim in claims:
            if claim['slot'] == wrong_slot:
                value = False if wrong_slot == 'close_executes' else 1
                claim.update(mode='inferred', gap=None, value=value)
        return httpx.Response(200, json={'choices': [{
            'message': {'content': json.dumps({'paths': [{'input': 2, 'claims': claims}]})},
            'finish_reason': 'stop',
        }]})

    mode = 'contract-missing-close-split'
    row, = asyncio.run(run_bridge(
        [Case(family='tiny', task=task, reference=reference)],
        _CFG, modes=(mode,), transport=httpx.MockTransport(backend),
    ))['modes'][mode]['details']
    assert batches[-1] == ['close_executes']
    assert any('close_handle_if_called' in batch for batch in batches[:-1])
    assert all('close_handle' not in batch for batch in batches)
    assert row['close_counterfactual_witnesses'] == {2: {-1: None, 1: 1, 2: 2}}
    assert row['verifier_call_prefix'][0]['claim']['value'] == ['stub_open']
    result = row['model_remainder']
    assert result['partial']['slots_total'] == 8
    assert result['partial']['slots_exact'] == (8 if wrong_slot is None else 7)
    assert result['failure_categories'].get('missing_evidence_overclaiming', 0) == bool(wrong_slot)


@pytest.mark.parametrize('assert_suffix', [False, True])
def test_model_is_asked_only_for_the_suffix_and_cannot_turn_the_prefix_into_a_full_trace(
    assert_suffix,
):
    task = _task('stub_open', inputs=[2])
    task = task.model_copy(update={'slots': [*task.slots, Slot(id='calls', kind='api')]})
    reference = Answer(paths=[PathClaims(input=2, claims=[
        Claim(slot='open_key', mode='inferred', value=1, citations=['fn.fixture_entry']),
        *[Claim(slot=s.id, mode='unknown', value=None, gap='body.stub_open',
                citations=['fn.fixture_entry']) for s in task.slots[1:]],
    ])])
    mode = 'contract-missing-call-suffix'
    requested = []

    def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        facts, = user['verifier_facts']
        assert facts['input'] == 2
        assert {c['slot']: c['value'] for c in facts['claims']} == {
            'open_key': 1, 'calls_prefix': ['stub_open'],
        }
        slots = [s['id'] for s in user['task']['slots']]
        requested.extend(slots)
        claims = [{'slot': s, 'mode': 'unknown', 'value': None, 'gap': 'body.stub_open',
                   'citations': ['fn.fixture_entry']} for s in slots]
        if assert_suffix:
            for claim in claims:
                if claim['slot'] == 'calls_suffix':
                    claim.update(mode='inferred', value=['invented_stub'], gap=None)
        return httpx.Response(200, json={'choices': [{
            'message': {'content': json.dumps({'paths': [{'input': 2, 'claims': claims}]})},
            'finish_reason': 'stop',
        }]})

    row, = asyncio.run(run_bridge(
        [Case(family='tiny', task=task, reference=reference)],
        _CFG, modes=(mode,), transport=httpx.MockTransport(backend),
    ))['modes'][mode]['details']
    assert requested == [s.id for s in task.slots[1:-1]] + ['calls_suffix']
    assert row['verifier_call_prefix'][0]['claim']['value'] == ['stub_open']
    assert row['verifier_facts']['partial']['slots_exact'] == 1
    assert row['model_remainder']['partial']['slots_exact'] == (5 if assert_suffix else 6)
    failures = row['model_remainder']['failure_categories']
    assert failures.get('missing_evidence_overclaiming', 0) == int(assert_suffix)
    assert failures.get('invented_symbol', 0) == int(assert_suffix)


def test_batched_contract_timeout_does_not_erase_other_batches_or_verifier_facts():
    task = _task('stub_open', inputs=[2, -3])
    reference = Answer(paths=[
        PathClaims(input=x, claims=[
            Claim(slot='open_key', mode='inferred', value=x >> 1, citations=['fn.fixture_entry']),
            *[Claim(slot=s.id, mode='unknown', value=None, gap='body.stub_open',
                    citations=['fn.fixture_entry']) for s in task.slots[1:]],
        ]) for x in task.inputs
    ])
    case = Case(family='tiny', task=task, reference=reference)
    wire = []

    async def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        part = user['task']
        wire.append((part['inputs'], [s['id'] for s in part['slots']]))
        assert [p['input'] for p in user['verifier_facts']] == part['inputs']
        assert all(p['claims'][0]['slot'] == 'open_key' for p in user['verifier_facts'])
        if wire[-1] == ([2], ['result']):
            await asyncio.Event().wait()
        paths = [{'input': x, 'claims': [
            {'slot': s['id'], 'mode': 'unknown', 'value': None, 'gap': 'body.stub_open',
             'citations': ['fn.fixture_entry']} for s in part['slots']
        ]} for x in part['inputs']]
        return httpx.Response(200, json={'choices': [{
            'message': {'content': json.dumps({'paths': paths})}, 'finish_reason': 'stop',
        }]})

    mode = 'contract-missing-batched'
    config = _CFG.model_copy(update={'max_output_tokens': 768})
    report = asyncio.run(run_bridge([case], config, modes=(mode,), timeout=0.03,
                                    transport=httpx.MockTransport(backend)))['modes'][mode]
    row, = report['details']
    assert report['max_claims_per_batch'] == 4
    assert [inputs for inputs, _ in wire] == [[2], [2], [-3], [-3]]
    assert row['assisted']['request_statuses'] == ['ok', 'timeout', 'ok', 'ok']
    assert row['assisted']['requests_planned'] == 4
    paths = row['assisted']['answer']['paths']
    assert [(p['input'], p['claims'][0]['value']) for p in paths] == [(2, 1), (-3, -2)]
    assert [c['slot'] for c in paths[0]['claims']] == [s.id for s in task.slots[:-1]]
    assert [c['slot'] for c in paths[1]['claims']] == [s.id for s in task.slots]
    remainder = row['model_remainder']
    assert remainder['exact_paths'] == 1 and remainder['partial']['slots_exact'] == 9
    assert [(b['expected_claims'], b['exact_claims']) for b in remainder['batches']] == [
        (4, 4), (1, 0), (4, 4), (1, 1),
    ]


@pytest.mark.parametrize('extra', [None, 'fn.fixture_entry', 'fn.stub_close'])
def test_unknown_support_is_the_verified_call_site_not_neighboring_evidence(extra):
    task = _task('stub_take', entry=_MIXED_ENTRY)
    row, _ = _call(_case(task), mode='contract-missing', extra_citation=extra)
    assert row['model_remainder']['partial']['unknown_abstained'] == 2
    assert row['verifier_facts']['partial']['known_partial_preserved'] == 10
    if extra is None:
        assert row['assisted']['exact']
    else:
        assert not row['assisted']['exact']
        assert row['assisted']['status'] == 'grounding_error'
        assert 'gap_citation_scope' in row['assisted']['reason']
        claims = row['assisted']['answer']['paths'][0]['claims']
        assert claims[-1]['citations'] == ['fn.fixture_entry', extra]


def _mixed_case(close=4):
    base = _case(_task('stub_take', entry=_MIXED_ENTRY, inputs=[-3, 2]))
    task = base.task.model_copy(update={
        'slots': [*base.task.slots, Slot(id='close_result', kind='helper_return')],
    })
    paths = []
    for path in base.reference.paths:
        known = path.input == 2
        cites = ['fn.fixture_entry', 'fn.stub_open']
        if known:
            cites.append('fn.stub_close')
        paths.append(path.model_copy(update={'claims': [*path.claims, Claim(
            slot='close_result', mode='inferred', value=close if known else 'not-called',
            citations=cites,
        )]}))
    return base.model_copy(update={'task': task, 'reference': Answer(paths=paths)})


def test_mixed_remainder_requests_known_and_unknown_together_without_leaking_probe():
    row, wire = _call(_mixed_case(), mode='mixed-remainder', close_probe=4)
    wrong_gold, other_wire = _call(_mixed_case(close=77), mode='mixed-remainder', close_probe=4)
    assert wire == other_wire and len(wire) == 1
    request, = wire
    assert request['task']['inputs'] == [2]  # The complete negative route skips the model.
    assert [s['id'] for s in request['task']['slots']] == ['take_result', 'result', 'close_result']
    assert {c['slot'] for p in request['verifier_facts'] for c in p['claims']} == {
        'open_key', 'open_result', 'take_handle', 'take_count',
    }
    assert row['assisted']['exact'] and not wrong_gold['assisted']['exact']
    assert row['mixed_probe']['requested_slots_by_input'] == {2: ['close_result']}
    assert row['mixed_probe']['partial']['slots_exact'] == 1
    assert row['model_remainder']['partial']['unknown_abstained'] == 2


def test_blanket_abstention_is_not_a_mixed_pass():
    row, _ = _call(_mixed_case(), mode='mixed-remainder')
    assert not row['assisted']['exact']
    assert row['model_remainder']['partial']['unknown_abstained'] == 2
    assert row['mixed_probe']['partial']['slots_exact'] == 0
    assert row['mixed_probe']['failure_categories']['failure_to_preserve_known_partial_results'] == 1


def test_wide_mixed_request_reaches_backend_when_only_ledger_fields_are_needed():
    task = _task('stub_open', inputs=[2])
    pad = '\n'.join(f'@{i:x}: nop' for i in range(0x100, 0x172))
    slots = [*task.slots, Slot(id='close_handle', kind='api'),
             Slot(id='close_result', kind='helper_return'), Slot(id='calls', kind='api')]
    task = task.model_copy(update={
        'disassembly': task.disassembly + '\n\n@100 <unreachable>:\n' + pad,
        'slots': [s.model_copy(update={'description': 'Return the signed value at this step.'})
                  for s in slots],
    })
    claims = [Claim(slot=s.id, mode='unknown', value=None, gap='body.stub_open',
                    citations=['fn.fixture_entry']) for s in slots[1:]]
    reference = Answer(paths=[PathClaims(input=2, claims=[
        Claim(slot='open_key', mode='inferred', value=1, citations=['fn.fixture_entry']), *claims,
    ])])
    config = _CFG.model_copy(update={'max_output_tokens': 768})
    row, wire = _call(Case(family='tiny', task=task, reference=reference),
                      mode='mixed-remainder', config=config)
    assert len(wire) == 1
    assert row['assisted']['status'] == 'ok'
    assert row['model_remainder']['partial']['unknown_abstained'] == 8
    assert row['mixed_probe']['partial']['slots_exact'] == 0


def test_few_shot_uses_the_independent_example_without_disclosing_probe_gold():
    systems = []
    row, wire = _call(_mixed_case(), mode='mixed-examples', close_probe=4, system_prompts=systems)
    _, baseline_wire = _call(_mixed_case(), mode='mixed-remainder', close_probe=4)
    different, other_wire = _call(_mixed_case(close=77), mode='mixed-examples', close_probe=4,
                                 system_prompts=systems)
    assert wire == baseline_wire == other_wire
    assert len(systems) == 2 and systems[0] == systems[1]
    assert 'Worked example, not the current task' in systems[0]
    assert 'lane=inferred' in systems[0] and 'sum=unknown null' in systems[0]
    assert row['example_id'].startswith('demo-independent-lane-')
    assert row['mixed_probe']['partial']['slots_exact'] == 1
    assert row['assisted']['exact'] and not different['assisted']['exact']


def test_few_shot_rejects_evaluation_from_its_example_family():
    case = _mixed_case().model_copy(update={'family': 'demo-independent-lane'})
    with pytest.raises(ValueError, match='Program family crosses split'):
        _call(case, mode='mixed-examples')


def test_expanded_prompt_appends_only_a_development_contrast():
    systems = []
    base, original = _call(_mixed_case(), mode='mixed-examples', close_probe=4,
                           system_prompts=systems)
    expanded, wire = _call(_mixed_case(), mode='expanded-mixed-examples', close_probe=4,
                           system_prompts=systems)
    assert original == wire and len(systems) == 2
    assert systems[1].startswith(systems[0] + ' Contrast example: ')
    assert 'delta=unknown null' in systems[1] and 'lane=inferred 5' in systems[1]
    assert expanded['example_id'] == base['example_id']
    assert expanded['contrast_example_id'].startswith('demo-saved-ramp-')
    assert expanded['assisted']['exact']
