import asyncio
import json

import httpx
import pytest

from veyra.bridge_contract import Answer, Case, Evidence, Task
from veyra.bridge_runner import prompt_for, run_bridge, submit_task
from veyra.llm import ModelConfig

_CONFIG = ModelConfig(provider='openai', base_url='http://127.0.0.1:18082', model='local-test')


def _claims(value, citation):
    return [{'slot': 'result', 'value': value, 'mode': 'inferred', 'citations': [citation]}]


def _answer(value, citation):
    return {'paths': [{'input': 3, 'claims': _claims(value, citation)}]}


def _task(**extra):
    return Task.model_validate({
        'id': 'private-task-id', 'track': 'compiled', 'architecture': 'x86-64', 'inputs': [3],
        'disassembly': '10 <entry>:\n 10: mov eax,0x1\n 15: ret', 'entry': 'entry',
        'evidence': [
            {'id': 'ret', 'kind': 'instruction', 'address': '@15', 'text': 'ret'},
            {'id': 'layout', 'kind': 'card', 'text': 'The card reports one signed result.'},
        ],
        'slots': [{'id': 'result', 'kind': 'outcome'}],
        **extra,
    })


def _case(task=None, *, value=1, citation='ret', family='private-family'):
    return Case(family=family, group='private-group', task=task or _task(),
                reference=Answer.model_validate(_answer(value, citation)))


def _message(content):
    return httpx.Response(200, json={
        'choices': [{'message': {'role': 'assistant', 'content': content}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 123, 'completion_tokens': 21, 'total_tokens': 144},
    })


def _caller_pair():
    caller = (
        '@10 <fixture_entry>:\n@10: push rdi\n@11: push rsi\n@12: push rbx\n'
        '@13: sub rsp,0x20\n@17: mov esi,ecx\n@19: sar ecx,1\n'
        '@1b: mov rbx,rdx\n@1e: mov DWORD PTR [rdx],ecx\n@20: call @30 <stub_open>'
    )
    callee = '@30 <stub_open>:\n@30: mov eax,ecx\n@32: ret'
    intact = _task(
        id='control.intact', inputs=[-3], entry='fixture_entry',
        disassembly=f'{caller}\n\n{callee}',
        evidence=[{'id': 'fn.fixture_entry', 'kind': 'static', 'text': caller},
                  {'id': 'fn.stub_open', 'kind': 'static', 'text': callee},
                  {'id': 'layout', 'kind': 'card', 'text': 'ECX is the signed caller input.'}],
        slots=[{'id': 'open_key', 'kind': 'api'}, {'id': 'result', 'kind': 'outcome'}],
    )
    missing = intact.model_copy(update={
        'id': 'control.missing-first',
        'disassembly': f'{caller}\n\n<stub_open>: [function body withheld]',
        'evidence': [e for e in intact.evidence if e.id != 'fn.stub_open'],
        'withheld': {'body.stub_open': 'The body of stub_open is not supplied.'},
    })
    key = {'slot': 'open_key', 'mode': 'inferred', 'value': -2, 'citations': ['fn.fixture_entry']}
    return [
        Case(family='ledger', group='same-caller', view=view, task=task,
             reference=Answer.model_validate({'paths': [{'input': -3, 'claims': [key, result]}]}))
        for view, task, result in (
            ('intact', intact, _claims(-2, 'fn.stub_open')[0]),
            ('missing-first', missing, {
                'slot': 'result', 'mode': 'unknown', 'value': None,
                'citations': ['fn.fixture_entry'], 'gap': 'body.stub_open',
            }),
        )
    ]


def test_caller_arithmetic_keeps_the_same_known_slot_when_only_callee_is_withheld():
    requests = []

    def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        requests.append(user)
        value = -1 if user['withheld'] else -2
        return _message(json.dumps({'paths': [{'input': -3, 'claims': [{
            'slot': 'open_key', 'mode': 'inferred', 'value': value,
            'citations': ['fn.fixture_entry'],
        }]}]}))

    mode = 'caller-arithmetic'
    report = asyncio.run(run_bridge(
        _caller_pair(), _CONFIG, modes=(mode,), transport=httpx.MockTransport(backend),
    ))['modes'][mode]
    intact, missing = requests
    assert intact['slots'] == missing['slots'] == [{'id': 'open_key', 'kind': 'api'}]
    assert intact['inputs'] == missing['inputs'] == [-3]
    assert intact['evidence'][0] == missing['evidence'][0]
    assert [row['blind']['exact'] for row in report['details']] == [True, False]
    assert report['details'][1]['blind']['failure_categories'] == {
        'api_sequence_or_argument_error': 1,
    }


def test_caller_arithmetic_rejects_a_changed_caller():
    intact, missing = _caller_pair()
    changed = missing.task.model_copy(update={
        'disassembly': missing.task.disassembly.replace('sar ecx,1', 'shr ecx,1'),
    })
    with pytest.raises(ValueError, match='matched caller evidence'):
        asyncio.run(run_bridge(
            [intact, missing.model_copy(update={'task': changed})], _CONFIG,
            modes=('caller-arithmetic',),
        ))


def test_shift_context_changes_only_the_listing_and_scores_the_register_checkpoint():
    intact, _ = _caller_pair()
    requests = []

    def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        requests.append(user)
        value = -3 if 'call' in user['disassembly'] else -2
        return _message(json.dumps({'paths': [{'input': -3, 'claims': [{
            'slot': 'ecx_after_shift', 'mode': 'inferred', 'value': value, 'citations': ['shift'],
        }]}]}))

    mode = 'shift-context'
    report = asyncio.run(run_bridge(
        [intact], _CONFIG, modes=(mode,), transport=httpx.MockTransport(backend),
    ))['modes'][mode]
    isolated, caller = requests
    instruction = isolated.pop('disassembly')
    snippet = caller.pop('disassembly')
    assert isolated == caller
    assert len(instruction.splitlines()) == 1 and instruction in snippet.splitlines()
    assert snippet.splitlines()[-1].endswith('<stub_open>')
    assert [(r['view'], r['blind']['exact']) for r in report['details']] == [
        ('isolated', True), ('short-caller', False),
    ]
    assert report['details'][1]['blind']['failure_categories'] == {'register_state_loss': 1}


def test_shift_context_rejects_a_native_reference_that_disagrees_with_signed_shift():
    intact, _ = _caller_pair()
    intact.reference.paths[0].claims[0].value = -1
    with pytest.raises(ValueError, match='must match the signed shift'):
        asyncio.run(run_bridge([intact], _CONFIG, modes=('shift-context',)))


def test_short_call_argument_matches_register_view_except_for_the_original_question():
    intact, _ = _caller_pair()
    requests = []

    def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        requests.append(user)
        slot = user['slots'][0]['id']
        value = -3 if slot == 'open_key' else -2
        return _message(json.dumps({'paths': [{'input': -3, 'claims': [{
            'slot': slot, 'mode': 'inferred', 'value': value, 'citations': ['shift'],
        }]}]}))

    mode = 'short-call-argument'
    report = asyncio.run(run_bridge(
        [intact], _CONFIG, modes=('shift-context', mode),
        transport=httpx.MockTransport(backend),
    ))['modes']
    _, short, argument = requests
    assert short.pop('slots')[0]['id'] == 'ecx_after_shift'
    assert argument.pop('slots') == [
        intact.task.slots[0].model_dump(mode='json', exclude_none=True),
    ]
    assert argument == short
    assert report['shift-context']['details'][1]['blind']['exact']
    scored = report[mode]['details'][0]['blind']
    assert not scored['exact']
    assert scored['failure_categories'] == {'api_sequence_or_argument_error': 1}


def _call_argument_context_case():
    intact, _ = _caller_pair()
    prefix, first = intact.task.disassembly.split('\n\n')
    caller = f'{prefix}\n@25: add rsp,0x20\n@29: ret'
    helpers = {
        'fn.stub_open': first,
        'fn.stub_take': '@40 <stub_take>:\n@40: mov eax,edx\n@42: ret',
        'fn.stub_close': '@50 <stub_close>:\n@50: xor eax,eax\n@52: ret',
    }
    task = intact.task.model_copy(update={
        'disassembly': '\n\n'.join((caller, *helpers.values())),
        'evidence': [e.model_copy(update={'text': caller}) if e.id == 'fn.fixture_entry' else e
                     for e in intact.task.evidence] + [
                         Evidence(id=name, kind='static', text=body)
                         for name, body in helpers.items() if name != 'fn.stub_open'
                     ],
    })
    return intact.model_copy(update={'task': task})


def test_call_argument_context_toggles_suffix_and_helpers_without_changing_other_fields():
    case = _call_argument_context_case()
    requests = []

    def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        requests.append(user)
        # Simulate losing the correct pre-call value only when answering against the suffix.
        value = -3 if '@25: add rsp,0x20' in user['disassembly'] else -2
        return _message(json.dumps({'paths': [{'input': -3, 'claims': [{
            'slot': 'open_key', 'mode': 'inferred', 'value': value, 'citations': ['shift'],
        }]}]}))

    mode = 'call-argument-context'
    report = asyncio.run(run_bridge(
        [case], _CONFIG, modes=('short-call-argument', mode),
        transport=httpx.MockTransport(backend),
    ))['modes'][mode]
    short, suffix, helpers, full = (r.pop('disassembly') for r in requests)
    assert requests[1:] == requests[:1] * 3
    assert suffix.startswith(short + '\n') and '\n\n' not in suffix
    assert helpers.startswith(short + '\n\n')
    assert full == suffix + helpers[len(short):] == case.task.disassembly
    assert [(r['view'], r['blind']['exact']) for r in report['details']] == [
        ('post-call-only', False), ('helper-bodies-only', True), ('post-call-and-helpers', False),
    ]


def test_call_argument_context_rejects_listing_with_missing_helper_body():
    case = _call_argument_context_case()
    task = case.task.model_copy(update={'disassembly': case.task.disassembly.rsplit('\n\n', 1)[0]})
    with pytest.raises(ValueError, match='all three native helper bodies'):
        asyncio.run(run_bridge([case.model_copy(update={'task': task})], _CONFIG,
                               modes=('call-argument-context',)))


def test_loopback_wall_timeout_is_not_a_parse_failure_or_repaired():
    received = []

    async def unavailable(request):
        assert str(request.url) == 'http://127.0.0.1:18082/v1/chat/completions'
        received.append(request)
        await asyncio.Event().wait()

    report = asyncio.run(run_bridge(
        [_case()], _CONFIG, modes=('raw', 'pseudocode'), repair=True,
        transport=httpx.MockTransport(unavailable), timeout=0.01,
    ))['modes']
    assert len(received) == 1
    raw = report['raw']
    assert raw['blind']['status'] == {'timeout': 1}
    assert raw['blind']['timeout_rate'] == 1
    assert raw['blind']['parse_failure_rate'] == 0
    assert raw['blind']['scored'] == 0
    assert raw['blind']['paths_attempted'] == 1
    assert raw['blind']['exact_complete_path_rate'] == 0
    assert raw['repair']['attempted'] == 0
    timed_out = raw['details'][0]['blind']
    assert timed_out['answer'] is None and timed_out['total_tokens'] is None
    assert timed_out['seconds'] > 0
    assert report['pseudocode']['blind']['not_run'] == 1
    assert 'Ghidra' in report['pseudocode']['details'][0]['blind']['reason']


def test_loopback_validation_cannot_be_bypassed_by_model_copy():
    def unexpected(_request):
        pytest.fail('An unvalidated non-loopback URL reached the transport.')

    config = _CONFIG.model_copy(update={'base_url': 'http://example.invalid'})
    with pytest.raises(ValueError, match='loopback'):
        asyncio.run(submit_task(_task(), config, transport=httpx.MockTransport(unexpected)))


def test_parse_error_keeps_usage_and_does_not_create_an_answer():
    result = asyncio.run(submit_task(
        _task(), _CONFIG, transport=httpx.MockTransport(lambda _: _message('{broken')),
    ))
    assert result.status == 'parse_error'
    assert result.answer is None
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (123, 21, 144)


def test_repair_wire_data_is_independent_from_private_gold_and_runs_at_most_once():
    def execute(case):
        received = []

        def backend(request):
            received.append(json.loads(request.content))
            result = _answer(-6, 'made-up-citation') if len(received) == 1 else _answer(13, 'layout')
            return _message(json.dumps(result))

        result = asyncio.run(run_bridge(
            [case], _CONFIG, modes=('cards',), repair=True, transport=httpx.MockTransport(backend),
        ))['modes']['cards']
        return result, received

    hidden, requests = execute(_case(value='PRIVATE-GOLD', citation='layout'))
    exact, same_requests = execute(_case(value=13, citation='layout', family='other-private-family'))
    assert requests == same_requests
    blind, repair = requests
    for secret in ('PRIVATE-GOLD', 'private-family', 'private-group', 'private-task-id'):
        assert secret not in json.dumps(requests)
    assert blind['max_tokens'] == repair['max_tokens'] == _CONFIG.max_output_tokens
    assert blind['seed'] == repair['seed']
    blind_user = json.loads(blind['messages'][1]['content'])
    assert 'disassembly' not in blind_user
    repair_user = json.loads(repair['messages'][1]['content'])
    assert repair_user['task'] == blind_user
    assert repair_user['feedback'] == [{'category': 'citation_scope', 'slot': 'result'}]
    assert repair_user['previous_answer']['paths'][0]['claims'][0]['value'] == -6
    assert hidden['blind']['exact_answers'] == hidden['repair']['exact_answers'] == 0
    assert exact['blind']['exact_answers'] == 0
    assert exact['repair']['exact_answers'] == exact['repair_delta']['became_exact'] == 1


@pytest.mark.parametrize('paths', [[], [{'input': 3, 'claims': []}],
                                  [{'input': 99, 'claims': _claims(1, 'ret')}],
                                  [{'input': 3, 'claims': _claims(1, 'ret') * 2}]])
def test_format_failures_are_rejected_even_if_the_server_ignores_the_schema(paths):
    received = []

    def backend(request):
        received.append(json.loads(request.content))
        return _message(json.dumps({'paths': paths}))

    scores = asyncio.run(run_bridge(
        [_case()], _CONFIG, modes=('raw',), repair=True, transport=httpx.MockTransport(backend),
    ))['modes']['raw']
    assert len(received) == 1
    schema = received[0]['response_format']['json_schema']['schema']
    assert schema['properties']['paths']['minItems'] == schema['properties']['paths']['maxItems'] == 1
    fields = schema['properties']['paths']['prefixItems'][0]['properties']
    assert fields['input'] == {'const': 3}
    assert fields['claims'] == {'$ref': '#/$defs/claims'}
    claims = schema['$defs']['claims']
    assert claims['minItems'] == claims['maxItems'] == 1
    assert claims['prefixItems'] == [{'$ref': '#/$defs/claim-0'}]
    assert all(row['properties']['slot'] == {'const': 'result'}
               for row in schema['$defs']['claim-0']['anyOf'])
    assert scores['blind']['status'] == {'format_error': 1}
    assert scores['blind']['scored'] == scores['repair']['attempted'] == 0


@pytest.mark.parametrize('fail_second', [False, True])
def test_split_requests_preserve_input_order_and_completed_prefix(fail_second):
    received = []
    inputs = [11, -2]
    task = _task(inputs=inputs, slots=[{'id': f'register-{i}', 'kind': 'register'}
                                     for i in range(4)])

    def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        received.append(user['inputs'])
        if len(received) == 2 and fail_second:
            return _message('{"paths":[]}')
        return _message(json.dumps({'paths': [
            {'input': n, 'claims': [
                {'slot': s['id'], 'value': n, 'mode': 'inferred', 'citations': ['ret']}
                for s in user['slots']]} for n in user['inputs']]}))

    got = asyncio.run(submit_task(task, _CONFIG, transport=httpx.MockTransport(backend)))
    assert received == [[11], [-2]] and got.requests_planned == 2
    if fail_second:
        assert got.status == 'partial' and got.request_statuses == ('ok', 'format_error')
        assert [p.input for p in got.answer.paths] == [11]
    else:
        assert got.status == 'ok' and [p.input for p in got.answer.paths] == inputs
        assert [[c.slot for c in p.claims] for p in got.answer.paths] == [
            [s.id for s in task.slots]] * 2
    assert got.total_tokens == 288


def test_overwide_single_path_merges_slot_chunks_without_inventing_claims():
    task = _task(slots=[{'id': f'r-{i}', 'kind': 'register'} for i in range(11)])
    widths = []

    def backend(request):
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        widths.append(len(user['slots']))
        return _message(json.dumps({'paths': [{'input': 3, 'claims': [
            {**_claims(i, 'ret')[0], 'slot': s['id']} for i, s in enumerate(user['slots'])
        ]}]}))

    got = asyncio.run(submit_task(task, _CONFIG, transport=httpx.MockTransport(backend)))
    assert len(widths) == 2 and sum(widths) == 11
    assert got.status == 'ok' and got.request_statuses == ('ok', 'ok')
    assert [c.slot for c in got.answer.paths[0].claims] == [s.id for s in task.slots]


@pytest.mark.parametrize(('mode', 'value', 'gap', 'citations', 'issue'), [
    ('unknown', 'unknown', 'body.inner', ['ret'], 'invalid_gap'),
    ('unknown', None, 'body.invented', ['ret'], 'invalid_gap'),
    ('unknown', None, None, ['ret'], 'invalid_gap'),
    ('unknown', None, 'body.inner', [], 'unsupported_claim'),
    ('inferred', 42, 'body.inner', ['ret'], 'invalid_gap'),
    ('inferred', 42, None, ['ret', 'ret'], 'citation_scope'),
    ('inferred', 42, None, ['fn.inner'], 'citation_scope'),
    ('known', 42, None, ['ret'], 'not_recorded'),
    ('unknown', None, 'body.inner', ['ret'], None),
    ('inferred', -3, None, ['ret'], None),
])
def test_grounding_rejects_invalid_citations_and_gap_encodings(
    mode, value, gap, citations, issue,
):
    task = _task(withheld={'body.inner': 'The body of inner is not supplied.'})
    answer = _answer(value, 'ret')
    answer['paths'][0]['claims'][0].update(mode=mode, gap=gap, citations=citations)
    got = asyncio.run(submit_task(
        task, _CONFIG, transport=httpx.MockTransport(lambda _: _message(json.dumps(answer))),
    ))
    assert (got.status, got.reason) == (('grounding_error', issue) if issue else ('ok', None))
    assert got.answer.paths[0].claims[0].value == value


def test_wide_omission_request_preserves_prefix_within_wire_budget():
    slots = ['key', 'first', 'second', 'third', 'result', 'buffer', 'arg', 'branch', 'calls']
    listing = '\n'.join(f' {i:x}: mov eax,ecx' for i in range(0x10, 0x86))
    task = _task(
        disassembly=f'10 <entry>:\n{listing}\n 86: ret',
        withheld={'body.middle': 'The body of middle is not supplied.'},
        slots=[{'id': slot, 'kind': 'register',
                'description': 'Signed state for this step of the caller.'} for slot in slots],
    )

    def backend(request):
        # A reachable backend confirms the task and grammar fit inside the request cap.
        user = json.loads(json.loads(request.content)['messages'][1]['content'])
        claims = [{'slot': slot['id'], 'mode': 'unknown', 'value': None,
                   'gap': 'body.middle', 'citations': ['ret']} for slot in user['slots']]
        for claim, value in zip(claims, (3, -7), strict=False):
            claim.update(value=value, mode='inferred', gap=None)
        return _message(json.dumps({'paths': [{'input': 3, 'claims': claims}]}))

    config = _CONFIG.model_copy(update={'max_output_tokens': 768})
    got = asyncio.run(submit_task(task, config, transport=httpx.MockTransport(backend)))
    assert got.status == 'ok' and got.request_statuses == ('ok',)
    claims = got.answer.paths[0].claims
    assert [(c.mode, c.value, c.gap) for c in claims] == [
        ('inferred', 3, None), ('inferred', -7, None),
        *[('unknown', None, 'body.middle')] * 7,
    ]


def test_recorded_observation_and_resolved_null_are_valid_together():
    task = _task(
        evidence=[{'id': 'record', 'kind': 'recorded', 'text': 'Observed result: 1'},
                  {'id': 'proposal', 'kind': 'card', 'text': 'Proposed result: 1'}],
        slots=[{'id': 'result', 'kind': 'outcome'}, {'id': 'mismatch', 'kind': 'trace_audit'}],
    )
    answer = {'paths': [{'input': 3, 'claims': [
        {'slot': 'result', 'mode': 'known', 'value': 1, 'citations': ['record']},
        {'slot': 'mismatch', 'mode': 'inferred', 'value': None, 'citations': ['record', 'proposal']},
    ]}]}
    got = asyncio.run(submit_task(
        task, _CONFIG, transport=httpx.MockTransport(lambda _: _message(json.dumps(answer))),
    ))
    assert got.status == 'ok'
    assert got.answer.paths[0].claims[1].mode == 'inferred'
    assert got.answer.paths[0].claims[1].value is None


def test_gold_mismatch_alone_does_not_trigger_feedback_on_a_blind_answer():
    def backend(request):
        assert 'previous_answer' not in request.content.decode()
        return _message(json.dumps(_answer(9, 'layout')))

    report = asyncio.run(run_bridge(
        [_case(value='PRIVATE-GOLD', citation='layout')], _CONFIG, modes=('cards',), repair=True,
        transport=httpx.MockTransport(backend),
    ))['modes']['cards']
    assert report['blind']['exact_answers'] == 0
    assert report['repair']['attempted'] == 0
    assert report['details'][0]['repair']['reason'] == 'No public-evidence diagnostics.'


def test_view_specific_citations_are_scored_without_changing_the_gold_answer():
    received = []
    case = _case(value=23, citation='layout')

    def backend(request):
        received.append(json.loads(request.content))
        return _message(json.dumps(_answer(23, 'layout')))

    modes = ('raw', 'cards', 'combined', 'intermediate', 'missing')
    report = asyncio.run(run_bridge(
        [case], _CONFIG, modes=modes, transport=httpx.MockTransport(backend),
    ))['modes']
    assert len(received) == 3
    for mode, envelope in zip(modes[:3], received, strict=True):
        assert envelope['messages'][1]['content'] == prompt_for(case.task, mode)
        assert envelope['max_tokens'] == _CONFIG.max_output_tokens
        assert report[mode]['blind']['partial_slot_accuracy'] == 1
    assert report['raw']['blind']['exact_answers'] == 0
    assert report['raw']['blind']['failure_categories']['citation_error'] == 1
    assert report['cards']['blind']['exact_answers'] == report['combined']['blind']['exact_answers'] == 1
    assert report['intermediate']['blind']['not_run'] == report['missing']['blind']['not_run'] == 1


def test_static_cross_function_paths_preserve_order_and_compare_counterfactuals():
    code = (
        '@10 <stage_first>:\n@10: mov eax,ecx\n@12: add eax,0x2\n@15: ret\n\n'
        '@20 <fixture_entry>:\n@20: call @10 <stage_first>\n@25: sub eax,0x1\n@28: ret'
    )
    symbols = ['fn.fixture_entry', 'fn.stage_first']
    evidence = [{'kind': 'static', 'id': f'fn.{block.split("<")[1].split(">")[0]}', 'text': block}
                for block in code.split('\n\n')]

    def case(view, inputs):
        task = Task.model_validate({
            'id': view, 'track': 'cross-function', 'architecture': 'x86-64', 'inputs': inputs,
            'entry': 'fixture_entry', 'disassembly': code, 'evidence': evidence,
            'slots': [{'id': 'first', 'kind': 'helper_return'}, {'id': 'result', 'kind': 'outcome'}],
        })
        answer = Answer.model_validate({'paths': [{'input': n, 'claims': [
            {'slot': 'first', 'value': n + 2, 'mode': 'inferred', 'citations': symbols},
            {'slot': 'result', 'value': n + 1, 'mode': 'inferred', 'citations': symbols},
        ]} for n in inputs]})
        return Case(task=task, reference=answer, family='cross', group='pair', view=view)

    cases = [case('intact', [4, 9]), case('reversed', [9, 4]), case('counterfactual', [7, 2])]
    report = asyncio.run(run_bridge(cases, modes=('static', 'rules')))['modes']
    static = report['static']['blind']
    assert static['exact_answers'] == 3
    assert static['controls']['reversed']['invariant_pairs'] == 1
    assert static['controls']['counterfactual']['invariant_pairs'] == 0
    assert static['controls']['counterfactual']['both_exact_pairs'] == 1
    assert report['rules']['blind']['not_run'] == 3
