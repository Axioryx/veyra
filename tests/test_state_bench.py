import asyncio
import json

import httpx
import pytest
from typer.testing import CliRunner

from veyra.cli import app
from veyra.llm import ModelConfig
from veyra.state_bench import prepare_state, run_state, score_state
from veyra.state_controls import _operands, prepare_controls, run_controls, score_controls


def _write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


@pytest.fixture
def capture(tmp_path):
    listing = (
        '@10 <process_input>:\n@10: call @20 <transform_input>\n@15: mov ecx,eax\n'
        '@17: call @30 <should_report>\n@1a: test eax,eax\n@1c: je @1f\n'
        '@1d: call @40 <write_report>\n@1f: ret\n\n'
        '@20 <transform_input>:\n@20: mov eax,ecx\n@21: imul eax,ecx\n@24: ret\n\n'
        '@30 <should_report>:\n@30: cmp ecx,0x7\n@33: jl @39\n'
        '@35: mov eax,0x0\n@38: ret\n@39: mov eax,0x1\n@3b: ret'
    )
    runs = [{'input': x, 'steps': {'@20': x, '@21': x*x, '@24': x*x},
             'taken': x == 2, 'write': x == 2} for x in (2, 4)]
    builds = [{'family': 'private-square', 'variant': v, 'runs': runs,
               'binary_sha256': v[-1] * 64, 'disassembly': listing} for v in ('o0', 'o2')]
    return _write(tmp_path / 'capture.json', {'version': 1, 'builds': builds,
                                             'toolchain': 'test', 'debugger': 'test'})


@pytest.fixture
def submission(tmp_path, capture):
    prompts = tmp_path / 'prompts.json'
    result = CliRunner().invoke(app, ['benchmark', 'state', 'prepare', str(capture), str(prompts)])
    assert result.exit_code == 0, result.output

    def respond(request):
        payload = json.loads(request.content)
        task = json.loads(payload['messages'][1]['content'])
        assert set(task) == {'disassembly', 'inputs', 'checkpoints'}
        assert 'private-square' not in request.content.decode()
        visible = 'imul' in task['disassembly']
        slots = ['@20 eax', '@21 eax', 'RET eax'] if visible else ['RET eax']
        assert task['checkpoints'] == slots
        schema = payload['response_format']['json_schema']['schema']
        values = schema['$defs']['_Prediction']['properties']['values']
        assert values['minItems'] == values['maxItems'] == len(slots)
        body = {'predictions': [
            {'values': [x, x*x, x*x], 'taken': x == 2, 'write': x == 2} if visible else
            {'values': [None], 'taken': None, 'write': None} for x in task['inputs']
        ]}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
                                                     'message': {'content': json.dumps(body)}}]})

    return asyncio.run(run_state(prompts, ModelConfig(provider='openai'),
                                 httpx.MockTransport(respond)))


def test_first_error_despite_correct_return_and_reversed_inputs(tmp_path, capture, submission):
    submission['answers'][1]['predictions'][0]['values'][1] = 7
    report = score_state(capture, _write(tmp_path / 'answers.json', submission))
    assert report['groups']['complete']['returned'] == 8
    assert report['groups']['complete']['trace_exact'] == 7
    assert report['both_orders_exact'] == report['both_optimisations_exact'] == 3
    assert report['order_changed'] == 1
    row = report['details'][2]
    assert row['input'] == 4
    assert row['first_error'] == {'index': 2, 'address': '@21', 'op': 'imul', 'register': 'eax',
                                  'expected': 16, 'predicted': 7}


def test_forward_paths_verified_without_fallback(tmp_path, capture, submission):
    submission['answers'][0]['predictions'][0]['values'] = [None, 4, 4]
    submission['answers'][2]['predictions'][0]['write'] = True
    report = score_state(capture, _write(tmp_path / 'answers.json', submission))
    assert report['missing'] == {'inputs': 4, 'abstained': 3, 'unsupported_claims': 1}
    # The verifier now computes every forward path statically, so no answer is
    # credited through the unsupported-evidence fallback.
    assert report['fallback']['inputs'] == report['fallback']['static_correct'] == 4
    assert report['fallback']['unsupported'] == report['fallback']['recovered'] == 0
    assert report['fallback']['recovered_with_trace'] == report['fallback']['wrong_fallback'] == 0
    assert report['by_operation']['mov']['first_errors'] == 1


@pytest.mark.parametrize('defect', ['duplicate', 'slot', 'challenge', 'prompts_sha256'])
def test_reject_unmatched_run(tmp_path, capture, submission, defect):
    if defect == 'duplicate':
        submission['answers'][1] = submission['answers'][0]
    elif defect == 'slot':
        submission['answers'][0]['predictions'][0]['values'].pop()
    else:
        submission[defect] = '0' * 64
    with pytest.raises(ValueError, match='exactly one|challenge'):
        score_state(capture, _write(tmp_path / 'answers.json', submission))


def test_mismatched_native_reference_rejected(capture):
    data = json.loads(capture.read_bytes())
    data['builds'][1]['runs'][0]['write'] = False
    with pytest.raises(ValueError, match='across optimisation'):
        prepare_state(_write(capture, data))


@pytest.fixture
def controls(tmp_path, capture):
    path = _write(tmp_path / 'controls.json', prepare_controls(capture))

    def respond(request):
        system, user = json.loads(request.content)['messages']
        task = json.loads(user['content'])
        assert 'private-square' not in system['content'] + user['content']
        if 'instruction' in task:
            assert set(task) == {'instruction', 'before'}
            x = task['before']['ecx']
            if task['instruction'] == 'mov eax,ecx':
                assert task['before'] == {'ecx': x}
                body = {'value': x}
            else:
                assert task['before'] == {'ecx': x, 'eax': x}
                body = {'value': x*x}
        else:
            assert set(task) == {'inputs', 'checkpoints', 'disassembly'}
            x, = task['inputs']
            if 'imul' in task['disassembly']:
                pred = {'values': [x, 4, 0] if x == 2 else [x, 8, 16],
                        'taken': x == 2, 'write': x == 2}
            else:
                assert task['checkpoints'] == ['RET eax']
                pred = {'values': [None], 'taken': None, 'write': None}
            body = {'predictions': [pred]}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
                                                     'message': {'content': json.dumps(body)}}]})

    return asyncio.run(run_controls(path, ModelConfig(provider='openai'),
                                    httpx.MockTransport(respond)))


def test_consistency_can_both_repair_and_break_returns(tmp_path, capture, submission, controls):
    path = _write(tmp_path / 'single.json', controls)
    report = score_controls(capture, _write(tmp_path / 'pairs.json', submission), path)
    assert report['groups']['forward']['exact'] == report['groups']['reverse']['exact'] == 4
    raw = report['groups']['single']
    assert raw['conflicts'] == 4
    assert raw['fixed'] == raw['harmed'] == 2
    assert raw['exact'] == 0 and raw['projected_exact'] == 2
    assert report['by_operation']['imul']['rescued'] == 2
    assert report['missing']['single'] == {'inputs': 4, 'abstained': 4, 'claims': 0}
    assert json.loads(path.read_bytes()) == controls


@pytest.mark.parametrize('defect', ['model', 'prompts_sha256', 'operations', 'singles'])
def test_reject_incomplete_or_unmatched_controls(tmp_path, capture, submission, controls, defect):
    if defect in ('operations', 'singles'):
        controls[defect].popitem()
    else:
        controls[defect] = 'a' * 64
    with pytest.raises(ValueError, match='Incomplete|Mismatched'):
        score_controls(capture, _write(tmp_path / 'pair', submission),
                       _write(tmp_path / 'controls', controls))


def test_prestate_uses_last_observed_source_not_the_result():
    listing = ('caller\n\n@10 <transform_input>:\n@10: mov DWORD PTR [rbp+0x10],ecx\n'
               '@12: mov eax,DWORD PTR [rbp+0x10]\n@14: sub eax,0x7\n'
               '@15: lea ecx,[rax+0x2]\n@18: ret\n\ncheck')
    rows = list(_operands(listing, 3, {'@12': 3, '@14': -4, '@15': -2}))
    assert [before for _, _, before in rows] == [
        {'DWORD PTR [rbp+0x10]': 3}, {'eax': 3}, {'rax': 4294967292},
    ]
