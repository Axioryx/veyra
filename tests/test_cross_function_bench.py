import asyncio
import json

import httpx
import pytest
from typer.testing import CliRunner

from veyra.cli import app
from veyra.cross_function_bench import (
    prepare_cross_function,
    run_cross_function,
    score_cross_function,
)
from veyra.llm import ModelConfig


def _write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


@pytest.fixture
def capture(tmp_path):
    listing = (
        '10 <first>:\n 10: mov eax,ecx\n 12: ret\n\n'
        '20 <left>:\n 20: lea eax,[rcx+0x7]\n 23: ret\n\n'
        '30 <right>:\n 30: lea eax,[rcx-0x1]\n 33: ret\n\n'
        '40 <mix>:\n 40: call 10 <first>\n 45: ret\n\n'
        '50 <entry>:\n 50: call 40 <mix>\n 55: mov ecx,eax\n 57: test eax,eax\n'
        ' 59: js 20 <left>\n 5b: jmp 30 <right>'
    )
    return _write(tmp_path / 'capture.json', {
        'version': 1, 'toolchain': 'test', 'cases': [{
            'family': 'negative-route', 'binary_sha256': '1' * 64, 'omitted': 'left',
            'disassembly': listing, 'observations': [
                {'input': -2, 'first': -2, 'route': 'left', 'routed': 5, 'result': 5},
                {'input': 4, 'first': 4, 'route': 'right', 'routed': 3, 'result': 3},
            ],
        }],
    })


@pytest.fixture
def submission(tmp_path, capture):
    prompts = tmp_path / 'prompts.json'
    result = CliRunner().invoke(app, ['benchmark', 'cross-function', 'prepare', str(capture),
                                      str(prompts)])
    assert result.exit_code == 0, result.output

    def respond(request):
        system, user = json.loads(request.content)['messages']
        task = json.loads(user['content'])
        assert set(task) == {'disassembly', 'inputs'}
        assert 'negative-route' not in system['content'] + user['content']
        assert 'js 20 <left>' in task['disassembly']
        assert '30 <right>:' in task['disassembly']
        visible = '20 <left>:' in task['disassembly']
        assert ('rcx+0x7' in task['disassembly']) == visible
        value = 5 if visible else None
        body = {'predictions': [
            {'first': -2, 'route': 'left', 'routed': value, 'result': value},
            {'first': 4, 'route': 'right', 'routed': 3, 'result': 3},
        ]}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
                                                     'message': {'content': json.dumps(body)}}]})

    return asyncio.run(run_cross_function(prompts, ModelConfig(provider='openai'),
                                          httpx.MockTransport(respond)))


def test_abstention_is_local_to_the_path_and_dependent_values(tmp_path, capture, submission):
    path = _write(tmp_path / 'answers.json', submission)
    report = score_cross_function(capture, path)
    assert report['exact_pairs'] == 2
    blocked, control = submission['answers'][1]['predictions']
    blocked['routed'] = 5  # Lucky guess; still not supported by the shown evidence.
    control['result'] = None
    report = score_cross_function(capture, _write(path, submission))
    assert report['exact_pairs'] == 0
    assert report['by_view']['blocked']['result'] == 1
    assert report['by_view']['blocked']['exact'] == 0
    assert report['by_view']['irrelevant_omission']['result'] == 0
    assert report['by_view']['intact']['exact'] == 2


def test_right_result_with_wrong_route_fails_pair(tmp_path, capture, submission):
    submission['answers'][0]['predictions'][0]['route'] = 'right'
    report = score_cross_function(capture, _write(tmp_path / 'answers.json', submission))
    assert report['by_view']['intact']['result'] == 2
    assert report['by_view']['intact']['exact'] == 1
    assert report['exact_pairs'] == 1


@pytest.mark.parametrize('defect', ['duplicate', 'changed_key', 'changed_prompt'])
def test_rejects_unmatched_runs(tmp_path, capture, submission, defect):
    if defect == 'duplicate':
        submission['answers'].append(submission['answers'][0])
    elif defect == 'changed_key':
        data = json.loads(capture.read_text())
        data['cases'][0]['observations'][0]['first'] = 42
        _write(capture, data)
    else:
        submission['prompts_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='exactly one|challenge'):
        score_cross_function(capture, _write(tmp_path / 'answers.json', submission))


def test_requires_one_control_and_one_blocked_path(capture):
    data = json.loads(capture.read_text())
    data['cases'][0]['observations'][0]['route'] = 'right'
    with pytest.raises(ValueError, match='opposite routes'):
        prepare_cross_function(_write(capture, data))
