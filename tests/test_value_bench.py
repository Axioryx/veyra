import asyncio
import json

import httpx
import pytest
from typer.testing import CliRunner

from veyra.cli import app
from veyra.llm import ModelConfig
from veyra.value_bench import prepare_value, run_value, score_value


def _write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


@pytest.fixture
def reference(tmp_path):
    return _write(tmp_path / 'reference.json', {
        'version': 1, 'toolchain': 'native-test', 'binary_sha256': 'a' * 64,
        'cases': [{'id': 'value-01', 'operation': 'add', 'inputs': [2147483647, -5],
                   'expected': [-2147483648, -4],
                   'disassembly': '@00: mov eax,ecx\n@02: add eax,0x1\n@05: ret'}],
    })


def test_cli_scores_wraparound_and_abstention_without_sending_labels(tmp_path, reference):
    runner = CliRunner()
    prompts = tmp_path / 'prompts.json'
    result = runner.invoke(app, ['benchmark', 'value', 'prepare', str(reference), str(prompts)])
    assert result.exit_code == 0, result.output
    public = json.loads(prompts.read_text(encoding='utf-8'))

    def respond(request):
        request_data = json.loads(request.content)
        _, user = request_data['messages']
        task = json.loads(user['content'])
        assert set(task) == {'id', 'disassembly', 'inputs'}
        assert 'tools' not in request_data
        assert str(-2147483648) not in user['content']
        answer = {'id': task['id'], 'predictions': [
            {'input': -5, 'value': None}, {'input': 2147483647, 'value': -2147483648},
        ]}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps(answer),
        }}]})

    configuration = ModelConfig(provider='openai', base_url='http://127.0.0.1:8000', model='test')
    submission = asyncio.run(run_value(prompts, configuration, httpx.MockTransport(respond)))
    assert submission['challenge'] == public['challenge']
    answers = _write(tmp_path / 'answers.json', submission)
    result = runner.invoke(app, ['benchmark', 'value', 'score', str(reference), str(answers)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['by_operation'] == {
        'add': {'inputs': 2, 'correct': 1, 'abstained': 1},
    }


@pytest.mark.parametrize(('defect', 'error'), [
    ('unsigned', 'less than or equal'), ('duplicate', 'one prediction'),
    ('changed_reference', 'wrong challenge'),
])
def test_score_rejects_out_of_range_duplicates_or_changed_labels(tmp_path, reference, defect, error):
    challenge = prepare_value(reference)['challenge']
    rows = [{'input': 2147483647, 'value': -2147483648}, {'input': -5, 'value': -4}]
    if defect == 'unsigned':
        rows[0]['value'] = 2147483648
    elif defect == 'duplicate':
        rows[1]['input'] = rows[0]['input']
    else:
        document = json.loads(reference.read_text(encoding='utf-8'))
        document['cases'][0]['expected'][1] = 41
        _write(reference, document)
    path = _write(tmp_path / 'answer.json', {
        'challenge': challenge, 'answers': [{'id': 'value-01', 'predictions': rows}],
    })
    with pytest.raises(ValueError, match=error):
        score_value(reference, path)
