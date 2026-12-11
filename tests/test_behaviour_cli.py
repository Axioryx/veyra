import json
from pathlib import Path

from typer.testing import CliRunner

from veyra.cli import app


def _store(path: Path, doc: dict):
    path.write_text(json.dumps(doc), encoding='utf-8')


def test_behaviour_cli_freezes_and_scores_a_revision(tmp_path):
    private = tmp_path / 'private.json'
    prompts = tmp_path / 'prompts.json'
    predictions = tmp_path / 'predictions.json'
    revealed = tmp_path / 'revealed.json'
    revisions = tmp_path / 'revisions.json'
    _store(private, {'version': 1, 'toolchain': 'test toolchain', 'cases': [{
        'id': 'threshold-o0', 'family': 'threshold', 'variant': 'o0', 'binary_sha256': 'a' * 64,
        'assembly': 'cmp ecx, 5', 'visible': {'input': 3, 'outcome': 'no_write'},
        'target_input': 7, 'held_out': {'input': 7, 'outcome': 'write'},
    }]})
    cli = CliRunner()

    def run(command, *paths, expected=0):
        result = cli.invoke(app, ['benchmark', 'behaviour', command, *map(str, paths)])
        assert result.exit_code == expected, result.output or repr(result.exception)
        return result.output

    run('prepare', private, prompts)
    public_json = prompts.read_text(encoding='utf-8')
    public = json.loads(public_json)
    assert 'target-run' not in [e['id'] for e in public['tasks'][0]['evidence']]
    assert 'held_out' not in public_json
    assert 'Destination already exists' in run('prepare', private, prompts, expected=1)
    assert prompts.read_text(encoding='utf-8') == public_json
    row = {'id': 'threshold-o0', 'decision': 'no_write', 'citations': ['static']}
    _store(predictions, {'challenge': public['challenge'], 'predictions': [row]})
    run('reveal', private, predictions, revealed)
    reveal = json.loads(revealed.read_text(encoding='utf-8'))
    assert reveal['predictions'] == [row]
    assert reveal['challenge'] != public['challenge']
    assert 'target-run' in [e['id'] for e in reveal['tasks'][0]['evidence']]
    _store(revisions, {'challenge': reveal['challenge'], 'predictions': [
        {**row, 'decision': 'write', 'citations': ['target-run']},
    ]})
    report = json.loads(run('score', private, revealed, revisions))
    assert report['counts']['wrong_predictions'] == 1
    assert report['counts']['corrected_wrong_predictions'] == 1
    assert report['counts']['trace_grounded_revisions'] == 1
