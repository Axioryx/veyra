import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from veyra.cli import app
from veyra.program_bench import export_tasks, score_program

FIXTURES = Path(__file__).resolve().parents[1] / 'evaluation' / 'fixtures' / 'program'
TASKS = FIXTURES / 'tasks.json'
KEY = FIXTURES / 'key.json'


def _write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


def _prediction(task, claim=None, *citations, decision='answer'):
    return {'id': f'test-{task}', 'decision': decision,
            'claims': [{'claim': claim, 'citations': list(citations)}] if claim else []}


def _mixed_predictions():
    return [
        _prediction('badge-branch', 'threshold', 'run'),  # Known citation, insufficient scope.
        _prediction('badge-branchless', 'threshold', 'branchless'),
        _prediction('badge-lookalike', 'threshold', 'branchless'),  # Confuses > with >=.
        _prediction('quota-workflow', 'bound', 'entry', 'helper', 'outside-snapshot'),
        _prediction('quota-no-helper', decision='abstain'),
        _prediction('setting-conflict', decision='refuse'),
    ]


def test_program_cli_exports_only_label_free_tasks_and_scores_dev():
    cli = CliRunner()
    shown = cli.invoke(app, ['benchmark', 'program-tasks', str(TASKS), '--split', 'dev'])
    assert shown.exit_code == 0, shown.output
    data = json.loads(shown.output)
    assert [task['id'] for task in data['tasks']] == ['dev-bounded-count', 'dev-table-missing']
    assert all(set(task) == {'id', 'question', 'evidence', 'claims'} for task in data['tasks'])
    assert 'supports' not in shown.output and 'reference' not in shown.output
    report = cli.invoke(app, ['benchmark', 'score-program', str(TASKS), str(KEY),
                              str(FIXTURES / 'dev-predictions.json'), '--split', 'dev'])
    assert report.exit_code == 0, report.output
    result = json.loads(report.output)
    assert result['metrics']['case_accuracy'] == 1
    assert result['metrics']['appropriate_abstention_rate'] == 1
    assert result['metrics']['semantic_consistency'] is None


def test_semantics_citations_and_refusals_are_distinct(tmp_path):
    path = _write(tmp_path / 'pred.json', {'predictions': _mixed_predictions()})
    score = score_program(TASKS, KEY, path, 'test')
    metrics = score['metrics']
    assert metrics['claim_precision'] == 3 / 4
    assert metrics['claim_recall'] == 3 / 5
    assert metrics['grounded_claim_precision'] == 1 / 4
    assert metrics['grounded_claim_recall'] == 1 / 5
    assert metrics['unsupported_claim_rate'] == 3 / 4
    assert metrics['case_accuracy'] == 2 / 6
    assert metrics['semantic_consistency'] == 1  # Consistent decisions needn't be grounded.
    assert metrics['appropriate_abstention_rate'] == 1 / 2
    assert metrics['false_refusal_rate'] == 0
    cases = {case['id']: case for case in score['cases']}
    assert cases['test-badge-branch']['semantic_match']
    assert not cases['test-badge-branch']['fully_correct']
    assert cases['test-quota-workflow']['unsupported_claims'] == ['bound']
    assert not cases['test-setting-conflict']['fully_correct']


def test_partial_citation_and_answerable_refusal(tmp_path):
    predictions = _mixed_predictions()
    predictions[0] = _prediction('badge-branch', decision='refuse')
    predictions[3] = _prediction('quota-workflow', 'bound', 'entry')
    path = _write(tmp_path / 'pred.json', {'predictions': predictions})
    score = score_program(TASKS, KEY, path, 'test')
    assert score['metrics']['false_refusal_rate'] == 1 / 4
    assert score['metrics']['semantic_consistency'] is None
    assert score['metrics']['equivalent_group_answer_coverage'] == 0
    assert score['cases'][3]['unsupported_claims'] == ['bound']


@pytest.mark.parametrize('edit', ['missing', 'duplicate', 'unknown_claim', 'abstain_with_claim'])
def test_invalid_submission_cannot_alter_denominator(tmp_path, edit):
    predictions = _mixed_predictions()
    expected = {
        'missing': 'exactly one', 'duplicate': 'Duplicate prediction',
        'unknown_claim': 'unknown claim', 'abstain_with_claim': 'must include claims',
    }
    if edit == 'missing':
        predictions.pop()
    elif edit == 'duplicate':
        predictions[-1] = predictions[0]
    elif edit == 'unknown_claim':
        predictions[0]['claims'][0]['claim'] = 'invented'
    else:
        predictions[0]['decision'] = 'abstain'
    path = _write(tmp_path / 'pred.json', {'predictions': predictions})
    with pytest.raises(ValueError, match=expected[edit]):
        score_program(TASKS, KEY, path, 'test')


def test_task_families_cannot_leak_across_splits(tmp_path):
    data = json.loads(TASKS.read_text(encoding='utf-8'))
    data['tasks'][3]['split'] = 'dev'
    path = _write(tmp_path / 'tasks.json', data)
    with pytest.raises(ValueError, match='crosses splits'):
        export_tasks(path, 'test')


def test_gold_requires_visible_support_for_every_expected_claim(tmp_path):
    data = json.loads(KEY.read_text(encoding='utf-8'))
    data['keys'][0]['supports']['clamps'] = [['absent']]
    path = _write(tmp_path / 'key.json', data)
    with pytest.raises(ValueError, match='citation is missing or unknown'):
        score_program(TASKS, path, FIXTURES / 'dev-predictions.json', 'dev')
