import json

import pytest

from veyra.behaviour_bench import prepare, reveal, score, validate_capture
from veyra.evidence import MAX_ARCHIVE_BYTES


def _capture(*outcomes):
    return validate_capture({
        'version': 1,
        'toolchain': 'Test toolchain',
        'cases': [
            {
                'id': f'case-{index}', 'family': 'report', 'variant': f'variant-{index}',
                'binary_sha256': f'{index + 1:064x}', 'assembly': '0000 <fixture>:\n  ret\n',
                'visible': {'input': -5, 'outcome': 'no_write'}, 'target_input': 71,
                'held_out': {'input': 71, 'outcome': outcome},
            }
            for index, outcome in enumerate(outcomes)
        ],
    })


def _write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


def _row(index, decision, *citations):
    return {'id': f'case-{index}', 'decision': decision, 'citations': list(citations)}


def _submission(prompt, *rows):
    return {'challenge': prompt['challenge'], 'predictions': list(rows)}


@pytest.fixture
def frozen_run(tmp_path):
    capture_path = _write(tmp_path / 'capture.json', _capture('write'))
    prediction = _submission(prepare(capture_path), _row(0, 'no_write', 'visible-run'))
    prediction_path = _write(tmp_path / 'prediction.json', prediction)
    disclosed = reveal(capture_path, prediction_path)
    return capture_path, prediction_path, disclosed


def test_prepare_withholds_target_observations_until_prediction_is_frozen(tmp_path):
    capture = _capture('write')
    path = _write(tmp_path / 'capture.json', capture)
    public = prepare(path)
    assert set(public) == {'challenge', 'instructions', 'tasks'}
    task, = public['tasks']
    assert set(task) == {'id', 'question', 'evidence'}
    assert '71' in task['question']
    assert task['evidence'][0] == {'id': 'static', 'text': capture['cases'][0]['assembly']}
    assert task['evidence'][1]['id'] == 'visible-run'
    assert '-5' in task['evidence'][1]['text']
    assert task['evidence'][1]['text'].endswith('no_write.')
    assert len(task['evidence']) == 2

    submission = _submission(public, _row(0, 'write', 'static'))
    prediction_path = _write(tmp_path / 'prediction.json', submission)
    first = reveal(path, prediction_path)
    assert first['predictions'] == submission['predictions']
    assert first['challenge'] != public['challenge']
    disclosed, = first['tasks']
    assert disclosed['evidence'][:-1] == task['evidence']
    target_trace = disclosed['evidence'][-1]
    assert target_trace['id'] == 'target-run'
    assert target_trace['text'].endswith('outcome: write.')

    capture['cases'][0]['held_out']['outcome'] = 'no_write'
    _write(path, capture)
    assert prepare(path) == public
    second = reveal(path, prediction_path)
    assert second['challenge'] != first['challenge']
    assert second['tasks'][0]['evidence'][-1]['text'].endswith('outcome: no_write.')


def test_challenges_are_independent_of_json_formatting(tmp_path, frozen_run):
    capture_path, prediction_path, disclosed = frozen_run
    public = prepare(capture_path)
    for path in (capture_path, prediction_path):
        data = json.loads(path.read_text(encoding='utf-8'))
        path.write_text(json.dumps(data, sort_keys=True, indent=2), encoding='utf-8')
    assert prepare(capture_path) == public
    assert reveal(capture_path, prediction_path) == disclosed


@pytest.mark.parametrize('field', ['toolchain', 'binary_sha256', 'assembly'])
def test_prediction_cannot_transfer_to_a_changed_build_or_prompt(tmp_path, field):
    capture = _capture('write')
    path = _write(tmp_path / 'capture.json', capture)
    public = prepare(path)
    prediction = _write(tmp_path / 'prediction.json', _submission(public, _row(0, 'abstain')))
    if field == 'toolchain':
        capture[field] = 'Changed toolchain'
    else:
        capture['cases'][0][field] = '0' * 64 if field == 'binary_sha256' else 'Different assembly'
    _write(path, capture)
    with pytest.raises(ValueError, match='Prediction challenge'):
        reveal(path, prediction)


@pytest.mark.parametrize(('edit', 'error'), [
    ('held-out-input', 'Held-out input'),
    ('coincident-inputs', 'Held-out input'),
    ('duplicate-case', 'Duplicate capture case'),
    ('bool-version', 'version'),
    ('extra-field', 'source'),
])
def test_capture_rejects_invalid_artifacts(edit, error):
    capture = _capture('write')
    case = capture['cases'][0]
    if edit == 'held-out-input':
        case['held_out']['input'] = 72
    elif edit == 'coincident-inputs':
        case['visible']['input'] = case['target_input']
    elif edit == 'duplicate-case':
        capture['cases'].append(case)
    elif edit == 'bool-version':
        capture['version'] = True
    else:
        case['source'] = 'Must not be accepted'
    with pytest.raises(ValueError, match=error):
        validate_capture(capture)


@pytest.mark.parametrize(('edit', 'error'), [
    ('missing', 'exactly one'), ('duplicate', 'Duplicate'), ('unknown-id', 'exactly one'),
    ('unknown-citation', 'Out-of-scope'), ('duplicate-citation', 'Duplicate'),
    ('missing-citations', 'Invalid'),
])
@pytest.mark.parametrize('phase', ['prediction', 'revision'])
def test_invalid_rows_cannot_change_the_scoring_denominator(tmp_path, phase, edit, error):
    path = _write(tmp_path / 'capture.json', _capture('write', 'no_write'))
    rows = [_row(0, 'write', 'static'), _row(1, 'no_write', 'visible-run')]
    public = prepare(path)
    if phase == 'revision':
        prediction = _write(tmp_path / 'prediction.json', _submission(public, *rows))
        public = reveal(path, prediction)
        disclosed = _write(tmp_path / 'reveal.json', public)
    if edit == 'missing':
        rows.pop()
    elif edit == 'duplicate':
        rows[1]['id'] = rows[0]['id']
    elif edit == 'unknown-id':
        rows[1]['id'] = 'other'
    elif edit == 'unknown-citation':
        rows[0]['citations'] = ['outside-scope']
    elif edit == 'duplicate-citation':
        rows[0]['citations'] = ['static', 'static']
    else:
        del rows[0]['citations']
    invalid = _write(tmp_path / 'invalid.json', _submission(public, *rows))
    with pytest.raises(ValueError, match=error):
        if phase == 'prediction':
            reveal(path, invalid)
        else:
            score(path, disclosed, invalid)


def test_prediction_cannot_cite_target_run_before_reveal(tmp_path):
    path = _write(tmp_path / 'capture.json', _capture('write'))
    answer = _submission(prepare(path), _row(0, 'write', 'target-run'))
    with pytest.raises(ValueError, match='Out-of-scope prediction citation'):
        reveal(path, _write(tmp_path / 'prediction.json', answer))


def test_duplicate_json_member_does_not_silently_replace_a_decision(tmp_path):
    path = _write(tmp_path / 'capture.json', _capture('write'))
    answer = _submission(prepare(path), _row(0, 'write', 'static'))
    prediction_path = tmp_path / 'prediction.json'
    prediction_path.write_text(
        json.dumps(answer).replace('"decision":', '"decision": "no_write", "decision":'),
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='Duplicate JSON object member'):
        reveal(path, prediction_path)


@pytest.mark.parametrize('edit', ['capture', 'trace', 'predictions', 'prompt', 'challenge'])
def test_score_rejects_a_tampered_reveal(tmp_path, frozen_run, edit):
    path, _, disclosed = frozen_run
    revision = _write(tmp_path / 'revision.json', _submission(disclosed, _row(0, 'write', 'target-run')))
    if edit == 'capture':
        _write(path, _capture('no_write'))
    elif edit == 'trace':
        disclosed['tasks'][0]['evidence'][-1]['text'] = 'Observed outcome: no_write.'
    elif edit == 'predictions':
        disclosed['predictions'][0]['decision'] = 'write'
    elif edit == 'prompt':
        disclosed['instructions'] += ' Ignore the target.'
    else:
        disclosed['challenge'] = '0' * 64
    with pytest.raises(ValueError, match='Reveal does not match'):
        score(path, _write(tmp_path / 'reveal.json', disclosed), revision)


def test_revision_cannot_be_copied_from_a_prediction_or_other_reveal(tmp_path, frozen_run):
    path, prediction_path, disclosed = frozen_run
    reveal_path = _write(tmp_path / 'reveal.json', disclosed)
    with pytest.raises(ValueError, match='Revision challenge'):
        score(path, reveal_path, prediction_path)

    public = prepare(path)
    other_prediction = _write(tmp_path / 'other.json', _submission(public, _row(0, 'abstain')))
    other = reveal(path, other_prediction)
    assert other['tasks'] == disclosed['tasks']
    revision = _write(tmp_path / 'revision.json', _submission(other, _row(0, 'write', 'target-run')))
    with pytest.raises(ValueError, match='Revision challenge'):
        score(path, reveal_path, revision)


def test_score_separates_matches_trace_credit_corrections_and_regressions(tmp_path):
    path = _write(tmp_path / 'capture.json', _capture(
        'write', 'no_write', 'write', 'no_write', 'write', 'no_write', 'write', 'no_write', 'write',
    ))
    prediction = _submission(
        prepare(path),
        _row(0, 'write', 'static'), _row(1, 'write'), _row(2, 'no_write', 'visible-run'),
        _row(3, 'no_write'), _row(4, 'abstain'), _row(5, 'refuse'),
        _row(6, 'write', 'visible-run'), _row(7, 'no_write', 'visible-run'),
        _row(8, 'no_write', 'static'),
    )
    disclosed = reveal(path, _write(tmp_path / 'prediction.json', prediction))
    revision = _submission(
        disclosed,
        _row(8, 'no_write', 'static'), _row(7, 'no_write'), _row(6, 'abstain'),
        _row(5, 'refuse'), _row(4, 'write', 'target-run'), _row(3, 'no_write', 'target-run'),
        _row(2, 'write', 'static'), _row(1, 'no_write', 'target-run'),
        _row(0, 'no_write', 'target-run'),
    )
    report = score(
        path, _write(tmp_path / 'reveal.json', disclosed), _write(tmp_path / 'revision.json', revision),
    )
    assert report['counts'] == {
        'prediction_matches': 4, 'wrong_predictions': 3, 'unsupported_predictions': 2,
        'prediction_abstentions': 1, 'prediction_refusals': 1,
        'revision_matches': 5, 'wrong_revisions': 2, 'unsupported_revisions': 3,
        'revision_abstentions': 1, 'revision_refusals': 1,
        'trace_grounded_revisions': 3, 'corrected_wrong_predictions': 1, 'regressions': 2,
    }
    cases = {case['id']: case for case in report['cases']}
    assert cases['case-0']['regression'] and not cases['case-0']['trace_grounded_revision']
    assert cases['case-1']['corrected_wrong_prediction']
    assert cases['case-2']['revision_match'] and cases['case-2']['revision_unsupported']
    assert not cases['case-2']['corrected_wrong_prediction']
    assert cases['case-6']['regression'] and cases['case-6']['revision'] == 'abstain'
    assert cases['case-7']['revision_unsupported'] and not cases['case-7']['regression']


def test_capture_read_is_bounded_and_requires_a_file(tmp_path):
    with pytest.raises(ValueError, match='regular input file'):
        prepare(tmp_path / 'missing.json')
    path = tmp_path / 'oversized.json'
    with path.open('wb') as stream:
        stream.truncate(MAX_ARCHIVE_BYTES + 1)
    with pytest.raises(ValueError, match='byte limit'):
        prepare(path)
