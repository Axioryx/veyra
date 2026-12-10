import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from veyra import dataset, evidence, storage
from veyra.cli import app
from veyra.training import read_plan

FIXTURES = Path(__file__).resolve().parents[1] / 'evaluation' / 'fixtures'


def test_investigation_review_export_and_backup(tmp_path):
    db = tmp_path / 'case.sqlite3'
    runner = CliRunner()
    backup = tmp_path / 'backup.sqlite3'
    output = tmp_path / 'dataset.jsonl'

    def run(*args, ok=True):
        result = runner.invoke(app, [*map(str, args), '--db', str(db)])
        assert (result.exit_code == 0) == ok, result.output or repr(result.exception)
        return result.output

    assert json.loads(run('init')) == {'schema': 1, 'journal': 'wal'}
    archive = FIXTURES / 'intelligence.jsonl'
    assert json.loads(run('collect', archive))['inserted'] == 3
    assert json.loads(run('collect', archive))['duplicates'] == 3
    ident = json.loads(run('investigate', 'domain', 'Example.INVALID.', 'demo-case',
                           '2026-01-01T10:00:00Z'))['id']
    assert 'scoped' in run('reports', 'list')
    assert 'requires' in run('review', ident, 'corroborated', '--cite', 1, ok=False)
    run('draft', ident)
    assert 'outside' in run('review', ident, 'corroborated', '--cite', 1, '--cite', 3, ok=False)
    assert 'two sources' in run('review', ident, 'corroborated', '--cite', 1, ok=False)
    assert 'No eligible' in run('dataset', 'export', output, ok=False)
    run('review', ident, 'corroborated', '--cite', 1, '--cite', 2)
    report = json.loads(run('reports', 'show', ident, '--format', 'json'))
    assert report['state'] == 'reviewed'
    assert report['scope']['indicator'] == 'example[.]invalid'
    assert [item['id'] for item in report['timeline']] == ['1', '2']
    assert [event['event'] for event in report['audit']] == ['scoped', 'draft', 'reviewed']
    assert report['conclusion'] == {'disposition': 'corroborated', 'evidence_ids': ['1', '2']}
    assert json.loads(run('dataset', 'export', output)) == {'examples': 1}
    serialized = output.read_text()
    assert all(item not in serialized for item in (
        'Example.INVALID', 'example.invalid', 'demo-case', 'demo-endpoint', '2026-01-01',
    ))
    assert sum(dataset.validate(output).values()) == 1
    assert 'already exists' in run('dataset', 'export', output, ok=False)
    run('backup', backup)
    with storage.connect(backup) as conn:
        assert storage.investigation(conn, ident)['state'] == 'reviewed'


def test_conflicting_archive_rolls_back(tmp_path):
    path = tmp_path / 'test.sqlite3'
    rows = evidence.load_native(FIXTURES / 'intelligence.jsonl')
    with storage.connect(path) as conn:
        assert storage.ingest(conn, rows[:1]) == 1
    conflict = rows[0].model_copy(update={'signal': 'negative_control'})
    with pytest.raises(ValueError, match='immutable'), storage.connect(path) as conn:
        storage.ingest(conn, [rows[1], conflict])
    with storage.connect(path) as conn:
        assert [item['source_ref'] for item in storage.lookup(conn, 'domain', 'example.invalid')]
        assert len(storage.lookup(conn, 'domain', 'example.invalid')) == 1


def test_threatfox_archive_is_local_and_conservative(tmp_path):
    rows = evidence.load_threatfox(FIXTURES / 'threatfox.json',
                                   available_at=datetime(2026, 1, 1, 10, tzinfo=UTC))
    assert [(r.kind, r.value, r.licence) for r in rows] == [
        ('domain', 'archived.invalid', 'private'), ('ip', '192.0.2.25', 'private'),
    ]
    bad = tmp_path / 'archive.json'
    bad.write_text('{"query_status":"no_results", "data": []}')
    with pytest.raises(ValueError, match='not a successful'):
        evidence.load_threatfox(bad, available_at=datetime(2026, 1, 1, 10, tzinfo=UTC))


def test_training_plan_rejects_incompatible_qlora(tmp_path):
    config = Path(__file__).resolve().parents[1] / 'configs' / 'training.json'
    assert read_plan(config).method == 'lora'
    invalid = tmp_path / 'training.json'
    invalid.write_text(json.dumps({**json.loads(config.read_text()), 'method': 'qlora',
                                   'device': 'cpu'}))
    with pytest.raises(ValueError, match='Invalid training plan'):
        read_plan(invalid)


def test_static_cli_requires_authorization_and_records_by_hash(tmp_path):
    runner = CliRunner()
    artifact = tmp_path / 'sample.bin'
    artifact.write_bytes(b'Harmless synthetic content')
    db = tmp_path / 'artifacts.sqlite3'
    command = ['analyze', 'sample', str(artifact), '--record', '--db', str(db)]
    rejected = runner.invoke(app, command)
    assert rejected.exit_code == 1 and not db.exists()
    accepted = runner.invoke(app, [*command, '--authorized'])
    assert accepted.exit_code == 0, accepted.output or repr(accepted.exception)
    analysis = json.loads(accepted.output)
    artifact.unlink()
    recorded = runner.invoke(app, ['analyze', 'show', analysis['hashes']['sha256'],
                                   '--db', str(db)])
    assert recorded.exit_code == 0 and json.loads(recorded.output)['analysis'] == analysis
