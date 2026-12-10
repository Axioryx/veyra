import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from veyra import dataset, evidence, investigation, reporting, storage
from veyra.llm import ModelConfig, ModelError

FIXTURES = Path(__file__).resolve().parents[1] / 'evaluation' / 'fixtures'
CUTOFF = datetime(2026, 1, 1, 10, tzinfo=UTC)


def test_model_response_keeps_failed_case_resumable(tmp_path):
    path = tmp_path / 'model.sqlite3'
    with storage.connect(path) as db:
        storage.ingest(db, evidence.load_native(FIXTURES / 'intelligence.jsonl'))
        ident = storage.scope(db, 'domain', 'example.invalid', 'demo-case', CUTOFF, 10)

    def call(citation):
        def respond(request):
            assert request.url.path == '/api/chat'
            assert b'example.invalid' not in request.content and b'demo-case' not in request.content
            payload = {'disposition': 'suspected', 'evidence_ids': [citation],
                       'summary': 'A limited archive association merits review.'}
            return httpx.Response(200, json={
                'done': True, 'done_reason': 'stop',
                'message': {'role': 'assistant', 'content': json.dumps(payload)},
            })
        return httpx.MockTransport(respond)

    with pytest.raises(ModelError), storage.connect(path) as db:
        investigation.draft(db, ident, config=ModelConfig(), transport=call('3'))
    with storage.connect(path) as db:
        assert storage.investigation(db, ident)['state'] == 'scoped'
        result = investigation.draft(db, ident, config=ModelConfig(), transport=call('1'))
        assert result['evidence_ids'] == ['1']
    with storage.connect(path) as db:
        case = storage.investigation(db, ident)
        assert case['state'] == 'draft' and case['review'] is None
        assert reporting.report(case)['conclusion']['disposition'] == 'suspected'


def test_private_evidence_cannot_be_exported(tmp_path):
    path = tmp_path / 'private.sqlite3'
    with storage.connect(path) as db:
        inputs = evidence.load_native(FIXTURES / 'intelligence.jsonl')
        storage.ingest(db, [inputs[0].model_copy(update={'licence': 'private'})])
        ident = storage.scope(db, 'domain', 'example.invalid', 'demo-case', CUTOFF, 10)
        investigation.draft(db, ident, config=None)
        investigation.review(db, ident, 'verified', [1])
        with pytest.raises(ValueError, match='No eligible'):
            dataset.export(db, tmp_path / 'private.jsonl')
    assert not (tmp_path / 'private.jsonl').exists()


def test_hash_detection_requires_review(tmp_path):
    path = tmp_path / 'hash.sqlite3'
    digest = 'a1' * 32
    with storage.connect(path) as db:
        row = evidence.Observation(
            source='sample-ledger', source_ref='local', group_key='authorized',
            kind='sha256', value=digest, signal='monitoring', event_at=CUTOFF,
            available_at=CUTOFF,
        )
        storage.ingest(db, [row])
        ident = storage.scope(db, 'sha256', digest, 'authorized', CUTOFF, 1)
        investigation.draft(db, ident, config=None)
        with pytest.raises(ValueError, match='reviewed SHA-256'):
            reporting.yara_candidate(storage.investigation(db, ident))
        investigation.review(db, ident, 'verified', [1])
        result = reporting.yara_candidate(storage.investigation(db, ident))
    assert result['status'] == 'candidate_not_validated' and result['evidence_ids'] == ['1']
    assert f'hash.sha256(0, filesize) == "{digest}"' in result['rule']


def test_dataset_validator_detects_group_leakage(tmp_path):
    doc = dataset.Example(
        group=1, split='train', licence='CC0-1.0',
        evidence=[dataset.SignalRecord(record=1, source=1, signal='monitoring',
                                       event_seconds_before_cutoff=60,
                                       available_seconds_before_cutoff=30)],
        target=dataset.Target(disposition='suspected', citations=[1]),
    )
    duplicate = doc.model_copy(update={'split': 'test'})
    path = tmp_path / 'leak.jsonl'
    path.write_text(''.join(json.dumps({**item.model_dump(), 'messages': item.messages()}) + '\n'
                            for item in (doc, duplicate)), encoding='utf-8')
    with pytest.raises(ValueError, match='both train and test'):
        dataset.validate(path)
