import asyncio
import json
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import pytest
from pydantic import ValidationError

from veyra.curriculum import generate as generate_v6
from veyra.curriculum_bench import freeze as freeze_v6
from veyra.curriculum_cot import generate as generate_v8
from veyra.curriculum_cot_archive import build_archive, validate_archive
from veyra.curriculum_cot_bench import _prompts, freeze, run, score
from veyra.llm import ModelConfig


def _strip(content: str) -> str:
    label = {k: v for k, v in json.loads(content).items() if k != 'work'}
    return json.dumps(label, separators=(',', ':'))


def test_v8_targets_reduce_to_v6_answers():
    """Stripping the work trace must reproduce the V6 label byte-for-byte."""
    for split in ('benchmark', 'validation'):
        # V6 and V8 shuffle with different salts, so match rows by their question.
        v6 = {r['messages'][1]['content']: r['messages'][2]['content']
              for r in generate_v6(split, set())}
        v8 = generate_v8(split, set())
        assert len(v6) == len(v8)
        for row in v8:
            question = row['messages'][1]['content']
            assert question in v6
            assert v6[question] == _strip(row['messages'][2]['content'])


def test_v8_archive_native_checked_and_reproducible(tmp_path):
    bench = tmp_path / 'v6bench'
    freeze_v6(bench)
    archive = tmp_path / 'v8.zip'
    manifest = build_archive(bench, archive)
    assert manifest == validate_archive(bench, archive)
    assert manifest['version'] == 8
    assert manifest['process_supervision'] == ['audit', 'calls', 'missing']
    assert manifest['train']['rows'] == 10000 and manifest['validation']['rows'] == 1000
    val, train = set(manifest['validation']['families']), set(manifest['train']['families'])
    assert val.isdisjoint(train)
    with ZipFile(archive) as z:
        worst = max(len(json.loads(line)['messages'][2]['content'])
                    for name in ('validation.jsonl', 'train.jsonl')
                    for line in z.read(name).decode().splitlines())
    assert worst < 600  # token-length headroom under the notebook cap


def test_v8_archive_with_answer_key_rejected(tmp_path):
    path = tmp_path / 'upload.zip'
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as z:
        for name in ['train.jsonl', 'validation.jsonl', 'manifest.json', 'key.json']:
            z.writestr(name, b'{}')
    with pytest.raises(ValueError, match='Expected only'):
        validate_archive(tmp_path, path)


def test_v8_runner_emits_work_and_scorer_checks_consistency(tmp_path):
    bench = tmp_path / 'bench'
    freeze(bench)
    prompts = json.loads((bench / 'prompts.json').read_text())
    bench_rows = generate_v8('benchmark', set())
    answers = {row['messages'][1]['content']: row['messages'][2]['content'] for row in bench_rows}

    def predict(request):
        payload = json.loads(request.content)
        _system, question = payload['messages']
        assert 'family' not in question['content']
        target = answers[question['content']]
        schema = payload['response_format']['json_schema']['schema']
        # work must be the first emitted field for the hidden-computation categories.
        assert list(schema['properties']) == schema['required'] == list(json.loads(target))
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
                              'message': {'content': target}}]})

    result = asyncio.run(run(bench / 'prompts.json', ModelConfig(provider='openai'),
                             httpx.MockTransport(predict)))
    out = tmp_path / 'answers.json'
    out.write_text(json.dumps(result))
    report = score(bench, out)
    assert report['exact'] == 400
    assert report['diagnostics']['cot_tasks'] == 100
    assert report['diagnostics']['self_consistent'] == 100

    # A right answer whose work no longer supports it is counted inconsistent, still exact.
    calls = next(t['id'] for t in prompts['tasks'] if t['category'] == 'calls'
                 and result['answers'][t['id']]['result'] is not None)
    result['answers'][calls]['work']['caller'][-1] += 1
    # A missing-evidence guess is penalised as an unsupported return.
    missing = next(t['id'] for t in prompts['tasks'] if t['category'] == 'missing')
    result['answers'][missing]['result'] = 0
    out.write_text(json.dumps(result))
    report = score(bench, out)
    assert report['exact'] == 399
    # Both the broken caller and the unsupported guess are caught as work-inconsistent.
    assert report['diagnostics']['self_consistent'] == 98
    assert report['diagnostics']['unsupported_returns'] == 1

    result['answers'][missing]['work'] = {'first': [1], 'second': [2], 'caller': 'x'}
    out.write_text(json.dumps(result))
    with pytest.raises(ValidationError):
        score(bench, out)


def test_v8_frozen_prompts_pinned(tmp_path):
    bench = tmp_path / 'bench'
    freeze(bench)
    rows = generate_v8('benchmark', set())
    prompts = _prompts(rows)
    bad = json.loads((bench / 'prompts.json').read_text())
    bad['tasks'][0]['question'] = '{}'
    (bench / 'prompts.json').write_text(json.dumps(bad))
    sub = tmp_path / 'sub.json'
    sub.write_text(json.dumps({'challenge': prompts['challenge'], 'model': 'm', 'seconds': 0.0,
                   'answers': {t['id']: json.loads(r['messages'][2]['content'])
                               for t, r in zip(prompts['tasks'], rows, strict=True)}}))
    with pytest.raises(ValueError, match='Frozen V8 prompts'):
        score(bench, sub)
