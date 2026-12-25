import asyncio
import json
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import pytest
from pydantic import ValidationError

from veyra.curriculum import generate as generate_v6
from veyra.curriculum_route import MODEL, v6_answer
from veyra.curriculum_route import generate as generate_v9
from veyra.curriculum_route_archive import build_archive, validate_archive
from veyra.curriculum_route_bench import _prompts, freeze, run, score
from veyra.llm import ModelConfig


def test_v9_targets_reduce_to_v6_answers():
    """Resolving every route (and stripping audit work) must reproduce the V6 label."""
    for split in ('benchmark', 'validation'):
        # V6 and V9 shuffle with different salts, so match rows by their question.
        v6 = {}
        for r in generate_v6(split, set()):
            if r['category'] in MODEL:
                v6[r['messages'][1]['content']] = (r['category'],
                                                   json.loads(r['messages'][2]['content']))
        v9 = generate_v9(split, set())
        assert len(v6) == len(v9)
        for row in v9:
            question = row['messages'][1]['content']
            assert question in v6 and v6[question][0] == row['category']
            resolved = v6_answer(row['category'], json.loads(question),
                                 json.loads(row['messages'][2]['content']))
            assert resolved == v6[question][1]


def test_v9_archive_native_checked_and_reproducible(tmp_path):
    bench = tmp_path / 'v9bench'
    freeze(bench)
    archive = tmp_path / 'v9.zip'
    manifest = build_archive(bench, archive)
    assert manifest == validate_archive(bench, archive)
    assert manifest['version'] == 9
    assert manifest['routed'] == ['calls', 'missing']
    assert manifest['train']['rows'] == 2500 and manifest['validation']['rows'] == 250
    val, train = set(manifest['validation']['families']), set(manifest['train']['families'])
    assert val.isdisjoint(train)
    with ZipFile(archive) as z:
        worst = max(len(json.loads(line)['messages'][2]['content'])
                    for name in ('validation.jsonl', 'train.jsonl')
                    for line in z.read(name).decode().splitlines())
    assert worst < 600  # routes are far shorter than the V8 work traces


def test_v9_archive_with_answer_key_rejected(tmp_path):
    path = tmp_path / 'upload.zip'
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as z:
        for name in ['train.jsonl', 'validation.jsonl', 'manifest.json', 'key.json']:
            z.writestr(name, b'{}')
    with pytest.raises(ValueError, match='Expected only'):
        validate_archive(tmp_path, path)


def test_v9_runner_routes_and_scorer_resolves(tmp_path):
    bench = tmp_path / 'bench'
    freeze(bench)
    prompts = json.loads((bench / 'prompts.json').read_text())
    bench_rows = generate_v9('benchmark', set())
    answers = {row['messages'][1]['content']: row['messages'][2]['content'] for row in bench_rows}

    def predict(request):
        payload = json.loads(request.content)
        _system, question = payload['messages']
        assert 'family' not in question['content']
        target = answers[question['content']]
        schema = payload['response_format']['json_schema']['schema']
        assert list(schema['properties']) == schema['required'] == list(json.loads(target))
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
                              'message': {'content': target}}]})

    result = asyncio.run(run(bench / 'prompts.json', ModelConfig(provider='openai'),
                             httpx.MockTransport(predict)))
    out = tmp_path / 'answers.json'
    out.write_text(json.dumps(result))
    report = score(bench, out)
    assert report['exact'] == 100
    assert report['diagnostics']['audit_tasks'] == 20
    assert report['diagnostics']['self_consistent'] == 20
    assert report['diagnostics']['over_abstention'] == 0
    assert report['diagnostics']['mis_bound'] == 0
    assert report['diagnostics']['unsupported'] == 0

    # Over-abstention: dropping a recoverable body is a miss, not a safe refusal.
    over = next(t['id'] for t in prompts['tasks'] if t['category'] == 'calls'
                and result['answers'][t['id']]['route']['caller'] is not None)
    result['answers'][over]['route']['caller'] = None
    # Routing a body the question never supplied: the verifier refuses the null source,
    # so the answer stays correct and no number is fabricated (unsupported must be 0).
    gap = next(t['id'] for t in prompts['tasks'] if t['category'] == 'missing'
               and result['answers'][t['id']]['route']['second'] is None
               and json.loads(t['question'])['second'] is None)
    result['answers'][gap]['route']['second'] = {'regs': {'ecx': '@first'}}
    out.write_text(json.dumps(result))
    report = score(bench, out)
    assert report['exact'] == 99  # only the over-abstention costs a task
    assert report['diagnostics']['over_abstention'] == 1
    assert report['diagnostics']['routed_over_gap'] == 1
    assert report['diagnostics']['unsupported'] == 0

    result['answers'][gap]['route']['second'] = {'regs': {'ecx': 'not-a-source'}}
    out.write_text(json.dumps(result))
    with pytest.raises(ValidationError):
        score(bench, out)


def test_v9_frozen_prompts_pinned(tmp_path):
    bench = tmp_path / 'bench'
    freeze(bench)
    rows = generate_v9('benchmark', set())
    prompts = _prompts(rows)
    bad = json.loads((bench / 'prompts.json').read_text())
    bad['tasks'][0]['question'] = '{}'
    (bench / 'prompts.json').write_text(json.dumps(bad))
    sub = tmp_path / 'sub.json'
    sub.write_text(json.dumps({'challenge': prompts['challenge'], 'model': 'm', 'seconds': 0.0,
                   'answers': {t['id']: json.loads(r['messages'][2]['content'])
                               for t, r in zip(prompts['tasks'], rows, strict=True)}}))
    with pytest.raises(ValueError, match='Frozen V9 prompts'):
        score(bench, sub)
