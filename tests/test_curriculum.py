import asyncio
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import pytest
from pydantic import ValidationError

from veyra.behaviour_bench import _digest
from veyra.curriculum import _trace, generate
from veyra.curriculum_archive import validate_archive
from veyra.curriculum_bench import _manifest, _prompts, run_curriculum, score_curriculum
from veyra.llm import ModelConfig

ROOT = Path(__file__).resolve().parents[1]


def test_signed_wrap_and_register_dependencies():
    assert _trace(['lea eax,[rcx+0x1]', 'sar eax,0x1', 'add eax,ecx', 'xor eax,edx'],
                  {'ecx': 2**31 - 1, 'edx': -1}) == [-2**31, -(2**30), 2**30 - 1, -(2**30)]


def test_public_splits_exclude_identical_prompts_and_entire_program_shapes():
    test = generate('benchmark', set())
    manifest = ROOT / 'evaluation/fixtures/curriculum/manifest.json'
    assert _manifest(test, _prompts(test)) == json.loads(manifest.read_bytes())
    groups = [test]
    with ZipFile(ROOT / 'training/veyra_branch_colab_inputs.zip') as z:
        for split in ('validation', 'train'):
            with z.open(split + '.jsonl') as file:
                groups.append([json.loads(line) for line in file])
    questions = set()
    shapes = set()
    for group, families in zip(groups, (20, 10, 100), strict=True):
        codes = set()
        for row in group:
            task = json.loads(row['messages'][1]['content'])
            key = _digest(task)
            assert key not in questions
            questions.add(key)
            if row['category'] == 'sequence':
                codes.add(tuple(re.sub(r'[-+]?0x[0-9a-f]+', '#', i) for i in task['instructions']))
        assert len(codes) == families
        assert shapes.isdisjoint(codes)
        shapes.update(codes)
    assert Counter(row['category'] for row in groups[-1]) == {
        'arithmetic': 2000, 'registers': 2000, 'sequence': 2000, 'branch': 1500,
        'calls': 1000, 'missing': 1000, 'audit': 500,
    }


def test_controlled_runner_excludes_labels_and_scorer_penalizes_guesses(tmp_path):
    rows = generate('benchmark', set())
    prompts = _prompts(rows)
    path = tmp_path / 'prompts.json'
    path.write_text(json.dumps(prompts))
    (tmp_path / 'manifest.json').write_text(json.dumps(_manifest(rows, prompts)))
    answers = {row['messages'][1]['content']: row['messages'][2]['content'] for row in rows}

    def predict(request):
        payload = json.loads(request.content)
        system, question = payload['messages']
        assert system['role'] == 'system' and question['role'] == 'user'
        assert 'family' not in question['content'] and 'category' not in question['content']
        target = answers[question['content']]
        schema = payload['response_format']['json_schema']['schema']
        # The model must be able to emit the same ordered fields as the training target.
        assert list(schema['properties']) == schema['required'] == list(json.loads(target))
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': target,
        }}]})

    result = asyncio.run(run_curriculum(path, ModelConfig(provider='openai'),
                                        httpx.MockTransport(predict)))
    out = tmp_path / 'answers.json'
    out.write_text(json.dumps(result))
    assert score_curriculum(tmp_path, out)['exact'] == 400
    missing = next(t['id'] for t in prompts['tasks'] if t['category'] == 'missing')
    equal = next(t['id'] for t in prompts['tasks'] if t['category'] == 'branch'
                 and json.loads(t['question'])['operand'] == json.loads(t['question'])['branch']['threshold'])
    result['answers'][missing]['result'] = 0
    result['answers'][equal]['taken'] ^= True
    out.write_text(json.dumps(result))
    score = score_curriculum(tmp_path, out)
    assert score['exact'] == 398
    assert score['diagnostics']['wrong_at_equality'] == 1
    assert score['diagnostics']['unsupported_returns'] == 1
    result['answers'][equal]['taken'] = 1
    out.write_text(json.dumps(result))
    with pytest.raises(ValidationError):
        score_curriculum(tmp_path, out)
    result['challenge'] = '0' * 64
    out.write_text(json.dumps(result))
    with pytest.raises(ValueError, match='challenge'):
        score_curriculum(tmp_path, out)
    prompts['tasks'][0]['question'] = '{}'
    path.write_text(json.dumps(prompts))
    with pytest.raises(ValueError, match='Frozen curriculum prompts'):
        score_curriculum(tmp_path, out)


def test_training_zip_with_answer_key_rejected_before_decompression(tmp_path):
    path = tmp_path / 'upload.zip'
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as z:
        for name in ['train.jsonl', 'validation.jsonl', 'manifest.json', 'key.json']:
            z.writestr(name, b'{}')
    with pytest.raises(ValueError, match='Expected only'):
        validate_archive(tmp_path, path)
