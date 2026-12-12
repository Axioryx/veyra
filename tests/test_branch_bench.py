import asyncio
import json
import os
import platform
import sys
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from veyra.behaviour_lab import capture_branch
from veyra.branch_bench import freeze_branch, prepare_branch, score_branch
from veyra.branch_counterfactual import (
    prepare_caller_counterfactual,
    prepare_counterfactual,
    score_caller_counterfactual,
    score_counterfactual,
)
from veyra.branch_pairs import score_pair
from veyra.branch_run import run_branch
from veyra.cli import app
from veyra.llm import ModelConfig

_ASSEMBLY = '''
0000000140001000 <process_input>:
  140001000: call 140001010 <transform_input>
  140001005: call 140001020 <should_report>
  14000100a: test eax,eax
  14000100c: jne 140001060 <write_report>

0000000140001010 <transform_input>:
  140001010: and ecx,0xf
  140001013: mov eax,ecx
  140001015: ret

0000000140001020 <should_report>:
  140001020: cmp ecx,0x4
  140001023: jbe 140001028 <should_report+0x8>
  140001025: xor eax,eax
  140001027: ret
  140001028: mov eax,0x1
  14000102d: ret

0000000140001060 <write_report>:
  140001060: ret
'''


def _write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


def _answer(task_id='branch-01'):
    return {
        'id': task_id, 'cmp_address': '@1020', 'jump_address': '@1023', 'jump_mnemonic': 'jbe',
        'predictions': [
            {'input': 21, 'operand': 5, 'taken': False, 'outcome': 'no_write'},
            {'input': 32, 'operand': 0, 'taken': True, 'outcome': 'write'},
        ],
    }


@pytest.fixture
def private_capture(tmp_path):
    return _write(tmp_path / 'capture.json', {
        'version': 1, 'toolchain': 'test toolchain', 'cases': [
            {'id': f'window-slot-o0-target-{target}', 'family': 'window-slot', 'variant': 'o0',
             'binary_sha256': '1' * 64, 'assembly': _ASSEMBLY,
             'visible': {'input': 20, 'outcome': 'write'}, 'target_input': target,
             'held_out': {'input': target, 'outcome': observed}}
            for target, observed in ((21, 'no_write'), (32, 'write'))
        ],
    })


def test_branch_cli_exports_no_run_data_and_scores_exact_claims(tmp_path, private_capture):
    runner = CliRunner()
    paths = [tmp_path / name for name in ('prompts.json', 'submission.json')]
    result = runner.invoke(app, ['benchmark', 'branch', 'prepare', str(private_capture),
                                 str(paths[0])])
    assert result.exit_code == 0, result.output
    prompt = json.loads(paths[0].read_text(encoding='utf-8'))
    task, = prompt['tasks']
    assert task['inputs'] == [21, 32]
    assert '@1020: cmp ecx,0x4' in task['disassembly']
    assert '<write_report>:' not in task['disassembly']
    assert set(task) == {'id', 'disassembly', 'inputs'}
    assert 'window-slot' not in paths[0].read_text(encoding='utf-8')
    _write(paths[1], {'challenge': prompt['challenge'], 'answers': [_answer()]})
    result = runner.invoke(app, ['benchmark', 'branch', 'score', str(private_capture),
                                 str(paths[1])])
    assert result.exit_code == 0, result.output
    result = json.loads(result.output)
    assert result['outcomes_correct'] == result['fully_supported_inputs'] == 2


def test_outcomes_alone_are_not_supported_explanations(tmp_path, private_capture):
    prompt = prepare_branch(private_capture, 'test')
    answer = _answer()
    answer['jump_address'] = '@100c'  # Cites the caller's check, not the decisive branch.
    answer['predictions'][0]['operand'] = 4
    answer['predictions'][1]['taken'] = False
    submission = _write(tmp_path / 'answers.json', {'challenge': prompt['challenge'],
                                                    'answers': [answer]})
    result = score_branch(private_capture, submission, 'test')
    assert result['outcomes_correct'] == 2
    assert result['operands_correct'] == result['directions_correct'] == 1
    assert result['citations_correct_builds'] == result['fully_supported_inputs'] == 0


@pytest.mark.parametrize(('defect', 'message'), [
    ('challenge', 'wrong challenge'), ('input', 'one prediction for each input'),
    ('observation', 'disagrees with the recorded run'),
])
def test_mismatched_references_or_submissions_fail(tmp_path, private_capture, defect, message):
    prompt = prepare_branch(private_capture, 'test')
    challenge = prompt['challenge']
    answer = _answer()
    if defect == 'challenge':
        challenge = '0' * 64
    elif defect == 'input':
        answer['predictions'][1]['input'] = 21
    else:
        capture = json.loads(private_capture.read_text(encoding='utf-8'))
        capture['cases'][0]['held_out']['outcome'] = 'write'
        _write(private_capture, capture)
    submission = _write(tmp_path / 'answers.json', {'challenge': challenge, 'answers': [answer]})
    with pytest.raises(ValueError, match=message):
        score_branch(private_capture, submission, 'test')


def _private_bundle(path, capture_path, family='private-slot'):
    capture = json.loads(capture_path.read_text(encoding='utf-8'))
    references = []
    for case in capture['cases']:
        case['family'] = family
        case['id'] = f'{family}-{case["target_input"]}'
        operand, taken, outcome = {
            21: (5, False, 'no_write'),
            32: (0, True, 'write'),
        }[case['target_input']]
        references.append({'id': case['id'], 'mnemonic': 'jbe', 'operand': operand,
                           'taken': taken, 'outcome': outcome})
    return _write(path, {'version': 1, 'capture': capture, 'references': references})


def test_private_split_requires_freeze_and_rejects_edited_key(tmp_path, private_capture):
    bundle = _private_bundle(tmp_path / 'bundle.json', private_capture)
    manifest = _write(tmp_path / 'freeze.json', freeze_branch(bundle))
    with pytest.raises(ValueError, match='requires a freeze'):
        prepare_branch(bundle, 'private')
    prompt = prepare_branch(bundle, 'private', manifest)
    assert 'private-slot' not in json.dumps(prompt)
    submission = _write(tmp_path / 'answers.json', {'challenge': prompt['challenge'],
                                                    'answers': [_answer()]})
    assert score_branch(bundle, submission, 'private', manifest)['fully_supported_inputs'] == 2
    edited = json.loads(bundle.read_text(encoding='utf-8'))
    edited['references'][0]['operand'] = 9
    _write(bundle, edited)
    with pytest.raises(ValueError, match='differs from the freeze'):
        score_branch(bundle, submission, 'private', manifest)


def test_paired_score_distinguishes_missing_evidence_from_blanket_abstention(
    tmp_path, private_capture
):
    bundle = _private_bundle(tmp_path / 'bundle.json', private_capture)
    frozen = _write(tmp_path / 'freeze.json', freeze_branch(bundle))
    runner = CliRunner()
    prompts = {}
    for condition in ('visible', 'withheld'):
        dest = tmp_path / f'{condition}.json'
        result = runner.invoke(app, ['benchmark', 'branch', 'prepare-pair', str(bundle),
                                     str(dest), '--manifest', str(frozen), '--condition', condition])
        assert result.exit_code == 0, result.output
        prompts[condition] = json.loads(dest.read_text(encoding='utf-8'))
    full, masked = (prompts[c]['tasks'][0] for c in ('visible', 'withheld'))
    assert full['inputs'] == masked['inputs']
    assert '@1010: and ecx,0xf' in full['disassembly']
    assert '@1010: and ecx,0xf' not in masked['disassembly']
    assert '@1020: cmp ecx,0x4' in masked['disassembly']
    assert prompts['visible']['challenge'] != prompts['withheld']['challenge']

    full_answer = _answer()
    withheld_answer = _answer()
    for row in withheld_answer['predictions']:
        row.update(operand=None, taken=None, outcome='abstain')
    # A guessed operand is unsupported even if it happens to match the observed value.
    withheld_answer['predictions'][1]['operand'] = 0
    entries = []
    for condition, answer in [('visible', full_answer), ('withheld', withheld_answer)]:
        entries.append(_write(tmp_path / f'{condition}-answer.json', {
            'challenge': prompts[condition]['challenge'], 'answers': [answer],
        }))
    result = runner.invoke(app, ['benchmark', 'branch', 'score-pair', str(bundle),
                                 *map(str, entries), '--manifest', str(frozen)])
    assert result.exit_code == 0, result.output
    scores = json.loads(result.output)
    assert scores['visible']['fully_supported_inputs'] == 2
    assert scores['withheld']['outcome_abstentions'] == 2
    assert scores['withheld']['unsupported_operands'] == 1
    assert scores['withheld']['grounded_abstentions'] == scores['fully_supported_pairs'] == 1
    with pytest.raises(ValueError, match='wrong challenge'):
        score_pair(bundle, frozen, *reversed(entries))


def _twin_capture(tmp_path, private_capture, *, caller=False):
    path = _private_bundle(tmp_path / 'twins.json', private_capture)
    document = json.loads(path.read_text(encoding='utf-8'))
    cases = document['capture']['cases']
    references = document['references']
    for case, reference in zip(cases[:], references[:], strict=True):
        case['variant'] = 'o0-a'
        case['assembly'] = case['assembly'].replace('140001025: xor eax,eax', '140001025: mov eax,0x0')
        other = 'no_write' if reference['outcome'] == 'write' else 'write'
        if caller:
            _, *tail = case['assembly'].strip().split('\n\n')
            inverted_test_caller = (
                '0000000140001100 <process_input>:\n'
                '  140001100: call 140001010 <transform_input>\n'
                '  140001105: call 140001020 <should_report>\n'
                '  14000110a: test eax,eax\n'
                '  14000110c: je 140001117 <process_input+0x17>\n'
                '  14000110e: jmp 140001060 <write_report>\n'
                '  140001117: ret'
            )
            case['assembly'] = '\n\n'.join([inverted_test_caller, *tail])
            flipped = case['assembly'].replace('14000110c: je', '14000110c: jne')
        else:
            flipped = case['assembly'].replace('140001025: mov eax,0x0', '140001025: mov eax,0x1')
            flipped = flipped.replace('140001028: mov eax,0x1', '140001028: mov eax,0x0')
        ident = f'{case["id"]}-b'
        cases.append({
            **case, 'id': ident, 'variant': 'o0-b', 'binary_sha256': '2' * 64, 'assembly': flipped,
            'held_out': {**case['held_out'], 'outcome': other},
        })
        references.append({**reference, 'id': ident, 'outcome': other})
    return path, document


@pytest.mark.parametrize(('mode', 'outcomes_right', 'twins_right', 'flips'), [
    ('oracle', 4, 2, 2), ('direction-shortcut', 2, 0, 0), ('wrong-flip', 0, 0, 2),
])
@pytest.mark.parametrize('caller', [False, True])
def test_counterfactual_scores_both_members_not_just_flips(
    tmp_path, private_capture, mode, outcomes_right, twins_right, flips, caller,
):
    path, document = _twin_capture(tmp_path, private_capture, caller=caller)
    _write(path, document)
    manifest = _write(tmp_path / 'freeze.json', freeze_branch(path))
    submissions = {}
    for condition in ('visible', 'withheld'):
        task_path = tmp_path / f'{condition}.json'
        result = CliRunner().invoke(app, [
            'benchmark', 'branch', 'prepare-counterfactual', str(path), str(task_path),
            '--manifest', str(manifest), '--condition', condition, *(['--caller'] if caller else []),
        ])
        assert result.exit_code == 0, result.output
        prompt = json.loads(task_path.read_text(encoding='utf-8'))
        first, second = prompt['tasks']
        assert first['inputs'] == second['inputs'] == [21, 32]
        assert set(first) == {'id', 'inputs', 'disassembly'}
        assert 'private-slot' not in task_path.read_text(encoding='utf-8')
        answers = [_answer(first['id']), _answer(second['id'])]
        for index, answer in enumerate(answers):
            for row in answer['predictions']:
                if condition == 'withheld':
                    row.update(operand=None, taken=None, outcome='abstain')
                elif (mode == 'oracle' and index == 1) or (mode == 'wrong-flip' and index == 0):
                    row['outcome'] = 'write' if row['outcome'] == 'no_write' else 'no_write'
        submissions[condition] = _write(tmp_path / f'{condition}-submission.json', {
            'challenge': prompt['challenge'], 'answers': answers,
        })
    score = score_caller_counterfactual if caller else score_counterfactual
    scores = score(path, manifest, submissions['visible'], submissions['withheld'])
    assert scores['visible']['outcomes_correct'] == outcomes_right
    assert scores['counterfactual']['both_pairs_supported'] == twins_right
    assert scores['counterfactual']['both_outcomes_correct'] == twins_right
    assert scores['counterfactual']['definite_flip'] == flips
    if caller:
        assert scores['counterfactual']['callee_return_only_ceiling'] == {
            'correct_visible_inputs': 2, 'correct_twins': 0,
        }


@pytest.mark.parametrize(('before', 'after'), [
    ('and ecx,0xf', 'and ecx,0x3'),
    ('jne 140001117', 'jne 140001119'),
    ('test eax,eax', 'test ecx,ecx'),
])
def test_caller_counterfactual_rejects_changes_other_than_inversion(
    tmp_path, private_capture, before, after,
):
    path, document = _twin_capture(tmp_path, private_capture, caller=True)
    for case in document['capture']['cases'][2:]:
        case['assembly'] = case['assembly'].replace(before, after)
    _write(path, document)
    manifest = _write(tmp_path / 'freeze.json', freeze_branch(path))
    with pytest.raises(ValueError, match='only in the caller'):
        prepare_caller_counterfactual(path, manifest, 'visible')


@pytest.mark.parametrize(('defect', 'message'), [
    ('wrong_operand', 'equal operands and jumps'), ('wrong_jcc', 'equal operands and jumps'),
    ('not_inverted', 'opposite outcomes'), ('changed_helper', 'two swapped successor moves'),
    ('missing_twin', 'exactly two builds'),
])
def test_counterfactual_rejects_uncontrolled_twins(tmp_path, private_capture, defect, message):
    path, document = _twin_capture(tmp_path, private_capture)
    if defect == 'wrong_operand':
        document['references'][2]['operand'] += 1
    elif defect == 'wrong_jcc':
        document['references'][2]['taken'] = not document['references'][2]['taken']
    elif defect == 'not_inverted':
        for case, reference in zip(document['capture']['cases'][2:], document['references'][2:]):
            outcome = 'write' if reference['outcome'] == 'no_write' else 'no_write'
            case['held_out']['outcome'] = reference['outcome'] = outcome
    elif defect == 'changed_helper':
        for case in document['capture']['cases'][2:]:
            case['assembly'] = case['assembly'].replace('and ecx,0xf', 'and ecx,0x3')
    else:
        del document['capture']['cases'][2:]
        del document['references'][2:]
    _write(path, document)
    manifest = _write(tmp_path / 'freeze.json', freeze_branch(path))
    with pytest.raises(ValueError, match=message):
        prepare_counterfactual(path, manifest, 'visible')


def test_freeze_rejects_public_family_and_duplicate_label(tmp_path, private_capture):
    bundle = _private_bundle(tmp_path / 'bundle.json', private_capture, 'window-slot')
    with pytest.raises(ValueError, match='reuses a public branch family'):
        freeze_branch(bundle)
    _private_bundle(bundle, private_capture)
    edited = json.loads(bundle.read_text(encoding='utf-8'))
    edited['references'][1]['id'] = edited['references'][0]['id']
    _write(bundle, edited)
    with pytest.raises(ValueError, match='exactly one reference'):
        freeze_branch(bundle)


@pytest.mark.parametrize('defect', [None, 'truncated', 'instruction'])
def test_loopback_runner_only_sends_the_one_exported_task(tmp_path, private_capture, defect):
    exported = prepare_branch(private_capture, 'test')
    prompts = _write(tmp_path / 'prompts.json', exported)

    def respond(request):
        assert str(request.url) == 'http://127.0.0.1:18081/v1/chat/completions'
        payload = json.loads(request.content)
        assert 'tools' not in payload
        assert json.loads(payload['messages'][1]['content']) == exported['tasks'][0]
        answer = _answer()
        if defect == 'instruction':
            answer['cmp_address'] = 'cmp ecx,0x4'
        return httpx.Response(200, json={'choices': [{
            'finish_reason': 'length' if defect == 'truncated' else 'stop',
            'message': {'content': json.dumps(answer)},
        }]})

    config = ModelConfig(provider='openai', base_url='http://127.0.0.1:18081')
    run = run_branch(prompts, config, httpx.MockTransport(respond))
    if defect:
        expected = 'Incomplete response' if defect == 'truncated' else 'structured model answer'
        with pytest.raises(ValueError, match=expected):
            asyncio.run(run)
    else:
        submission = _write(tmp_path / 'model.json', asyncio.run(run))
        assert score_branch(private_capture, submission, 'test')['fully_supported_inputs'] == 2


@pytest.mark.skipif(
    sys.platform != 'win32' or platform.machine().lower() not in {'amd64', 'x86_64'},
    reason='Fixture executables require Windows x64',
)
def test_native_capture_covers_both_outcomes_and_keeps_families_disjoint(tmp_path):
    for name in ('gcc.exe', 'objdump.exe'):
        if not any((Path(path) / name).is_file() for path in os.get_exec_path() if path):
            pytest.skip(f'{name} is absent from PATH')
    data = capture_branch()
    path = _write(tmp_path / 'native.json', data)
    dev = prepare_branch(path, 'dev')['tasks']
    test = prepare_branch(path, 'test')['tasks']
    assert sorted(sorted(row['inputs']) for row in dev) == [[8, 9], [8, 9]]
    assert sorted(sorted(row['inputs']) for row in test) == [[17, 18]] * 2 + [[21, 32]] * 2
    assert {row['family'] for row in data['cases']} == {
        'scaled-quota', 'cycle-remainder', 'window-slot',
    }
    assert all(row['held_out']['outcome'] == {
        8: 'no_write', 9: 'write', 17: 'write', 18: 'no_write', 21: 'no_write', 32: 'write',
    }[row['target_input']] for row in data['cases'])
