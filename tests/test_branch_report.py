import asyncio
import json

import httpx
import pytest
from typer.testing import CliRunner

from veyra.branch_bench import _mask_transform
from veyra.branch_report import build_branch_report
from veyra.cli import app
from veyra.llm import ModelConfig

_TEXT = '''@100 <process_input>:
@100: sub rsp,0x28
@104: call @200 <transform_input>
@109: mov ecx,eax
@10b: call @300 <should_report>
@110: test eax,eax
@112: jne @120 <process_input+0x20>
@114: xor eax,eax
@116: add rsp,0x28
@11a: ret
@120: add rsp,0x28
@124: jmp @400 <write_report>

@200 <transform_input>:
@200: mov eax,ecx
@202: ret

@300 <should_report>:
@300: cmp ecx,0x2
@303: jl @310 <should_report+0x10>
@305: mov eax,0x0
@30a: ret
@310: mov eax,0x1
@315: ret'''


def _prompt(tmp_path, *tasks):
    path = tmp_path / 'prompts.json'
    path.write_text(json.dumps({'challenge': 'a' * 64, 'instructions': 'Look at disassembly.',
                                'tasks': [{'id': f'task-{i}', 'disassembly': text, 'inputs': [1, 2]}
                                          for i, text in enumerate(tasks, 1)]}), encoding='utf-8')
    return path


def test_report_resolves_inverted_caller_and_bounds_claims(tmp_path):
    inverted = _TEXT.replace('jne @120', 'je @120')
    path = _prompt(tmp_path, _TEXT, inverted, _mask_transform(_TEXT))
    json_path, md_path = (tmp_path / name for name in ('out.json', 'out.md'))
    result = CliRunner().invoke(app, ['benchmark', 'branch', 'report', str(path), str(json_path),
                                     '--markdown', str(md_path)])
    assert result.exit_code == 0, result.output
    normal, swapped, masked = json.loads(json_path.read_text(encoding='utf-8'))['tasks']
    assert [r['finding'] for r in normal['findings']] == [
        'reaches_write_report', 'returns_without_write_report',
    ]
    assert [r['finding'] for r in swapped['findings']] == [
        'returns_without_write_report', 'reaches_write_report',
    ]
    cards = {row['kind']: row for row in normal['findings'][0]['evidence']}
    assert cards['callee_return']['eax'] == 1
    assert cards['caller_jump']['jump'] == '@112' and cards['caller_jump']['taken'] is True
    assert cards['terminal']['address'] == '@124'
    assert [(r['finding'], r['basis']) for r in masked['findings']] == [('unknown', 'helper_missing')]*2
    md = md_path.read_text(encoding='utf-8')
    assert 'not an observed file write' in md
    assert 'transform_input body unavailable' in md


def test_unsupported_caller_path_retains_the_return_but_not_an_outcome(tmp_path):
    path = _prompt(tmp_path, _TEXT.replace('jmp @400 <write_report>', 'call @400 <other>'))
    first, second = asyncio.run(build_branch_report(path))['tasks'][0]['findings']
    assert first['finding'] == 'unknown' and first['basis'] == 'unsupported_path'
    assert any(e['kind'] == 'callee_return' and e['eax'] == 1 for e in first['evidence'])
    assert first['evidence'][-1]['kind'] == 'gap'
    assert second['finding'] == 'returns_without_write_report'


@pytest.mark.parametrize('defect', ['observed_write', 'cross_input', 'unavailable'])
def test_model_proposals_are_checked_without_replacing_findings(tmp_path, defect):
    path = _prompt(tmp_path, _TEXT)

    def respond(request):
        payload = json.loads(request.content)
        document = json.loads(payload['messages'][1]['content'])
        assert 'tools' not in payload and set(document) == {'id', 'inputs'}
        assert 'disassembly' not in payload['messages'][1]['content']
        if defect == 'unavailable':
            return httpx.Response(503)
        claims = []
        first_ids = [c['id'] for c in document['inputs'][0]['cards'] if c['kind'] != 'callee_cmp']
        for i, row in enumerate(document['inputs']):
            own_ids = [c['id'] for c in row['cards'] if c['kind'] != 'callee_cmp']
            finding = 'reaches_write_report' if i == 0 else 'returns_without_write_report'
            claims.append({'input': row['input'], 'finding': finding, 'basis': 'caller_path',
                           'evidence_ids': own_ids})
        if defect == 'observed_write':
            claims[1]['finding'] = 'observed_write'
        else:
            claims[1]['evidence_ids'] = first_ids
        answer = {'id': document['id'], 'claims': claims}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps(answer),
        }}]})

    config = ModelConfig(provider='openai', base_url='http://127.0.0.1:8000', model='test')
    report = asyncio.run(build_branch_report(path, config, httpx.MockTransport(respond)))
    a, b = report['tasks'][0]['findings']
    assert a['finding'] == 'reaches_write_report' and b['finding'] == 'returns_without_write_report'
    if defect == 'unavailable':
        assert a['model_explanation']['status'] == b['model_explanation']['status'] == 'unavailable'
    else:
        assert a['model_explanation']['status'] == 'accepted'
        assert b['model_explanation']['status'] == 'rejected'
