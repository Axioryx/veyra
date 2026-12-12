import asyncio
import hashlib
import json

import httpx
import pytest
from typer.testing import CliRunner

from veyra.cli import app
from veyra.disassembly_report import build_disassembly_report
from veyra.llm import ModelConfig

_ASM = '''
calibration.exe:     file format pei-x86-64

Disassembly of section .text:

0000000140001000 <choose_recording>:
   140001000: sub rsp,0x28
   140001004: call 140001040 <fold_reading>
   140001009: mov ecx,eax
   14000100b: call 140001050 <scale_reading>
   140001010: cmp eax,0xc
   140001013: jle 140001020 <choose_recording+0x20>
   140001015: add rsp,0x28
   140001019: jmp 140001060 <save_measurement>
   140001020: add rsp,0x28
   140001024: ret

0000000140001040 <fold_reading>:
   140001040: lea eax,[rcx+0x1]
   140001043: ret

0000000140001050 <scale_reading>:
   140001050: lea eax,[rcx*2+0x0]
   140001057: ret

0000000140001060 <save_measurement>:
   140001060: ret
'''


def _fixture(tmp_path, text=_ASM):
    path = tmp_path / 'program.asm'
    path.write_text(text, encoding='utf-8')
    return path


def _observed(path, sha=None):
    trace = path.with_name('recorded.json')
    trace.write_text(json.dumps({
        'listing_sha256': sha or hashlib.sha256(path.read_bytes()).hexdigest(),
        'entry': 'choose_recording', 'target': 'save_measurement',
        'observations': [{'input': 8, 'effect': 'not_observed'}],
    }), encoding='utf-8')
    return trace


def test_cli_reports_scoped_reachability_separately_from_recorded_effect(tmp_path):
    listing = _fixture(tmp_path)
    trace = _observed(listing)  # Deliberate discrepancy: reaching an edge need not write the file.
    out, markdown = (tmp_path / name for name in ('report.json', 'report.md'))
    res = CliRunner().invoke(app, ['analyze', 'disassembly', str(listing), str(out), '--entry',
                                   'choose_recording', '--target', 'save_measurement', '--input',
                                   '8', '--input', '3', '--observations', str(trace), '--markdown',
                                   str(markdown)])
    assert res.exit_code == 0, res.output
    report = json.loads(out.read_text(encoding='utf-8'))
    yes, no = report['findings']
    assert yes['finding'] == 'reaches_target' and yes['supplied_observation'] == 'not_observed'
    assert yes['citations'] == ['@140001013', '@140001019']
    assert [e['eax'] for e in yes['evidence'] if e['kind'] == 'return'] == [9, 18]
    assert no['finding'] == 'returns_without_target' and no['supplied_observation'] is None
    assert 'not observed' in markdown.read_text(encoding='utf-8')


@pytest.mark.parametrize(('text', 'blocker'), [
    (_ASM[:_ASM.index('0000000140001040')] + _ASM[_ASM.index('0000000140001050'):], 'unavailable'),
    (_ASM.replace('lea eax,[rcx+0x1]', 'bswap eax'), 'outside the verifier subset'),
    (_ASM.replace('call 140001040 <fold_reading>', 'call rax'), 'indirect'),
    (_ASM.replace('add rsp,0x28\n   140001024', 'add rsp,0x10\n   140001024'), 'stack state'),
])
def test_unresolved_path_does_not_prove_unreachability(tmp_path, text, blocker):
    listing = _fixture(tmp_path, text)
    result = asyncio.run(build_disassembly_report(listing, 'choose_recording', 'save_measurement', [3]))
    row, = result['findings']
    assert row['finding'] == 'unknown'
    assert blocker in row['evidence'][-1]['detail']


@pytest.mark.parametrize(('setup', 'operation', 'jump', 'reaches'), [
    ('mov eax,ecx', 'cmp eax,0x1', 'jns', (True, False, True)),
    ('mov eax,ecx', 'cmp eax,0x1', 'js', (False, True, False)),
    ('mov eax,ecx', 'test eax,eax', 'js', (True, True, False)),
    ('mov eax,ecx', 'test rax,rax', 'jns', (True, True, True)),
    ('movsxd rax,ecx', 'test rax,rax', 'jns', (False, False, True)),
])
def test_sign_branch_uses_width_limited_flags(tmp_path, setup, operation, jump, reaches):
    listing = _fixture(tmp_path, f'''
sample.exe:     file format pei-x86-64

Disassembly of section .text:

0000000140001000 <route_sample>:
   140001000: {setup}
   140001003: {operation}
   140001007: {jump} 140001010 <route_sample+0x10>
   140001009: ret
   140001010: jmp 140001040 <record_sample>

0000000140001040 <record_sample>:
   140001040: ret
''')
    report = asyncio.run(build_disassembly_report(
        listing, 'route_sample', 'record_sample', [-(1 << 31), -1, 1],
    ))
    for row, taken in zip(report['findings'], reaches, strict=True):
        assert row['finding'] == ('reaches_target' if taken else 'returns_without_target')
        assert row['citations'] == ['@140001007', '@140001010' if taken else '@140001009']
        assert row['evidence'][0]['taken'] is taken


def test_observation_cannot_be_rebound_to_another_listing(tmp_path):
    listing = _fixture(tmp_path)
    trace = _observed(listing, '1' * 64)
    with pytest.raises(ValueError, match='do not match'):
        asyncio.run(build_disassembly_report(listing, 'choose_recording', 'save_measurement', [8],
                                             observations=trace))


@pytest.mark.parametrize('mode', ['evidence', 'disassembly'])
def test_local_review_does_not_see_native_markers_or_override_proof(tmp_path, mode):
    listing = _fixture(tmp_path)
    trace = _observed(listing)

    def respond(request):
        payload = json.loads(request.content)
        user = json.loads(payload['messages'][1]['content'])
        assert 'tools' not in payload and 'observation' not in payload['messages'][1]['content']
        assert ('cards' in user) == (mode == 'evidence')
        assert ('disassembly' in user) == (mode == 'disassembly')
        answer = {'claims': [{'input': 8, 'finding': 'returns_without_target',
                              'citations': ['@140001013', '@140001019']}]}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps(answer),
        }}]})

    config = ModelConfig(provider='openai', base_url='http://127.0.0.1:8000', model='test')
    row, = asyncio.run(build_disassembly_report(
        listing, 'choose_recording', 'save_measurement', [8], observations=trace, mode=mode,
        config=config, transport=httpx.MockTransport(respond),
    ))['findings']
    assert row['finding'] == 'reaches_target' and row['supplied_observation'] == 'not_observed'
    assert row['model_review']['status'] == 'rejected'


@pytest.mark.parametrize('include_completed', [True, False])
def test_evidence_review_distinguishes_blocked_and_completed_paths(tmp_path, include_completed):
    listing = _fixture(tmp_path, '''
sample.exe:     file format pei-x86-64

Disassembly of section .text:

0000000140001000 <route_sample>:
   140001000: test ecx,ecx
   140001002: je 140001010 <route_sample+0x10>
   140001004: call 140001030 <absent_helper>
   140001009: jmp 140001040 <record_sample>
   140001010: cmp ecx,0x1
   140001013: jne 140001016 <route_sample+0x16>
   140001015: ret
   140001016: ret

0000000140001040 <record_sample>:
   140001040: ret
''')

    def respond(request):
        payload = json.loads(request.content)
        cards = json.loads(payload['messages'][1]['content'])['cards']
        claims_schema = payload['response_format']['json_schema']['schema']['properties']['claims']
        assert claims_schema['minItems'] == claims_schema['maxItems'] == len(cards)
        claims = []
        for card in cards if include_completed else cards[:1]:
            stop = card['stop']
            branch = card['last_branch']
            claims.append({
                'input': card['input'],
                'finding': 'unknown' if stop['kind'] == 'blocked' else 'returns_without_target',
                'citations': ([branch['address']] if branch else []) + [stop['address']],
            })
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps({'claims': claims}),
        }}]})

    config = ModelConfig(provider='openai', base_url='http://127.0.0.1:8000', model='test')
    blocked, completed = asyncio.run(build_disassembly_report(
        listing, 'route_sample', 'record_sample', [1, 0],
        mode='evidence', config=config, transport=httpx.MockTransport(respond),
    ))['findings']
    if not include_completed:
        assert blocked['finding'] == 'unknown' and completed['finding'] == 'returns_without_target'
        assert blocked['model_review'] == completed['model_review'] == {'status': 'invalid_inputs'}
        return
    assert blocked['model_review']['claim'] == {
        'input': 1, 'finding': 'unknown', 'citations': ['@140001004'],
    }
    assert completed['model_review']['claim'] == {
        'input': 0, 'finding': 'returns_without_target', 'citations': ['@140001013', '@140001016'],
    }
    assert [e['address'] for e in completed['evidence'] if e['kind'] == 'branch'] == [
        '@140001002', '@140001013',
    ]
    assert blocked['model_review']['status'] == completed['model_review']['status'] == 'accepted'


def test_branchless_evidence_review_cites_only_the_terminal(tmp_path):
    listing = _fixture(tmp_path, '''
sample.exe:     file format pei-x86-64

Disassembly of section .text:

0000000140001000 <route_sample>:
   140001000: jmp 140001040 <record_sample>

0000000140001040 <record_sample>:
   140001040: ret
''')

    def respond(request):
        payload = json.loads(request.content)
        card, = json.loads(payload['messages'][1]['content'])['cards']
        branch = card['last_branch']
        claim = {
            'input': card['input'], 'finding': 'reaches_target',
            'citations': ([branch['address']] if branch else []) + [card['stop']['address']],
        }
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps({'claims': [claim]}),
        }}]})

    config = ModelConfig(provider='openai', base_url='http://127.0.0.1:8000', model='test')
    row, = asyncio.run(build_disassembly_report(
        listing, 'route_sample', 'record_sample', [0],
        mode='evidence', config=config, transport=httpx.MockTransport(respond),
    ))['findings']
    assert row['model_review']['status'] == 'accepted'
    assert row['model_review']['claim']['citations'] == ['@140001000']
