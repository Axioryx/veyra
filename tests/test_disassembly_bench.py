import hashlib
import json

import pytest
from typer.testing import CliRunner

from veyra.cli import app
from veyra.disassembly_bench import freeze_disassembly

_INTACT = '''
fixture.exe: file format pei-x86-64

Disassembly of section .text:

0000000140001000 <route_sample>:
   140001000: cmp ecx,0x2
   140001003: jne 140001010 <route_sample+0x10>
   140001005: call 140001030 <prepare_sample>
   14000100a: jmp 140001040 <record_sample>
   140001010: ret

0000000140001030 <prepare_sample>:
   140001030: mov eax,ecx
   140001032: ret

0000000140001040 <record_sample>:
   140001040: ret
'''


def _write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


@pytest.fixture
def suite(tmp_path):
    begin = _INTACT.index('0000000140001030 <prepare_sample>')
    end = _INTACT.index('0000000140001040 <record_sample>')
    family = {'id': 'sampling', 'entry': 'route_sample', 'target': 'record_sample',
              'binary_sha256': '1' * 64, 'omitted_symbol': 'prepare_sample'}
    for view, listing in [('intact', _INTACT), ('withheld', _INTACT[:begin] + _INTACT[end:])]:
        file = tmp_path / f'{view}.asm'
        file.write_text(listing, encoding='utf-8')
        family[view] = {'file': file.name, 'sha256': hashlib.sha256(file.read_bytes()).hexdigest()}
    absent = {'finding': 'returns_without_target', 'citations': ['@140001003', '@140001010']}
    family['cases'] = [
        {'input': 2, 'intact': {'finding': 'reaches_target',
                                'citations': ['@140001003', '@14000100a']},
         'withheld': {'finding': 'unknown', 'citations': ['@140001005']}},
        {'input': 3, 'intact': absent, 'withheld': absent},
    ]
    return _write(tmp_path / 'suite.json', {'version': 1, 'families': [family]})


def test_offline_benchmark_scores_gap_and_irrelevant_mask_against_oracle(tmp_path, suite):
    runner = CliRunner()
    manifest, output = (tmp_path / n for n in ('freeze.json', 'scores.json'))
    result = runner.invoke(app, ['benchmark', 'disassembly', 'freeze', str(suite), str(manifest)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ['benchmark', 'disassembly', 'run', str(suite), str(manifest),
                                 str(output)])
    assert result.exit_code == 0, result.output
    score = json.loads(output.read_text(encoding='utf-8'))
    assert score['total']['grounded'] == 4
    assert score['by_view']['withheld']['unknown_expected'] == 1
    assert score['by_view']['withheld']['grounded'] == 2


def test_scores_independent_citation_not_verifier_self_agreement(tmp_path, suite):
    data = json.loads(suite.read_text(encoding='utf-8'))
    data['families'][0]['cases'][0]['withheld']['citations'] = ['@140001003']
    _write(suite, data)
    manifest = _write(tmp_path / 'freeze.json', freeze_disassembly(suite))
    output = tmp_path / 'scores.json'
    result = CliRunner().invoke(app, ['benchmark', 'disassembly', 'run', str(suite), str(manifest),
                                     str(output)])
    assert result.exit_code == 0, result.output
    score = json.loads(output.read_text(encoding='utf-8'))
    assert score['total']['finding_correct'] == 4 and score['total']['grounded'] == 3


@pytest.mark.parametrize(('change', 'message'), [
    ('listing', 'Listing changed'), ('label', 'differs from the freeze'),
    ('path', 'Invalid disassembly benchmark suite'),
])
def test_modified_suite_is_rejected_before_scoring(tmp_path, suite, change, message):
    manifest = _write(tmp_path / 'freeze.json', freeze_disassembly(suite))
    if change == 'listing':
        path = tmp_path / 'withheld.asm'
        path.write_text(path.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    else:
        data = json.loads(suite.read_text(encoding='utf-8'))
        if change == 'label':
            data['families'][0]['cases'][0]['withheld']['citations'] = ['@140001003']
        else:
            data['families'][0]['withheld']['file'] = '../withheld.asm'
        _write(suite, data)
    result = CliRunner().invoke(app, ['benchmark', 'disassembly', 'run', str(suite), str(manifest),
                                     str(tmp_path / 'scores.json')])
    assert result.exit_code != 0 and message in result.output
