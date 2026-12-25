import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pytest

from veyra.bridge_checkpoint import GATE_FILE, _row_score, _threshold_failures
from veyra.bridge_contract import Answer, Case
from veyra.bridge_package import ARCHIVE, _compiled_rows, _write_package, validate_training
from veyra.bridge_suite import _rows, _sha, encoded

_TEMPLATE = Path(__file__).resolve().parents[1] / 'training' / 'veyra_branch_colab.ipynb'


def _case(family):
    return Case.model_validate({
        'family': family,
        'task': {'id': family, 'track': 'synthetic', 'architecture': 'x86-64', 'inputs': [9],
                 'pseudocode': 'argument = 9 >> 2\nreturn opaque(argument)',
                 'evidence': [{'id': 'a', 'kind': 'card', 'text': 'argument = 9 >> 2'},
                              {'id': 'g', 'kind': 'card', 'text': 'return opaque(argument)'}],
                 'withheld': {'body.opaque': 'Opaque body is withheld.'},
                 'slots': [{'id': 'arg', 'kind': 'api'}, {'id': 'ret', 'kind': 'helper_return'}]},
        'reference': {'paths': [{'input': 9, 'claims': [
            {'slot': 'arg', 'mode': 'inferred', 'value': 2, 'citations': ['a']},
            {'slot': 'ret', 'mode': 'unknown', 'value': None, 'gap': 'body.opaque',
             'citations': ['g']},
        ]}]},
    })


def _package(path, *, family='train-family'):
    plan = {'suite_challenge': 'frozen', 'excluded_family': 'stub-ledger'}
    manifest = {'version': 7, 'protocol': 'bridge-v7', 'profile': 'compiled-pilot', 'context': 4096,
                'suite_challenge': 'frozen', 'checkpoint_gate_sha256': _sha(encoded(plan)),
                'local_only_families': ['stub-ledger'],
                'updates': 2, 'save_steps': 1, 'checkpoint_candidates': [1, 2]}
    files = {}
    for split, case in [('train', _case(family)), ('validation', _case('val-family'))]:
        rows = _compiled_rows([case])
        raw = _rows(rows)
        manifest[split] = {'families': [case.family], 'rows': 1, 'categories': {'synthetic': 1},
                           'sha256': _sha(raw)}
        files[f'{split}.jsonl'] = raw
    return _write_package(path, _TEMPLATE, manifest, files, gate=plan)


def test_compiled_package_keeps_gate_local_and_models_explicit_null(tmp_path):
    path = tmp_path / 'compiled-pilot'
    _package(path)
    with ZipFile(path / ARCHIVE) as archive:
        assert set(archive.namelist()) == {'train.jsonl', 'validation.jsonl', 'manifest.json'}
        row = json.loads(archive.read('train.jsonl').splitlines()[0])
        targets = row['messages'][2]['content']
        unknown = json.loads(targets)['paths'][0]['claims'][1]
        assert list(unknown) == ['slot', 'mode', 'value', 'citations', 'gap']
        assert unknown['value'] is None
        assert (Answer.model_validate_json(targets).paths[0].claims
                == _case('train-family').reference.paths[0].claims)
    gate = path / GATE_FILE
    plan = json.loads(gate.read_bytes())
    gate.write_text(json.dumps(plan | {'suite_challenge': 'tampered'}), encoding='utf-8')
    with pytest.raises(ValueError, match='Local checkpoint gate differs'):
        validate_training(path)


def test_local_gate_family_cannot_be_packaged_as_training(tmp_path):
    with pytest.raises(ValueError, match='local-only checkpoint family'):
        _package(tmp_path / 'compiled-pilot', family='stub-ledger')


def test_promotion_requires_known_claims_unknown_claims_and_every_omission_position():
    minimum = {'known_exact': 12, 'unknown_exact': 60, 'mixed_exact_paths': 7,
               'exact_paths_per_omission': 1, 'citation_precision_percent': 95}
    totals = Counter({'known_exact': 12, 'unknown_exact': 60, 'mixed_exact_paths': 7,
                      'citations_supported': 95, 'citations_submitted': 100})
    cases = {phase: {'mixed_exact_paths': exact}
             for phase, exact in (('first', 3), ('middle', 3), ('final', 1))}
    assert not _threshold_failures(totals, cases, minimum)
    totals['known_exact'] = 0  # Blanket abstention cannot qualify.
    assert 'known_exact: 0 < 12' in _threshold_failures(totals, cases, minimum)
    totals['known_exact'] = 12
    cases['final']['mixed_exact_paths'] = 0
    assert 'final: no exact mixed path.' in _threshold_failures(totals, cases, minimum)


def test_gate_rescores_claims_instead_of_accepting_cached_metrics(monkeypatch):
    case = _case('probe')
    monkeypatch.setattr('veyra.bridge_checkpoint._projection', lambda _: (
        {'a', 'g'}, {9: {}}, {9: {'arg'}}, {9: {'arg', 'ret'}},
    ))
    dumped = case.reference.model_dump()
    row = {'assisted': {'status': 'ok', 'request_statuses': ['ok'], 'requests_planned': 1,
                        'answer': dumped},
           'mixed_probe': {'partial': {'slots_exact': 99}}}
    passed, issues = _row_score(case, row)
    assert not issues and passed['known_exact'] == passed['unknown_exact'] == 1
    dumped['paths'][0]['claims'][0].update(mode='unknown', value=None, gap='body.opaque')
    blocked, issues = _row_score(case, row)
    assert not issues and blocked['known_exact'] == blocked['mixed_exact_paths'] == 0
    assert blocked['unknown_exact'] == 1
