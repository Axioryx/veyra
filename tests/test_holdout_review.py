"""Tests for the Phase 4 holdout independent-review workflow.

Build a tiny frozen holdout by hand (no native toolchain) in the same byte
layout freeze_holdout writes, then exercise loading, mechanical QA, packet
digests and the sign-off accept/reject/bind paths."""

import json

import pytest
from pydantic import ValidationError

from veyra.bridge_contract import Case
from veyra.bridge_suite import _rows, _sha, encoded
from veyra.bridge_verify import score_case
from veyra.holdout_review import (
    PROTOCOL,
    SignOff,
    _body_leaked,
    bind_signoff,
    build_packets,
    load_frozen,
    mechanical_checks,
    signoff_template,
    validate_signoff,
)

DISASM = ('@10 <entry>:\n@10: mov eax,ecx\n@12: call @30 <helper_a>\n@17: add eax,0x2\n@1a: ret\n'
          '\n@30 <helper_a>:\n@30: lea eax,[rcx+0x1]\n@33: ret')
STUB = ('@10 <entry>:\n@10: mov eax,ecx\n@12: call @30 <helper_a>\n@17: add eax,0x2\n@1a: ret\n'
        '\n@30 <helper_a>:')  # body removed, bare label stub


def _case(family, *, withhold):
    task = {
        'id': f'{family}.intact' if not withhold else f'{family}.missing-helper_a',
        'track': 'cross-function', 'architecture': 'x86-64', 'inputs': [-3, 2],
        'disassembly': STUB if withhold else DISASM,
        'evidence': [{'id': f'i{a}', 'kind': 'instruction', 'address': f'@{a}', 'text': text}
                     for a, text in [('10', 'mov eax,ecx'), ('12', 'call @30 <helper_a>'),
                                     ('17', 'add eax,0x2')]],
        'slots': [{'id': k, 'kind': kind} for k, kind in (
            ('route', 'helper'), ('helped', 'helper_return'), ('result', 'outcome'))],
        'symbols': {'helpers': ['helper_a']},
    }
    if withhold:
        task['withheld'] = {'body.helper_a': 'The body of helper_a is not supplied.'}

    def path(x):
        helped = None if withhold else x + 1
        result = None if withhold else x + 3
        rows = [
            {'slot': 'route', 'value': 'helper_a', 'mode': 'inferred',
             'citations': ['i12'], 'symbols': ['helper_a']},
            {'slot': 'helped', 'value': helped,
             'mode': 'unknown' if withhold else 'inferred',
             'citations': ['i12'], 'gap': 'body.helper_a' if withhold else None, 'symbols': []},
            {'slot': 'result', 'value': result,
             'mode': 'unknown' if withhold else 'inferred',
             'citations': ['i12'] if withhold else ['i17'],
             'gap': 'body.helper_a' if withhold else None, 'symbols': []},
        ]
        return {'input': x, 'claims': rows}

    return Case.model_validate({'family': family, 'task': task, 'view': task['id'].split('.', 1)[1],
                                'group': family, 'reference': {'paths': [path(x) for x in task['inputs']]}})


@pytest.fixture
def suite(tmp_path):
    cases = [_case('alpha', withhold=False), _case('beta', withhold=True)]
    for case in cases:  # the references must score exact, as the freeze requires
        assert score_case(case, case.reference)['exact']
    root = tmp_path / 'holdout-slice'
    (root / 'holdout').mkdir(parents=True)
    (root / 'holdout' / 'tasks.jsonl').write_bytes(_rows(c.task.model_dump() for c in cases))
    (root / 'holdout' / 'key.jsonl').write_bytes(
        _rows({'id': c.task.id, **c.model_dump(exclude={'task'})} for c in cases))
    for case in cases:
        dest = root / 'artifacts' / 'holdout' / case.family
        dest.mkdir(parents=True)
        for name, body in (('fixture.c', b'int f(int x){return x;}\n'),
                           ('disassembly.txt', case.task.disassembly.encode()),
                           ('observations.json', b'{}\n')):
            (dest / name).write_bytes(body)
    files = {p.relative_to(root).as_posix(): _sha(p.read_bytes())
             for p in sorted(root.rglob('*')) if p.is_file()}
    manifest = {'format': 1, 'protocol': PROTOCOL, 'task_count': len(cases),
                'files': files, 'challenge': _sha(encoded(files))}
    (root / 'manifest.json').write_bytes(json.dumps(manifest, indent=2, sort_keys=True).encode())
    return root


def _accepted(root):
    template = signoff_template(root)
    tasks = [dict(t, key_correct=True, body_unrecoverable=True,
                  gap_label_correct=True, citations_sufficient=True) for t in template['tasks']]
    return SignOff.model_validate(dict(template, reviewer='r', independent=True,
                                       relationship='no prior contact with the author', tasks=tasks))


# --- body-leak heuristic -----------------------------------------------------

def test_body_leak_distinguishes_stub_from_instructions():
    assert _body_leaked('helper_a', DISASM) is True       # instructions present
    assert _body_leaked('helper_a', STUB) is False         # bare call-target label
    assert _body_leaked('absent', DISASM) is False         # symbol not present


# --- integrity ---------------------------------------------------------------

def test_load_frozen_accepts_clean_suite(suite):
    manifest = load_frozen(suite)
    assert manifest['protocol'] == PROTOCOL and manifest['task_count'] == 2


def test_load_frozen_rejects_tampered_file(suite):
    tasks = suite / 'holdout' / 'tasks.jsonl'
    tasks.write_bytes(tasks.read_bytes() + b' ')
    with pytest.raises(ValueError, match='Changed frozen holdout artifact'):
        load_frozen(suite)


def test_load_frozen_rejects_wrong_protocol(suite):
    path = suite / 'manifest.json'
    manifest = json.loads(path.read_bytes())
    manifest['protocol'] = 'bridge-v7'
    path.write_bytes(json.dumps(manifest).encode())
    with pytest.raises(ValueError, match='non-holdout freeze manifest'):
        load_frozen(suite)


# --- packets + mechanical QA -------------------------------------------------

def test_packets_clean_and_digests_deterministic(suite):
    first, second = build_packets(suite), build_packets(suite)
    assert first['mechanical_qa']['clean'] and first['task_count'] == 2
    assert {p['id']: p['packet_digest'] for p in first['packets']} == \
           {p['id']: p['packet_digest'] for p in second['packets']}
    kinds = {p['kind'] for p in first['packets']}
    assert kinds == {'intact', 'abstain'}


def test_mechanical_check_flags_dangling_citation(suite):
    case = _case('alpha', withhold=False)
    case.reference.paths[0].claims[0].citations = ['i99']
    issues = mechanical_checks(case)['issues']
    assert any('not a visible evidence id' in i for i in issues)


def test_mechanical_check_flags_wrong_gap_label(suite):
    case = _case('beta', withhold=True)
    case.reference.paths[0].claims[1].gap = 'body.nonexistent'
    issues = mechanical_checks(case)['issues']
    assert any('is not a withheld body' in i for i in issues)


# --- sign-off validation -----------------------------------------------------

def test_signoff_accepts_complete_independent_review(suite):
    result = validate_signoff(suite, _accepted(suite))
    assert result['accepted'] and not result['problems']


def test_signoff_rejects_non_independent(suite):
    signoff = _accepted(suite).model_copy(update={'independent': False})
    result = validate_signoff(suite, signoff)
    assert not result['accepted']
    assert any('independence' in p for p in result['problems'])


def test_signoff_rejects_stale_challenge(suite):
    signoff = _accepted(suite).model_copy(update={'challenge': '0' * 64})
    assert any('stale' in p for p in validate_signoff(suite, signoff)['problems'])


def test_signoff_rejects_failed_check(suite):
    signoff = _accepted(suite)
    signoff.tasks[0].key_correct = False
    assert any('not passed' in p for p in validate_signoff(suite, signoff)['problems'])


def test_signoff_rejects_incomplete_coverage(suite):
    signoff = _accepted(suite)
    signoff.tasks = signoff.tasks[:1]
    assert any('not reviewed' in p for p in validate_signoff(suite, signoff)['problems'])


def test_signoff_rejects_changed_packet_digest(suite):
    signoff = _accepted(suite)
    signoff.tasks[0].packet_digest = 'f' * 64
    assert any('digest changed' in p for p in validate_signoff(suite, signoff)['problems'])


# --- binding -----------------------------------------------------------------

def test_bind_writes_review_and_refuses_overwrite(suite):
    summary = bind_signoff(suite, _accepted(suite))
    assert summary['bound'] and (suite / 'review.json').exists()
    record = json.loads((suite / 'review.json').read_bytes())
    assert record['bound_challenge'] == load_frozen(suite)['challenge']
    assert record['review_digest'] == _sha(encoded(record['review']))
    with pytest.raises(FileExistsError):
        bind_signoff(suite, _accepted(suite))


def test_bind_refuses_rejected_signoff(suite):
    signoff = _accepted(suite).model_copy(update={'independent': False})
    with pytest.raises(ValueError, match='Sign-off rejected'):
        bind_signoff(suite, signoff)
    assert not (suite / 'review.json').exists()


def test_signoff_model_forbids_unknown_fields(suite):
    template = signoff_template(suite)
    with pytest.raises(ValidationError):
        SignOff.model_validate(dict(template, surprise=1))
