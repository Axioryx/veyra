import json
from collections import Counter
from hashlib import sha256

import pytest

from veyra.bridge_contract import Case
from veyra.bridge_mixed_examples import export_expanded_mixed_examples, export_mixed_examples


def test_local_catalog_keeps_known_facts_and_proves_unknowns_by_counterexample(tmp_path):
    output = tmp_path / 'development-examples'
    manifest = export_mixed_examples(output)
    data = (output / 'examples.jsonl').read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    assert manifest['sha256'] == sha256(data).hexdigest()
    assert manifest['rows'] == len(rows) == 18
    assert manifest['native_counterfactuals'] == 54
    assert len(manifest['families']) == len(manifest['demonstrations']) == 3

    modes = set()
    for row in rows:
        path, = Case.model_validate(row['case']).reference.paths
        claims = {c.slot: c for c in path.claims}
        assert {c.mode for c in claims.values()} == {'inferred', 'unknown'}
        for key, claim in claims.items():
            witnessed = {record[key] for record in row['witnesses']}
            if claim.mode == 'inferred':
                assert witnessed == {claim.value}
            else:
                assert claim.value is None and len(witnessed) >= 2
        if row['phase'] == 'final':
            modes.add(claims['result'].mode)
        if row['phase'] == 'first' and path.input == -37:
            assert claims['arg'].value == -10
    assert modes == {'inferred', 'unknown'}
    with pytest.raises(FileExistsError):
        export_mixed_examples(output)
    assert (output / 'examples.jsonl').read_bytes() == data


def test_expanded_catalog_is_balanced_and_contains_signed_branch_contrasts(tmp_path):
    output = tmp_path / 'expanded'
    manifest = export_expanded_mixed_examples(output)
    data = (output / 'examples.jsonl').read_bytes()
    assert manifest['sha256'] == sha256(data).hexdigest()
    assert manifest['rows'] == 216 and manifest['native_counterfactuals'] == 1080
    assert len(manifest['families']) == 9
    grouped = Counter()
    found = {}
    for line in data.splitlines():
        row = json.loads(line)
        case = Case.model_validate(row['case'])
        path, = case.reference.paths
        grouped[row['phase'], case.family] += 1
        found[case.family, path.input] = path.claims
        assert {c.mode for c in path.claims} == {'inferred', 'unknown'}
        for c in path.claims:
            values = {w[c.slot] for w in row['witnesses']}
            if c.mode == 'inferred':
                assert values == {c.value}
            else:
                assert len(values) == 5
    assert set(grouped.values()) == {24}
    assert Counter(phase for phase, _ in grouped) == {'first': 3, 'middle': 3, 'final': 3}
    assert [(c.slot, c.mode, c.value) for c in found['demo-saved-ramp', -11]] == [
        ('delta', 'unknown', None), ('lane', 'inferred', 5),
    ]
    assert found['demo-select-prior', 8][-1].value == -1
    assert found['demo-select-prior', 9][-1].mode == 'unknown'
    assert found['demo-threshold-subtract', -1][-1].value == -23
    assert found['demo-threshold-subtract', 65][-1].mode == 'unknown'
