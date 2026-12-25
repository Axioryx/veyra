import json
import shutil
import sys
from collections import Counter
from hashlib import sha256

import pytest

from veyra.bridge_compiled_examples import export_compiled_examples
from veyra.bridge_contract import Case


@pytest.mark.skipif(sys.platform != 'win32' or not (shutil.which('gcc') and shutil.which('objdump')),
                    reason='requires native Windows x64 MinGW and objdump')
def test_compiled_catalog_preserves_pe_witnesses_and_keeps_opaque_bodies_out_of_tasks(tmp_path):
    output = tmp_path / 'development-pe'
    manifest = export_compiled_examples(output)
    payload = (output / 'examples.jsonl').read_bytes()
    rows = [json.loads(line) for line in payload.splitlines()]
    assert manifest['sha256'] == sha256(payload).hexdigest()
    assert manifest['rows'] == len(rows) == 36 and manifest['native_counterfactuals'] == 108
    assert Counter(row['phase'] for row in rows) == {'first': 12, 'middle': 12, 'final': 12}

    binaries = set()
    for artifact in manifest['artifacts']:
        path = output / artifact['directory'] / artifact['binary']
        with path.open('rb') as binary:
            assert binary.read(2) == b'MZ'
            binary.seek(0)
            digest = sha256(binary.read()).hexdigest()
        assert digest == artifact['binary_sha256']
        binaries.add(digest)
    assert len(binaries) == 9

    final = {}
    for row in rows:
        case = Case.model_validate(row['case'])
        path, = case.reference.paths
        missing, = case.task.withheld
        symbol = missing.removeprefix('body.')
        assert f'<{symbol}>: [function body withheld]' in case.task.disassembly
        assert not any(e.id == f'fn.{symbol}' for e in case.task.evidence)
        anchor, = [e for e in case.task.evidence if e.id == 'gap']
        assert f'{anchor.address}: {anchor.text}' in case.task.disassembly
        for claim in path.claims:
            values = {w[claim.slot] for w in row['witnesses']}
            if claim.mode == 'inferred':
                assert values == {claim.value}
            else:
                assert len(values) == 3 and claim.citations == ['gap'] and claim.gap == missing
        if row['phase'] == 'final':
            final[path.input] = path.claims[-1]
    assert final[-17].value == -19 and final[-17].mode == 'inferred'
    assert final[-16].value is None and final[-16].mode == 'unknown'

    with pytest.raises(FileExistsError):
        export_compiled_examples(output)
    assert (output / 'examples.jsonl').read_bytes() == payload
