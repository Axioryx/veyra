import os
import platform
import re
import sys
from pathlib import Path

import pytest

from veyra.behaviour_lab import _report_outcome, capture


def test_report_outcome_checks_the_fresh_directory_and_exact_marker(tmp_path):
    written = tmp_path / 'written'
    untouched = tmp_path / 'untouched'
    written.mkdir()
    untouched.mkdir()
    (written / 'report.txt').write_bytes(b'Veyra lab report\n')

    assert _report_outcome(written) == 'write'
    assert _report_outcome(untouched) == 'no_write'


@pytest.mark.parametrize('content', [b'', b'Veyra lab report\r\n', b'Veyra lab report\nextra'])
def test_unexpected_report_content_is_not_a_confirmed_outcome(tmp_path, content):
    (tmp_path / 'report.txt').write_bytes(content)
    with pytest.raises(ValueError, match='exact lab marker'):
        _report_outcome(tmp_path)


def test_report_path_must_be_a_regular_file(tmp_path):
    (tmp_path / 'report.txt').mkdir()
    with pytest.raises(ValueError, match='regular file'):
        _report_outcome(tmp_path)


@pytest.mark.skipif(
    sys.platform != 'win32' or platform.machine().lower() not in {'amd64', 'x86_64'},
    reason='Fixture executables require Windows x64',
)
def test_capture_compiles_and_runs_both_paths_in_each_variant():
    for name in ('gcc.exe', 'objdump.exe'):
        if not any((Path(path) / name).is_file() for path in os.get_exec_path() if path):
            pytest.skip(f'{name} is absent from PATH')

    captured = capture()
    assert captured['version'] == 1
    assert 'x86_64-w64-mingw32' in captured['toolchain']
    assert 'GNU objdump' in captured['toolchain']
    cases = {case['id']: case for case in captured['cases']}
    assert len(cases) == len(captured['cases']) == 8
    for family, visible, outcomes in (
        ('gate', {'input': 5, 'outcome': 'no_write'}, {10: 'write', 12: 'no_write'}),
        ('budget', {'input': 17, 'outcome': 'write'}, {15: 'no_write', 18: 'write'}),
    ):
        hashes = {}
        for variant in ('o0', 'o2'):
            for target, outcome in outcomes.items():
                case = cases[f'{family}-{variant}-target-{target}']
                assert case['family'] == family
                assert case['variant'] == variant
                assert re.fullmatch(r'[0-9a-f]{64}', case['binary_sha256'])
                assert hashes.setdefault(variant, case['binary_sha256']) == case['binary_sha256']
                assert case['visible'] == visible
                assert case['target_input'] == target
                assert case['held_out'] == {'input': target, 'outcome': outcome}
                assert all(f'<{symbol}>:' in case['assembly']
                           for symbol in ('main', 'process_input', 'write_report'))
                assert 'file format' not in case['assembly']
                assert 'Disassembly of section' not in case['assembly']
                if family == 'budget':
                    assert '<report_units>:' in case['assembly']
                    assert re.search(r'\bcall\s+[^\n]+<report_units>', case['assembly'])
        assert hashes['o0'] != hashes['o2']
