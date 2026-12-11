"""Capture static and observed behaviour of authored, local Windows fixtures."""

import hashlib
import os
import platform
import re
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import pefile

_TARGET = 'x86_64-w64-mingw32'
_REPORT_NAME = 'report.txt'
_MARKER = b'Veyra lab report\n'
_TIMEOUT_SECONDS = 15

_REPORT_SOURCE = r'''
#include <stdio.h>
#include <stdlib.h>

static __attribute__((noipa)) int write_report(void) {
    const char marker[] = "Veyra lab report\n";
    FILE *report = fopen("report.txt", "wb");
    if (report == NULL) {
        return 1;
    }
    int written = fwrite(marker, 1, sizeof(marker) - 1, report) == sizeof(marker) - 1;
    int closed = fclose(report);
    return written && closed == 0 ? 0 : 1;
}
'''

_ENTRY_SOURCE = r'''
int main(int argc, char **argv) {
    if (argc != 2) {
        return 2;
    }
    char *end;
    long input = strtol(argv[1], &end, 10);
    if (end == argv[1] || *end != '\0' || input < 0 || input > 1000) {
        return 2;
    }
    return process_input((int)input);
}
'''


@dataclass(frozen=True, slots=True)
class _Fixture:
    family: str
    source: str
    visible_input: int
    target_inputs: tuple[int, ...]
    helpers: tuple[str, ...] = ()


_FIXTURES = (
    _Fixture(
        'gate',
        '''
static __attribute__((noipa)) int process_input(int input) {
    return (input & 7) == 2 ? write_report() : 0;
}
''',
        5,
        (10, 12),
    ),
    _Fixture(
        'budget',
        '''
static __attribute__((noipa)) int report_units(int input) {
    return input / 4 * 7 + input % 4;
}

static __attribute__((noipa)) int process_input(int input) {
    return report_units(input) >= 29 ? write_report() : 0;
}
''',
        17,
        (15, 18),
        ('report_units',),
    ),
)


def _path_tool(name: str) -> Path | None:
    # Search PATH explicitly: Windows executable lookup can also search the working directory.
    for directory in os.get_exec_path():
        if directory and (executable := Path(directory) / name).is_file():
            return executable.absolute()
    return None


def _run(
    args: list[str | Path], cwd: Path, operation: str, *, keep_stdout: bool = False
) -> bytes:
    try:
        result = subprocess.run(
            args,
            cwd=cwd,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if keep_stdout else subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise ValueError(f'{operation} timed out.') from None
    except subprocess.CalledProcessError as exc:
        raise ValueError(f'{operation} failed (exit code {exc.returncode}).') from None
    except OSError:
        raise ValueError(f'{operation} could not be started.') from None
    return result.stdout or b''


def _toolchain(gcc: Path, objdump: Path, cwd: Path) -> str:
    target = _run([gcc, '-dumpmachine'], cwd, 'Checking the GCC target', keep_stdout=True).strip()
    if target != _TARGET.encode('ascii'):
        raise ValueError(f'Behaviour capture requires GCC targeting {_TARGET}.')
    version = _run([gcc, '-dumpfullversion'], cwd, 'Checking the GCC version', keep_stdout=True)
    version = version.decode('utf-8', errors='replace').strip()
    if re.fullmatch(r'\d+(?:\.\d+)+', version) is None:
        raise ValueError('Could not identify the MinGW GCC version.')
    banner = _run([objdump, '--version'], cwd, 'Checking the objdump version', keep_stdout=True)
    banner = banner.decode('utf-8', errors='replace').partition('\n')[0].strip()
    if not banner.startswith('GNU objdump '):
        raise ValueError('Behaviour capture requires GNU objdump.')
    return f'GCC {version} ({_TARGET}); {banner}'


def _binary_digest(binary: Path, case_id: str) -> str:
    try:
        with pefile.PE(str(binary), fast_load=True) as pe:
            if (
                pe.FILE_HEADER.Machine != pefile.MACHINE_TYPE['IMAGE_FILE_MACHINE_AMD64']
                or pe.OPTIONAL_HEADER.Magic != 0x20B
            ):
                raise ValueError(f'Fixture {case_id} is not a Windows x64 PE.')
        with binary.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    except (OSError, pefile.PEFormatError):
        raise ValueError(f'Could not read the compiled PE for fixture {case_id}.') from None


def _disassemble(objdump: Path, binary: Path, symbols: tuple[str, ...], case_id: str) -> str:
    blocks = []
    for symbol in symbols:
        output = _run(
            [objdump, '-M', 'intel', '--no-show-raw-insn', '--disassemble-zeroes',
             f'--disassemble={symbol}', binary.name],
            binary.parent,
            f'Disassembling {symbol} for fixture {case_id}',
            keep_stdout=True,
        ).decode('utf-8', errors='replace')
        header = None
        instructions = []
        for line in output.splitlines():
            if re.fullmatch(rf'[0-9a-fA-F]+ <{symbol}>:', line):
                header = line
            elif header is not None and re.match(r'^\s*[0-9a-fA-F]+:\s+\S', line):
                instructions.append(line.rstrip())
        if header is None or not instructions:
            raise ValueError(f'No assembly for {symbol} in fixture {case_id}.')
        blocks.append('\n'.join([header, *instructions]))
    return '\n\n'.join(blocks)


def _report_outcome(run_dir: Path) -> Literal['write', 'no_write']:
    report = run_dir / _REPORT_NAME
    try:
        info = report.lstat()
    except FileNotFoundError:
        return 'no_write'
    except OSError:
        raise ValueError('Could not inspect the fixture report.txt.') from None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('The fixture report.txt was not a regular file.')
    try:
        with report.open('rb') as stream:
            marker = stream.read(len(_MARKER) + 1)
    except OSError:
        raise ValueError('Could not read the fixture report.txt.') from None
    if marker != _MARKER:
        raise ValueError('The fixture report.txt did not contain the exact lab marker.')
    return 'write'


def _observe(binary: Path, parent: Path, label: str, input_value: int) -> dict:
    run_dir = parent / label
    run_dir.mkdir()
    _run([binary, str(input_value)], run_dir, f'Running {parent.name} ({label})')
    return {'input': input_value, 'outcome': _report_outcome(run_dir)}


def capture() -> dict:
    """Compile and observe only the fixed in-module fixtures; return private evidence."""
    if sys.platform != 'win32' or platform.machine().lower() not in {'amd64', 'x86_64'}:
        raise ValueError('Behaviour capture requires a native Windows x64 host.')
    gcc = _path_tool('gcc.exe')
    objdump = _path_tool('objdump.exe')
    if gcc is None or objdump is None:
        raise ValueError('Behaviour capture requires MinGW GCC and GNU objdump on PATH.')

    cases = []
    with TemporaryDirectory(prefix='veyra-behaviour-') as directory:
        root = Path(directory)
        toolchain = _toolchain(gcc, objdump, root)
        for fixture in _FIXTURES:
            for variant in ('o0', 'o2'):
                build_id = f'{fixture.family}-{variant}'
                case_dir = root / build_id
                case_dir.mkdir()
                source = case_dir / 'fixture.c'
                binary = case_dir / 'fixture.exe'
                source.write_text(_REPORT_SOURCE + fixture.source + _ENTRY_SOURCE, encoding='ascii')
                _run(
                    [gcc, '-m64', '-std=c17', '-Wall', '-Wextra', '-Werror', f'-{variant.upper()}',
                     '-Wl,--no-insert-timestamp', source.name, '-o', binary.name],
                    case_dir,
                    f'Compiling fixture {build_id}',
                )
                digest = _binary_digest(binary, build_id)
                symbols = ('main', 'process_input', *fixture.helpers, 'write_report')
                assembly = _disassemble(objdump, binary, symbols, build_id)
                visible = _observe(binary, case_dir, 'visible', fixture.visible_input)
                for target_input in fixture.target_inputs:
                    label = f'target-{target_input}'
                    cases.append({
                        'id': f'{build_id}-{label}',
                        'family': fixture.family,
                        'variant': variant,
                        'binary_sha256': digest,
                        'assembly': assembly,
                        'visible': visible,
                        'target_input': target_input,
                        'held_out': _observe(binary, case_dir, label, target_input),
                    })
    return {'version': 1, 'toolchain': toolchain, 'cases': cases}
