"""Capture static and observed behaviour of authored, local Windows fixtures."""

import hashlib
import os
import platform
import re
import stat
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import pefile

_TARGET = 'x86_64-w64-mingw32'
_REPORT_NAME = 'report.txt'
_MARKER = b'Veyra lab report\n'
_TIMEOUT_SECONDS = 15
_COMPILE_TIMEOUT_SECONDS = 60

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


@dataclass(frozen=True, slots=True)
class _BranchFixture:
    fixture: _Fixture
    split: Literal['dev', 'test']
    mnemonic: str
    threshold: int
    operand: Callable[[int], int]
    jumps_to_write: bool


def _branch_source(
    mnemonic: Literal['jl', 'jbe', 'jne'], threshold: int, expression: str, jumps_to_write: bool,
    *, write_on_zero: bool = False,
) -> str:
    taken, fallthrough = (1, 0) if jumps_to_write else (0, 1)
    invert = '!' if write_on_zero else ''
    return f'''
static __attribute__((noipa)) int transform_input(int input) {{
    return {expression};
}}

static __attribute__((noipa)) int should_report(int operand) {{
    int result;
    __asm__ volatile (
        "cmpl ${threshold}, %[operand]\\n\\t"
        "{mnemonic} 1f\\n\\t"
        "movl ${fallthrough}, %[result]\\n\\t"
        "jmp 2f\\n\\t"
        "1: movl ${taken}, %[result]\\n\\t"
        "2:"
        : [result] "=r" (result)
        : [operand] "r" (operand)
        : "cc"
    );
    return result;
}}

static __attribute__((noipa)) int process_input(int input) {{
    return {invert}should_report(transform_input(input)) ? write_report() : 0;
}}
'''


def _branch_fixture(
    family: str, split: Literal['dev', 'test'], mnemonic: Literal['jl', 'jbe', 'jne'],
    threshold: int, expression: str, operand: Callable[[int], int], jumps_to_write: bool,
    visible_input: int, targets: tuple[int, int],
) -> _BranchFixture:
    source = _branch_source(mnemonic, threshold, expression, jumps_to_write)
    return _BranchFixture(
        _Fixture(family, source, visible_input, targets, ('transform_input', 'should_report')),
        split, mnemonic, threshold, operand, jumps_to_write,
    )


_BRANCH_FIXTURES = {
    item.fixture.family: item for item in (
        _branch_fixture('scaled-quota', 'dev', 'jl', 29, 'input * 3 + 2',
                        lambda n: n * 3 + 2, False, 7, (8, 9)),
        _branch_fixture('window-slot', 'test', 'jbe', 4, 'input & 15',
                        lambda n: n & 15, True, 20, (21, 32)),
        _branch_fixture('cycle-remainder', 'test', 'jne', 3, 'input % 7',
                        lambda n: n % 7, False, 10, (17, 18)),
    )
}


def public_branch_families() -> frozenset[str]:
    return frozenset(_BRANCH_FIXTURES)


def branch_reference(family: str, target: int) -> tuple[str, str, int, bool, str]:
    """Reference for the authored decisive branch; actual file outcomes are captured separately."""
    item = _BRANCH_FIXTURES.get(family)
    if item is None or target not in item.fixture.target_inputs:
        raise ValueError('Unrecognised branch fixture or target input.')
    operand = item.operand(target)
    if item.mnemonic == 'jl':
        taken = operand < item.threshold
    elif item.mnemonic == 'jbe':
        taken = operand <= item.threshold  # Fixture operands are nonnegative.
    else:
        taken = operand != item.threshold
    outcome = 'write' if taken == item.jumps_to_write else 'no_write'
    return item.split, item.mnemonic, operand, taken, outcome


def _path_tool(name: str) -> Path | None:
    # Search PATH explicitly: Windows executable lookup can also search the working directory.
    for directory in os.get_exec_path():
        if directory and (executable := Path(directory) / name).is_file():
            return executable.absolute()
    return None


def _run(
    args: list[str | Path], cwd: Path, operation: str, *, keep_stdout: bool = False,
    timeout: int = _TIMEOUT_SECONDS,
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
            timeout=timeout,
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
    """Compile and observe the original behaviour fixtures."""
    return _capture(_FIXTURES)


def capture_branch() -> dict:
    """Compile and observe only the bundled branch benchmark fixtures."""
    return _capture(tuple(item.fixture for item in _BRANCH_FIXTURES.values()))


def _native_tools() -> tuple[Path, Path]:
    if sys.platform != 'win32' or platform.machine().lower() not in {'amd64', 'x86_64'}:
        raise ValueError('Behaviour capture requires a native Windows x64 host.')
    gcc = _path_tool('gcc.exe')
    objdump = _path_tool('objdump.exe')
    if gcc is None or objdump is None:
        raise ValueError('Behaviour capture requires MinGW GCC and GNU objdump on PATH.')
    return gcc, objdump


def _compile_fixture(
    gcc: Path, objdump: Path, root: Path, fixture: _Fixture, variant: str
) -> tuple[Path, str, str]:
    build_id = f'{fixture.family}-{variant}'
    case_dir = root / build_id
    case_dir.mkdir()
    source = case_dir / 'fixture.c'
    binary = case_dir / 'fixture.exe'
    source.write_text(_REPORT_SOURCE + fixture.source + _ENTRY_SOURCE, encoding='ascii')
    _run(
        [gcc, '-m64', '-std=c17', '-Wall', '-Wextra', '-Werror', f'-{variant.upper()}',
         '-Wl,--no-insert-timestamp', source.name, '-o', binary.name],
        case_dir, f'Compiling fixture {build_id}', timeout=_COMPILE_TIMEOUT_SECONDS,
    )
    digest = _binary_digest(binary, build_id)
    symbols = ('main', 'process_input', *fixture.helpers, 'write_report')
    return binary, digest, _disassemble(objdump, binary, symbols, build_id)


def _capture(fixtures: tuple[_Fixture, ...]) -> dict:
    gcc, objdump = _native_tools()
    cases = []
    with TemporaryDirectory(prefix='veyra-behaviour-') as directory:
        root = Path(directory)
        toolchain = _toolchain(gcc, objdump, root)
        for fixture in fixtures:
            for variant in ('o0', 'o2'):
                build_id = f'{fixture.family}-{variant}'
                binary, digest, assembly = _compile_fixture(gcc, objdump, root, fixture, variant)
                case_dir = binary.parent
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
