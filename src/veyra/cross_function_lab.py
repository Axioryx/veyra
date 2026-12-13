"""Build only the bundled arithmetic programs, never supplied source or binaries."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .behaviour_lab import (
    _COMPILE_TIMEOUT_SECONDS,
    _binary_digest,
    _disassemble,
    _native_tools,
    _run,
    _toolchain,
)


@dataclass(frozen=True)
class _Program:
    family: str
    inputs: tuple[int, int]
    omitted: str
    first: str
    left: str
    right: str
    mix: str
    entry: str


# Each body ends with its return expression, after any local declarations.
_PROGRAMS = (
    _Program('nested-offset', (1, 4), 'left', '2*x+1', 'x-3', 'x+7', 'first(x)-5',
             'int a=mix(x); int b=a<0 ? left(a) : right(a); b+2'),
    _Program('parity-dispatch', (9, 6), 'left', 'x-4', '2*x', '10-x',
             'int a=first(x); (a&1) ? right(a+1) : left(a-1)', 'mix(x)-x'),
    _Program('saved-value', (2, 9), 'right', 'x^3', 'x+1', 'x-2', '3*x',
             'int a=first(x); int b=a>6 ? left(x) : right(x); mix(b)+a'),
    _Program('equality-join', (6, 5), 'left', 'x+3', 'x+6', 'x-4', 'first(x-1)',
             'int a=mix(x); int b=a==8 ? right(a) : left(a); a-b'),
    _Program('signed-dispatch', (15, 8), 'right', '12-x', 'x*4', 'x-5',
             'int a=first(x); a>0 ? right(2*a) : left(-a)', 'mix(x)+3'),
    _Program('bit-join', (3, 5), 'left', '3*x-1', 'x^5', 'x+1', 'x-2',
             'int a=first(x); int b=mix(a); int c=(b&2) ? left(b) : right(b); c+a'),
)
_SYMBOLS = ('first', 'left', 'right', 'mix', 'entry')


def _source(program: _Program) -> str:
    code = ['#include <stdio.h>', '#include <stdlib.h>']
    for name in _SYMBOLS:
        setup, _, expression = getattr(program, name).rpartition(';')
        code.append(f'''
static __attribute__((noipa)) int {name}(int x) {{
    {setup};
    int value = {expression};
#ifdef TRACE
    printf("{name} %d\\n", value);
#endif
    return value;
}}''')
    code.append('''
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    printf("result %d\\n", entry(atoi(argv[1])));
    return 0;
}''')
    return '\n'.join(code)


def _observe(binary: Path, trace: Path, x: int) -> dict:
    def execute(exe: Path) -> list[tuple[str, int]]:
        output = _run([exe, str(x)], exe.parent, 'Running cross-function fixture', keep_stdout=True)
        return [(name, int(value)) for name, value in
                (line.split() for line in output.decode('ascii').splitlines())]

    events = execute(trace)
    values = dict(events)
    routes = values.keys() & {'left', 'right'}
    if (len(events) != 5 or len(routes) != 1 or
            values.keys() != {'first', 'mix', 'entry', 'result'} | routes or
            values['entry'] != values['result'] or execute(binary) != [('result', values['entry'])]):
        raise ValueError('Instrumented and clean native runs must agree on one complete path.')
    route = routes.pop()
    return {'input': x, 'first': values['first'], 'route': route,
            'routed': values[route], 'result': values['result']}


def capture_cross_function() -> dict:
    """Extract the clean listing and cross-check returns against an instrumented twin."""
    gcc, objdump = _native_tools()
    cases = []
    with TemporaryDirectory(prefix='veyra-cross-') as temp:
        root = Path(temp)
        toolchain = _toolchain(gcc, objdump, root)
        for program in _PROGRAMS:
            folder = root / program.family
            folder.mkdir()
            (folder / 'fixture.c').write_text(_source(program), encoding='ascii')
            clean, trace = folder / 'clean.exe', folder / 'trace.exe'
            for exe, flags in ((clean, []), (trace, ['-DTRACE'])):
                _run([gcc, '-m64', '-std=c17', '-Wall', '-Wextra', '-Werror', '-O2',
                      '-fno-optimize-sibling-calls', '-Wl,--no-insert-timestamp', *flags,
                      'fixture.c', '-o', exe.name], folder, f'Building {program.family}',
                     timeout=_COMPILE_TIMEOUT_SECONDS)
            cases.append({
                'family': program.family, 'omitted': program.omitted,
                'binary_sha256': _binary_digest(clean, program.family),
                'disassembly': _disassemble(objdump, clean, _SYMBOLS, program.family),
                'observations': [_observe(clean, trace, x) for x in program.inputs],
            })
    return {'version': 1, 'toolchain': toolchain, 'cases': cases}
