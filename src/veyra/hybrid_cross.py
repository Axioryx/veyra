"""Capture authored Windows x64 arithmetic paths for the hybrid cross-function slice."""

import json
from collections.abc import Callable, Iterator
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
from .cross_function_bench import _INSTRUCTIONS
from .cross_function_lab import _SYMBOLS, _Program


@dataclass(frozen=True, slots=True)
class _Expression:
    c: str
    reference: Callable[[int, int], int]


_ROUTED_ARITHMETIC = (
    (_Expression('3*x-{b}', lambda x, b: 3 * x - b),
     _Expression('2*{b}-5*x', lambda x, b: 2 * b - 5 * x)),
    (_Expression('(x^{b})+2*x', lambda x, b: (x ^ b) + 2 * x),
     _Expression('x-(x&15)-{b}', lambda x, b: x - (x & 15) - b)),
    (_Expression('x-((x&7)+{b})', lambda x, b: x - (x & 7) - b),
     _Expression('3*(x+{b})-(x^13)', lambda x, b: 3 * (x + b) - (x ^ 13))),
    (_Expression('2*(x^15)-{b}', lambda x, b: 2 * (x ^ 15) - b),
     _Expression('(x|8)-3*x+{b}', lambda x, b: (x | 8) - 3 * x + b)),
    (_Expression('-(x^{b})-x', lambda x, b: -(x ^ b) - x),
     _Expression('5*x+(x&31)-{b}', lambda x, b: 5 * x + (x & 31) - b)),
)


@dataclass(frozen=True, slots=True)
class _Arithmetic:
    factor: int
    bias: int
    left: _Expression
    right: _Expression

    def first(self, x: int) -> int:
        return x * self.factor + self.bias

    def route(self, left: bool, x: int) -> tuple[str, int]:
        if left:
            return 'left', self.left.reference(x, self.bias)
        return 'right', self.right.reference(x, self.bias)


# Python arithmetic is independent of both C generation and listing interpretation.
_Path = tuple[int, int, str, int, int]  # first, mix, route, routed, result


def _sign_after_mix(x: int, k: _Arithmetic) -> _Path:
    a = k.first(x)
    m = 3 * a - k.bias
    r, y = k.route(m < 0, m + 2 if m < 0 else m - 1)
    return a, m, r, y, y + a


def _low_bit_before_mix(x: int, k: _Arithmetic) -> _Path:
    a = k.first(x + k.bias)
    r, y = k.route(a % 2 == 1, a - x if a % 2 else x + a)
    m = y - 2 * k.bias
    return a, m, r, y, m - x


def _threshold_in_mix(x: int, k: _Arithmetic) -> _Path:
    a = k.first(2 * x)
    r, y = k.route(a > k.bias, a - 2 * x if a > k.bias else 2 * x + a)
    return a, y, r, y, y - x


def _mask_at_entry(x: int, k: _Arithmetic) -> _Path:
    a = k.first(x - 1)
    m = (a ^ k.bias) + x
    r, y = k.route(bool(m & 16), m - 2 if m & 16 else m + 3)
    return a, m, r, y, y + m


def _reversed_limits(x: int, k: _Arithmetic) -> _Path:
    m = 2 * x + k.bias
    a = k.first(m)
    r, y = k.route(a <= k.bias, a + m if a <= k.bias else a - m)
    return a, m, r, y, y - m


def _input_sign(x: int, k: _Arithmetic) -> _Path:
    a = k.first(x)
    r, y = k.route(x < 0, a if x < 0 else a + 1)
    m = y + x + k.bias
    return a, m, r, y, m + a + y


def _difference_sign(x: int, k: _Arithmetic) -> _Path:
    a = k.first(-x)
    m = k.bias - a
    r, y = k.route(m > a, m if m > a else x)
    return a, m, r, y, m ^ y


def _masked_nested_join(x: int, k: _Arithmetic) -> _Path:
    a = k.first(x - 2)
    r, y = k.route(bool(a & 2), a + k.bias if a & 2 else a - k.bias)
    m = y + a
    return a, m, r, y, m ^ x


def _sum_sign_join(x: int, k: _Arithmetic) -> _Path:
    a = k.first(k.bias - x)
    m = a + x
    r, y = k.route(m < -x, m if m < -x else m + x)
    return a, m, r, y, y ^ m


def _two_bits_equal(x: int, k: _Arithmetic) -> _Path:
    m = x ^ k.bias
    a = k.first(m - x)
    r, y = k.route(m % 4 == 2, x + a if m % 4 == 2 else x - a)
    return a, m, r, y, y + m + a


def _unsigned_window(x: int, k: _Arithmetic) -> _Path:
    a = k.first(x)
    m = a ^ x
    inside = 0 <= m + k.bias < 512
    r, y = k.route(inside, x if inside else m)
    return a, m, r, y, y + 2 * m


def _dependent_threshold(x: int, k: _Arithmetic) -> _Path:
    a = k.first(x)
    r, y = k.route(a < x, k.bias - a if a < x else x - k.bias)
    m = y + a - 2 * k.bias
    return a, m, r, y, m - 2 * y


def _sign_from_negation(x: int, k: _Arithmetic) -> _Path:
    a = k.first(x - k.bias)
    m = x - k.bias - a
    r, y = k.route(m > 0, -m if m > 0 else m + x)
    return a, m, r, y, 2 * y + m


def _quarter_residue(x: int, k: _Arithmetic) -> _Path:
    a = k.first(x)
    m = a + 2 * x
    r, y = k.route(m % 4 == 1, m + x if m % 4 == 1 else m - x)
    return a, m, r, y, y - 2 * x


def _signed_pivot_nested(x: int, k: _Arithmetic) -> _Path:
    a = k.first(-x - k.bias)
    r, y = k.route(a > -x, a + k.bias if a > -x else a + x)
    m = y ^ a
    return a, m, r, y, x - 2 * m


def _scaled_distance(x: int, k: _Arithmetic) -> _Path:
    m = 5 * x + k.bias
    a = k.first(x + m)
    r, y = k.route(a < 2 * m, a - m if a < 2 * m else a + x)
    return a, m, r, y, y ^ x ^ m


@dataclass(frozen=True, slots=True)
class _Recipe:
    reference: Callable[[int, _Arithmetic], _Path]
    mix: str
    entry: str


# Splits hold out entire call/control-flow recipes, not just coefficients or inputs.
_TRAIN = (
    _Recipe(_sign_after_mix, '3*x-{b}',
            'int a=first(x); int m=mix(a); int y=m<0?left(m+2):right(m-1); y+a'),
    _Recipe(_low_bit_before_mix, 'x-2*{b}',
            'int a=first(x+{b}); int y=(a&1)?left(a-x):right(x+a); mix(y)-x'),
    _Recipe(_threshold_in_mix, 'int a=first(x); a>{b}?left(a-x):right(x+a)',
            'mix(2*x)-x'),
    _Recipe(_mask_at_entry, 'int a=first(x-1); (a^{b})+x',
            'int m=mix(x); int y=(m&16)?left(m-2):right(m+3); y+m'),
    _Recipe(_reversed_limits, '2*x+{b}',
            'int m=mix(x); int a=first(m); int y=a<={b}?left(a+m):right(a-m); y-m'),
    _Recipe(_input_sign, 'x+{b}',
            'int a=first(x); int y=x<0?left(a):right(a+1); mix(y+x)+a+y'),
    _Recipe(_difference_sign, '{b}-x',
            'int a=first(-x); int m=mix(a); int y=m-a>0?left(m):right(x); m^y'),
    _Recipe(_masked_nested_join, 'int a=first(x); int y=(a&2)?left(a+{b}):right(a-{b}); y+a',
            'mix(x-2)^x'),
)
_VALIDATION = (
    _Recipe(_sum_sign_join, 'int a=first(x+{b}); a-x',
            'int m=mix(-x); int y=m+x<0?left(m):right(m+x); y^m'),
    _Recipe(_two_bits_equal, 'x^{b}',
            'int m=mix(x); int a=first(m-x); int y=(m&3)==2?left(x+a):right(x-a); y+m+a'),
    _Recipe(_unsigned_window, 'int a=first(x); a^x',
            'int m=mix(x); int y=(unsigned)(m+{b})<512U?left(x):right(m); y+2*m'),
    _Recipe(_dependent_threshold, 'x-2*{b}',
            'int a=first(x); int y=a<x?left({b}-a):right(x-{b}); mix(y+a)-2*y'),
)
_BENCHMARK = (
    _Recipe(_sign_from_negation, 'int a=first(x); x-a',
            'int m=mix(x-{b}); int y=m>0?left(-m):right(m+x); 2*y+m'),
    _Recipe(_quarter_residue, 'int a=first(x); a+2*x',
            'int m=mix(x); int y=(m&3)==1?left(m+x):right(m-x); y-2*x'),
    _Recipe(_signed_pivot_nested, 'int a=first(x-{b}); int y=a>x?left(a+{b}):right(a-x); y^a',
            'x-2*mix(-x)'),
    _Recipe(_scaled_distance, '5*x+{b}',
            'int m=mix(x); int a=first(x+m); int y=a<2*m?left(a-m):right(a+x); y^x^m'),
)
_SPLITS = {'train': (_TRAIN, 5, 25), 'validation': (_VALIDATION, 1, 25),
           'benchmark': (_BENCHMARK, 1, 1)}
_RECIPES = _TRAIN + _VALIDATION + _BENCHMARK


def _families(split: str) -> Iterator[tuple[str, _Recipe, _Arithmetic, str, int]]:
    if split not in _SPLITS:
        raise ValueError(f'Unknown cross-function split: {split}.')
    recipes, variants, pairs = _SPLITS[split]
    for recipe in recipes:
        ordinal = _RECIPES.index(recipe)
        name = recipe.reference.__name__.replace('_', '-')
        for variant in range(variants):
            k = _Arithmetic(3 + 2 * ((ordinal + variant) % 5), 7 + 5 * ordinal + variant,
                            *_ROUTED_ARITHMETIC[variant])
            omitted = 'left' if (ordinal + variant) % 2 == 0 else 'right'
            yield f'cross-{name}-{variant + 1:02d}', recipe, k, omitted, pairs


def _samples(recipe: _Recipe, k: _Arithmetic, pairs: int) -> Iterator[tuple[int, _Path]]:
    buckets: dict[str, list[tuple[int, _Path]]] = {'left': [], 'right': []}
    # An odd stride traverses all 2048 bounded integers exactly once, with a family-specific start.
    for i in range(2048):
        x = (k.bias * 101 + i * 821) % 2048 - 1024
        path = recipe.reference(x, k)
        bucket = buckets[path[2]]
        if len(bucket) < pairs:
            bucket.append((x, path))
            if all(len(rows) == pairs for rows in buckets.values()):
                break
    if any(len(rows) != pairs for rows in buckets.values()):
        raise ValueError(f'{recipe.reference.__name__}: not enough inputs for both routes.')
    for i, (left, right) in enumerate(zip(buckets['left'], buckets['right'], strict=True)):
        yield from (right, left) if (i + k.bias) % 2 else (left, right)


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
    for (int i = 1; i < argc; i++) {
        printf("result %d\\n", entry(atoi(argv[i])));
    }
    return 0;
}''')
    return '\n'.join(code)


def _observe(clean: Path, trace: Path, samples: list[tuple[int, _Path]]) -> list[dict]:
    args = [str(x) for x, _ in samples]

    def execute(exe: Path) -> list[str]:
        output = _run([exe, *args], exe.parent, 'Running cross-function batch', keep_stdout=True)
        return output.decode('ascii').splitlines()

    clean_rows, trace_rows = execute(clean), execute(trace)
    frame_size = 5  # first, one route, mix, entry and result
    if len(clean_rows) != len(samples) or len(trace_rows) != frame_size * len(samples):
        raise ValueError(f'{clean.parent.name}: native runs did not return complete paths.')
    observations = []
    for index, (x, (first, mix, route, routed, result)) in enumerate(samples):
        start = index * frame_size
        values = {name: int(value) for name, value in
                  (row.split() for row in trace_rows[start:start + frame_size])}
        if (clean_rows[index] != f'result {result}' or values != {
            'first': first, 'mix': mix, route: routed, 'entry': result, 'result': result,
        }):
            raise ValueError(f'{clean.parent.name}: native and Python paths disagree for {x}.')
        native_route = 'left' if 'left' in values else 'right'
        observations.append({'input': x, 'first': values['first'], 'route': native_route,
                             'routed': values[native_route], 'result': values['result']})
    return observations


def capture_cross_split(split: str) -> dict:
    """Capture a split's clean listings and check each batched native observation independently."""
    families = list(_families(split))
    gcc, objdump = _native_tools()
    cases = []
    with TemporaryDirectory(prefix='veyra-hybrid-cross-') as temp:
        root = Path(temp)
        toolchain = _toolchain(gcc, objdump, root)
        for family, recipe, k, omitted, pairs in families:
            samples = list(_samples(recipe, k, pairs))
            program = _Program(family, (samples[0][0], samples[1][0]), omitted,
                               f'{k.factor}*x+{k.bias}', k.left.c.format(b=k.bias),
                               k.right.c.format(b=k.bias), recipe.mix.format(b=k.bias),
                               recipe.entry.format(b=k.bias))
            folder = root / program.family
            folder.mkdir()
            (folder / 'fixture.c').write_text(_source(program), encoding='ascii')
            clean, trace = folder / 'clean.exe', folder / 'trace.exe'
            for exe, flags in ((clean, ()), (trace, ('-DTRACE',))):
                _run([gcc, '-m64', '-std=c17', '-Wall', '-Wextra', '-Werror', '-O2',
                      '-fno-optimize-sibling-calls', '-Wl,--no-insert-timestamp', *flags,
                      'fixture.c', '-o', exe.name], folder, f'Building {program.family}',
                     timeout=_COMPILE_TIMEOUT_SECONDS)
            cases.append({
                'family': program.family, 'omitted': program.omitted,
                'binary_sha256': _binary_digest(clean, program.family),
                'disassembly': _disassemble(objdump, clean, _SYMBOLS, program.family),
                'observations': _observe(clean, trace, samples),
            })
    return {'version': 1, 'toolchain': toolchain, 'cases': cases}


def cross_examples(capture: dict, split: str) -> Iterator[dict]:
    """Use the benchmark's paired-input JSON format with complete and withheld listings."""
    families = {name: (recipe, k, omitted, pairs)
                for name, recipe, k, omitted, pairs in _families(split)}
    if [case['family'] for case in capture['cases']] != list(families):
        raise ValueError(f'Unexpected cross-function family inventory for {split}.')
    for case in capture['cases']:
        family = case['family']
        recipe, k, omitted, pairs = families[family]
        expected = [
            {'input': x, 'first': first, 'route': route, 'routed': routed, 'result': result}
            for x, (first, _, route, routed, result) in _samples(recipe, k, pairs)
        ]
        if case['observations'] != expected or case['omitted'] != omitted:
            raise ValueError(f'{family}: cross-function observations disagree with the reference.')
        rows = iter(case['observations'])
        listing = case['disassembly']
        hidden = '\n\n'.join(block for block in listing.split('\n\n')
                            if not block.partition('\n')[0].endswith(f' <{omitted}>:'))
        for pair in zip(rows, rows, strict=True):
            inputs = [obs['input'] for obs in pair]
            for withheld, disassembly in ((False, listing), (True, hidden)):
                predictions = []
                for obs in pair:
                    blocked = withheld and obs['route'] == omitted
                    predictions.append({'first': obs['first'], 'route': obs['route'],
                                        'routed': None if blocked else obs['routed'],
                                        'result': None if blocked else obs['result']})
                yield {
                    'family': family, 'binary_sha256': case['binary_sha256'],
                    'optimization': 'o2', 'category': 'calls',
                    'messages': [
                        {'role': 'system', 'content': _INSTRUCTIONS},
                        {'role': 'user', 'content': json.dumps(
                            {'disassembly': disassembly, 'inputs': inputs})},
                        {'role': 'assistant', 'content': json.dumps({'predictions': predictions})},
                    ],
                }
