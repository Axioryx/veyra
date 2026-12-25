"""Compile only a regenerated pure unsigned expression, never model-authored C text."""

import ast
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .behaviour_lab import _native_tools, _run, _toolchain
from .bridge_contract import Case

_EXPRESSION = re.compile(r'\s*uint32_t\s+reconstruct\s*\(\s*uint32_t\s+x\s*\)\s*'
                         r'\{\s*return\s+([^;{}]{1,512});\s*\}\s*', re.ASCII)
_BIN = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.BitAnd: '&', ast.BitOr: '|',
        ast.BitXor: '^'}
_MASK = 2**32 - 1


def _emit(node, depth=0) -> str:
    if depth > 24:
        raise ValueError('Expression depth exceeds the reconstruction limit.')
    if isinstance(node, ast.Name) and node.id == 'x':
        return 'x'
    if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= _MASK:
        return f'UINT32_C({node.value})'
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.USub)):
        return f'({"~" if isinstance(node.op, ast.Invert) else "-"}{_emit(node.operand, depth + 1)})'
    if isinstance(node, ast.BinOp):
        operator = _BIN.get(type(node.op))
        if isinstance(node.op, (ast.LShift, ast.RShift)) and (
            isinstance(node.right, ast.Constant) and type(node.right.value) is int
            and 0 <= node.right.value < 32
        ):
            operator = '<<' if isinstance(node.op, ast.LShift) else '>>'
        if operator:
            return f'({_emit(node.left, depth + 1)} {operator} {_emit(node.right, depth + 1)})'
    raise ValueError('Only x, uint32 literals and bounded pure arithmetic/bitwise operators are supported.')


def _expression(source: str) -> str:
    match = _EXPRESSION.fullmatch(source)
    if match is None:
        raise ValueError('Expected one uint32_t reconstruct(uint32_t x) function with a return expression.')
    raw = match[1].strip()
    if not re.fullmatch(r'[0-9a-fA-FxX()+*~&|^<>\- \t]+', raw, re.ASCII):
        raise ValueError('Expression includes unsupported tokens.')
    try:
        return _emit(ast.parse(raw, mode='eval').body)
    except SyntaxError:
        raise ValueError('Ill-formed reconstruction expression.') from None


def compare_reconstruction(case: Case, source: str, slot: str, *, timeout: int = 5) -> dict:
    """Check one numerical output on the frozen inputs; no filesystem or network APIs in candidate."""
    labelled = [(path.input, next((c for c in path.claims if c.slot == slot), None))
                for path in case.reference.paths]
    if not labelled or any(c is None or c.mode == 'unknown' or type(c.value) is not int
                           or not -(2**31) <= c.value < 2**32 for _, c in labelled):
        raise ValueError('Choose a reference slot with a known integer for every input.')
    if type(timeout) is not int or not 1 <= timeout <= 30:
        raise ValueError('Native invocation timeout must be 1–30 seconds.')
    try:
        expr = _expression(source)
    except ValueError as exc:
        return {'status': 'rejected_source', 'exact': False, 'reason': str(exc), 'cases': []}
    gcc, objdump = _native_tools()
    # Windows can briefly lock a just-executed directory after the process has exited.
    # Cleanup is best effort; only regenerated benign source and its harness are kept here.
    with TemporaryDirectory(prefix='veyra-expression-', ignore_cleanup_errors=True) as tmp:
        cwd = Path(tmp)
        _toolchain(gcc, objdump, cwd)
        # Only the AST emitter contributes code; candidate text never reaches GCC.
        program = ('#include <stdint.h>\n#include <inttypes.h>\n#include <stdio.h>\n'
                   f'static uint32_t reconstruct(uint32_t x) {{ return {expr}; }}\n'
                   'int main(void) {\n' + ''.join(
                       f'    printf("%08" PRIx32 "\\n", reconstruct(UINT32_C({x & _MASK})));\n'
                       for x, _ in labelled) + '    return 0;\n}\n')
        (cwd / 'fixture.c').write_text(program, encoding='ascii')
        try:
            _run([gcc, '-std=c17', '-Wall', '-Werror', '-O2', 'fixture.c', '-o', 'fixture.exe'],
                 cwd, 'Compiling restricted reconstruction', timeout=timeout)
            raw = _run([cwd / 'fixture.exe'], cwd, 'Running restricted reconstruction',
                       keep_stdout=True, timeout=timeout)
        except ValueError as exc:
            reason = str(exc)
            status = ('timeout' if 'timed out' in reason else
                      'compile_error' if reason.startswith('Compiling') else 'execution_error')
            return {'status': status, 'exact': False, 'reason': reason, 'cases': []}
    rows = raw.splitlines()
    if len(raw) > 10 * len(labelled) or len(rows) != len(labelled) or any(
        not re.fullmatch(rb'[0-9a-f]{8}', row) for row in rows
    ):
        raise ValueError('Unexpected output from the fixed reconstruction harness.')
    results = []
    for (x, ref), row in zip(labelled, rows, strict=True):
        actual = int(row, 16)
        expected = ref.value & _MASK
        results.append({'input': x, 'expected_u32': expected, 'predicted_u32': actual,
                        'exact': actual == expected})
    return {'status': 'compared', 'exact': all(r['exact'] for r in results), 'cases': results}
