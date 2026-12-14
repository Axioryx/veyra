"""Verify synthetic instruction labels with a fixed x86-64 executable."""

import json
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

# Each record is (opcode, left, right). Operands index earlier results, except
# for opcode zero, which loads a literal from its left field.
_HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#ifndef __x86_64__
#error The Veyra native verifier requires x86-64 GCC.
#endif

#define BINARY(id, op) case id: \
    __asm__(op " %[right], %[left]" : [left] "+r" (left) : [right] "r" (right) : "cc"); \
    break;
#define SHIFT(id, op) case id: \
    __asm__(op " %%cl, %[left]" : [left] "+r" (left) : "c" (right) : "cc"); \
    break;
#define COMPARE(id, op) case id: \
    __asm__("cmpl %[right], %[left]\n\t" op " %[flag]" : [flag] "=q" (flag) \
            : [left] "r" (left), [right] "r" (right) : "cc"); \
    left = flag; \
    break;

int main(void) {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
        _setmode(_fileno(stdout), _O_BINARY) == -1) return 1;
#endif
    uint32_t count;
    if (fread(&count, sizeof(count), 1, stdin) != 1) return 1;
    uint32_t *values = malloc(((size_t)count + 1) * sizeof(*values));
    if (!values) return 1;
    for (size_t index = 1; index <= count; ++index) {
        uint32_t words[3];
        if (fread(words, sizeof(*words), 3, stdin) != 3) return 1;
        if (words[0] == 0) {
            values[index] = words[1];
            continue;
        }
        if (!words[1] || words[1] >= index || !words[2] || words[2] >= index) return 1;
        uint32_t left = values[words[1]], right = values[words[2]];
        unsigned char flag;
        switch (words[0]) {
            BINARY(1, "movl")
            BINARY(2, "addl")
            BINARY(3, "subl")
            BINARY(4, "xorl")
            BINARY(5, "andl")
            BINARY(6, "orl")
            BINARY(7, "imull")
            SHIFT(8, "sarl")
            SHIFT(9, "shll")
            case 10:
                __asm__("leal (%q[left],%q[right]), %[left]"
                        : [left] "+r" (left) : [right] "r" (right));
                break;
            COMPARE(11, "setl")
            COMPARE(12, "setle")
            COMPARE(13, "setg")
            COMPARE(14, "setge")
            COMPARE(15, "sete")
            COMPARE(16, "setne")
            default: return 1;
        }
        values[index] = left;
    }
    int failed = fwrite(values + 1, sizeof(*values), count, stdout) != count;
    free(values);
    return failed;
}
"""

_INSTRUCTIONS = {op: i for i, op in enumerate(['mov', 'add', 'sub', 'xor', 'and', 'or', 'imul', 'sar', 'shl', 'lea'], 1)}
_JUMPS = {op: i for i, op in enumerate(['jl', 'jle', 'jg', 'jge', 'je', 'jne'], 11)}
_REGISTERS = frozenset({'eax', 'ecx', 'edx'})
_MIN, _MAX = -(1 << 31), (1 << 31) - 1
_COUNT = struct.Struct('<I')
_RECORD = struct.Struct('<III')
_INSTRUCTION = re.compile(r'([a-z]+) (eax|ecx|edx),(.+)')
_HEX = re.compile(r'0x0*([0-9a-f]{1,8})')
_ADDRESS = re.compile(r'\[r([acd])x([+-])(0x[0-9a-f]+)\]')


class _Batch:
    def __init__(self) -> None:
        self.code = bytearray(_COUNT.size)
        self.constants: dict[int, int] = {}

    def emit(self, opcode: int, left: int, right: int) -> int:
        self.code.extend(_RECORD.pack(opcode, left, right))
        return (len(self.code) - _COUNT.size) // _RECORD.size

    def constant(self, value: int) -> int:
        ref = self.constants.get(value)
        if ref is None:
            ref = self.emit(0, value & 0xFFFFFFFF, 0)
            self.constants[value] = ref
        return ref

    def execute(self) -> memoryview:
        gcc = shutil.which('gcc')
        if gcc is None:
            raise ValueError(
                'Native verification requires x86-64 GCC on PATH (MinGW-w64 on Windows).'
            )
        gcc = str(Path(gcc).resolve())
        count = (len(self.code) - _COUNT.size) // _RECORD.size
        _COUNT.pack_into(self.code, 0, count)
        with TemporaryDirectory(prefix='veyra-native-') as directory:
            work = Path(directory)
            source = work / 'checker.c'
            executable = work / ('checker.exe' if os.name == 'nt' else 'checker')
            source.write_text(_HARNESS, encoding='ascii')
            env = {**os.environ, 'TEMP': directory, 'TMP': directory, 'TMPDIR': directory}
            try:
                subprocess.run(
                    [gcc, '-std=c11', '-O2', '-m64', str(source), '-o', str(executable)],
                    cwd=work, env=env, check=True, capture_output=True, timeout=30,
                )
                result = subprocess.run(
                    [str(executable)], cwd=work, env=env, input=self.code,
                    check=True, capture_output=True, timeout=30,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                stderr = getattr(exc, 'stderr', None)
                detail = f": {stderr.decode(errors='replace').strip()}" if stderr else ''
                raise ValueError(f'Native x86 verification harness failed{detail}') from exc
        if len(result.stdout) != count * _COUNT.size:
            raise ValueError('Native x86 verifier returned an unexpected result length')
        return memoryview(result.stdout).cast('i')


def _object(value: Any, keys: set[str], name: str) -> dict:
    if type(value) is not dict or value.keys() != keys:
        raise ValueError(f'invalid {name} object')
    return value


def _json_object(pairs: list[tuple[str, Any]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('duplicate JSON object key')
    return value


def _int32(value: Any) -> int:
    if type(value) is not int or not _MIN <= value <= _MAX:
        raise ValueError('expected a signed int32')
    return value


def _immediate(text: str, low: int, high: int) -> int:
    match = _HEX.fullmatch(text)
    if match is not None:
        value = int(match[1], 16)
        if low <= value <= high:
            return value
    raise ValueError('invalid hexadecimal immediate')


def _read_register(state: dict[str, int], register: str) -> int:
    try:
        return state[register]
    except KeyError:
        raise ValueError(f'read of uninitialized register {register}') from None


def _step(batch: _Batch, instruction: Any, state: dict[str, int]) -> int:
    match = _INSTRUCTION.fullmatch(instruction) if type(instruction) is str else None
    if match is None or match[1] not in _INSTRUCTIONS:
        raise ValueError('invalid x86 instruction')
    op, dest, source = match.groups()
    if op == 'lea':
        address = _ADDRESS.fullmatch(source)
        if address is None:
            raise ValueError('invalid lea address')
        base, sign, offset = address.groups()
        left = _read_register(state, f'e{base}x')
        displacement = _immediate(offset, 0, -_MIN if sign == '-' else _MAX)
        right = batch.constant(-displacement if sign == '-' else displacement)
    else:
        if op in ('sar', 'shl'):
            right = batch.constant(_immediate(source, 1, 31))
        elif source in _REGISTERS:
            right = _read_register(state, source)
        else:
            right = batch.constant(_immediate(source, 0, _MAX))
        left = right if op == 'mov' else _read_register(state, dest)
    # Zero is an initialized operand whose value is unknown in a missing-callee row.
    ref = batch.emit(_INSTRUCTIONS[op], left, right) if left and right else 0
    state[dest] = ref
    return ref


def _program(batch: _Batch, instructions: Any, state: dict[str, int],
             writes: list[int] | None = None) -> None:
    if type(instructions) is not list:
        raise ValueError('instructions must be a list')
    for instruction in instructions:
        ref = _step(batch, instruction, state)
        if writes is not None:
            writes.append(ref)


def _before(batch: _Batch, value: Any, *, all_registers: bool = True) -> dict[str, int]:
    if (type(value) is not dict or not value.keys() <= _REGISTERS
            or (all_registers and value.keys() != _REGISTERS)):
        raise ValueError('invalid before register state')
    return {register: batch.constant(_int32(number)) for register, number in value.items()}


def _branch(batch: _Batch, operand: int, value: Any) -> tuple[int, bool]:
    branch = _object(value, {'jump', 'threshold', 'taken_writes'}, 'branch')
    jump, polarity = branch['jump'], branch['taken_writes']
    if type(jump) is not str or jump not in _JUMPS or type(polarity) is not bool:
        raise ValueError('invalid jump or write polarity')
    return batch.emit(_JUMPS[jump], operand, batch.constant(_int32(branch['threshold']))), polarity


def _callee(batch: _Batch, instructions: Any, argument: int) -> int:
    if instructions is None:
        return 0
    state = {'ecx': argument}
    _program(batch, instructions, state)
    return _read_register(state, 'eax')


def _calls(batch: _Batch, category: str, prompt: Any) -> tuple[int, int, int]:
    args = _object(prompt, {'input', 'first', 'second', 'caller'}, 'call prompt')
    original = batch.constant(_int32(args['input']))
    first, second = args['first'], args['second']
    if sum((first is None, second is None)) != (category == 'missing'):
        raise ValueError('missing rows must hide exactly one callee; calls must show both')
    first_return = _callee(batch, first, original)
    second_return = _callee(batch, second, first_return)
    if first is None:
        second_return = 0
    caller = {'eax': second_return, 'ecx': original, 'edx': first_return}
    _program(batch, args['caller'], caller)
    if category == 'missing':
        return first_return, 0, 0
    return first_return, second_return, caller['eax']


def _plan(batch: _Batch, category: str, prompt: Any) -> Any:
    if category == 'arithmetic':
        args = _object(prompt, {'instruction', 'before'}, 'arithmetic prompt')
        return _step(batch, args['instruction'], _before(batch, args['before'], all_registers=False))
    if category == 'branch':
        args = _object(prompt, {'operand', 'branch'}, 'branch prompt')
        return _branch(batch, batch.constant(_int32(args['operand'])), args['branch'])
    if category in ('calls', 'missing'):
        return _calls(batch, category, prompt)
    keys = {'instructions', 'before'}
    if category == 'sequence':
        keys.add('branch')
    elif category == 'audit':
        keys.add('trace')
    args = _object(prompt, keys, f'{category} prompt')
    state = _before(batch, args['before'])
    writes: list[int] = []
    _program(batch, args['instructions'], state, writes)
    if category == 'sequence':
        return writes, _branch(batch, state['eax'], args['branch'])
    if category == 'audit':
        trace = args['trace']
        if type(trace) is not list or len(trace) != len(writes):
            raise ValueError('trace must contain one int32 per instruction')
        for value in trace:
            _int32(value)
        return writes, trace
    return writes


def _branch_answer(values: memoryview, plan: tuple[int, bool]) -> dict:
    taken = bool(values[plan[0] - 1])
    return {'taken': taken, 'write': taken is plan[1]}


def _expected(values: memoryview, category: str, plan: Any) -> dict:
    if category == 'arithmetic':
        return {'value': values[plan - 1]}
    if category == 'registers':
        return {'values': [values[ref - 1] for ref in plan]}
    if category == 'sequence':
        writes, branch = plan
        return {'values': [values[ref - 1] for ref in writes], **_branch_answer(values, branch)}
    if category == 'branch':
        return _branch_answer(values, plan)
    if category in ('calls', 'missing'):
        first, second, result = (values[ref - 1] if ref else None for ref in plan)
        return {'returns': [first, second], 'result': result}
    writes, trace = plan
    for index, (ref, claimed) in enumerate(zip(writes, trace, strict=True), 1):
        actual = values[ref - 1]
        if actual != claimed:
            return {'first_error': index, 'correct_value': actual}
    return {'first_error': None, 'correct_value': None}


def _matches(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(
            _matches(actual[key], value) for key, value in expected.items()
        )
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _matches(a, e) for a, e in zip(actual, expected, strict=True)
        )
    return actual == expected


def verify_examples(rows: list[dict]) -> None:
    """Raise ValueError if any row has an invalid prompt or a non-native label."""
    if type(rows) is not list:
        raise ValueError('examples must be a list of JSONL rows')
    batch = _Batch()
    checks = []
    for index, row in enumerate(rows, 1):
        try:
            row = _object(row, {'family', 'category', 'messages'}, 'row')
            category = row['category']
            if type(row['family']) is not str or not row['family']:
                raise ValueError('family must be a non-empty string')
            if type(category) is not str or category not in (
                'arithmetic', 'registers', 'sequence', 'branch', 'calls', 'missing', 'audit'
            ):
                raise ValueError('invalid example category')
            messages = row['messages']
            if type(messages) is not list or len(messages) != 3:
                raise ValueError('expected system, user, and assistant messages')
            for role, message in zip(('system', 'user', 'assistant'), messages, strict=True):
                message = _object(message, {'role', 'content'}, 'message')
                if type(message['role']) is not str or message['role'] != role:
                    raise ValueError(f'expected {role} message')
                if type(message['content']) is not str:
                    raise ValueError('message content must be a string')
            prompt = json.loads(messages[1]['content'], object_pairs_hook=_json_object)
            label = json.loads(messages[2]['content'], object_pairs_hook=_json_object)
            checks.append((category, _plan(batch, category, prompt), label))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f'row {index}: {exc}') from exc
    if checks:
        values = batch.execute()
        for index, (category, plan, label) in enumerate(checks, 1):
            if not _matches(label, _expected(values, category, plan)):
                raise ValueError(f'row {index}: {category} label disagrees with native x86 results')
