"""V6: bounded arithmetic listings, not executable input or malware samples."""

import json
import operator
from collections import Counter
from dataclasses import dataclass
from random import Random

from .behaviour_bench import _digest

MIX = {'arithmetic': 20, 'registers': 20, 'sequence': 20, 'branch': 15,
       'calls': 10, 'missing': 10, 'audit': 5}
SPLITS = {'benchmark': (0, 20, 20), 'validation': (20, 10, 100), 'train': (30, 100, 100)}
_MIN, _MAX = -(2**31), 2**31 - 1
_COMPARE = {'jl': operator.lt, 'jle': operator.le, 'jg': operator.gt,
            'jge': operator.ge, 'je': operator.eq, 'jne': operator.ne}
_OPS = {'add': operator.add, 'sub': operator.sub, 'imul': operator.mul,
        'xor': operator.xor, 'and': operator.and_, 'or': operator.or_,
        'sar': operator.rshift, 'shl': operator.lshift}
_REGS = ('eax', 'ecx', 'edx')
_INTRO = ('Intel syntax. Use signed 32-bit decimal values, wrapping after every write. '
          'LEA uses the low 32 bits of the named base. JSON only, no tools. ')
_DECISION = ('Compare operand to threshold with signed CMP. Return taken for the specified '
             'jump and write (true exactly when taken equals taken_writes). ')
_CALL = (_INTRO + 'Run first with ECX=input, then second with ECX=first return. Each returns '
         'EAX. Run caller with EAX=second return, EDX=first return and ECX=input. Return '
         'returns in call order and result (final caller EAX). If a body is missing, use '
         'null for its return and all subsequent values. Preserve known returns.')
SYSTEM = {
    'arithmetic': _INTRO + 'Return value, the destination after this instruction.',
    'registers': _INTRO + 'Return values, each destination immediately after its instruction.',
    'sequence': _INTRO + 'Return values, each destination after its instruction. The operand '
                'is final EAX. ' + _DECISION,
    'branch': _INTRO + _DECISION,
    'calls': _CALL, 'missing': _CALL,
    'audit': _INTRO + 'Check the proposed trace of destination writes, starting from before. '
             'Return first_error (one-based instruction number) and correct_value at that '
             'instruction. If all writes agree, return null for both.',
}


def _signed(x: int) -> int:
    return (x - _MIN) % (2**32) + _MIN


def _trace(instructions, before):
    regs = before.copy()
    values = []
    for instruction in instructions:
        op, args = instruction.split()
        dst, src = args.split(',')
        if op == 'lea':
            value = regs['e' + src[2:4]] + int(src[4:-1], 0)
        else:
            arg = regs[src] if src in regs else int(src, 0)
            value = arg if op == 'mov' else _OPS[op](regs[dst], arg)
        regs[dst] = _signed(value)
        values.append(regs[dst])
    return values


# Two live accumulators mix with each other and the original input. A family is the
# operation/data-flow skeleton, never an immediate, input, register renaming or row ID.
_MIXERS = ('add', 'sub', 'xor', 'and', 'or', 'imul')
_UNARY = ('add', 'sub', 'xor', 'and', 'imul', 'sar', 'shl', 'lea')


@dataclass(frozen=True)
class _Family:
    name: str
    stages: tuple[str, ...]


def _families():
    rng = Random(60129)
    seen = set()
    families = []
    while len(families) < 130:
        size = 4 + len(families) % 7
        stages = tuple(rng.choice(_UNARY) if i % 3 != 2 and i < size - 1
                       else rng.choice(_MIXERS) for i in range(size))
        if stages in seen:
            continue
        seen.add(stages)
        families.append(_Family('v6-' + _digest(stages)[:12], stages))
    return families


_FAMILIES = _families()


def _immediate(op, dst, rng):
    if op == 'lea':
        base = 'r' + dst[1:]
        sign = rng.choice('+-')
        return f'lea {dst},[{base}{sign}{rng.randint(1, 127):#x}]'
    limit = 7 if op in ('sar', 'shl', 'imul') else 255
    return f'{op} {dst},{rng.randint(2 if op == "imul" else 1, limit):#x}'


def _listing(stages, rng):
    code = []
    for i, op in enumerate(stages):
        if i == len(stages) - 1:
            code.append(f'{op} eax,edx')
        elif i % 3 == 2:
            code.append(f'{op} eax,ecx')
        else:
            code.append(_immediate(op, 'eax' if i % 3 == 0 else 'edx', rng))
    return code


def _number(rng):
    # Mix small operands, negative offsets, and values close to signed wraparound.
    case = rng.randrange(10)
    if case < 7:
        return rng.randint(-128, 511)
    if case == 7:
        return rng.choice((_MIN, _MAX - 255)) + rng.randrange(256)
    return rng.randint(_MIN, _MAX)


def _arithmetic(index, rng):
    dst, src = rng.sample(_REGS, 2)
    before = {dst: _number(rng)}
    if index % 2 == 0:
        op = ('add', 'sub', 'imul', 'xor', 'and', 'or', 'xor', 'and', 'add', 'sub')[index // 2]
        instruction = f'{op} {dst},{src}'
        before[src] = _number(rng)
    else:
        op = (*_UNARY, 'lea', 'and')[index // 2]
        instruction = _immediate(op, dst, rng)
    return {'instruction': instruction, 'before': before}, {'value': _trace([instruction], before)[0]}


def _branch(operand, index, rng):
    jump = tuple(_COMPARE)[index % 6]
    delta = (-1, 0, 1, -rng.randint(2, 150), rng.randint(2, 150))[index % 5]
    threshold = max(_MIN, min(_MAX, operand + delta))
    taken_writes = bool(rng.getrandbits(1))
    taken = _COMPARE[jump](operand, threshold)
    return ({'jump': jump, 'threshold': threshold, 'taken_writes': taken_writes},
            {'taken': taken, 'write': taken == taken_writes})


def _calls(family, missing, index, rng):
    x = _number(rng)
    setup = ['mov eax,ecx', 'mov edx,ecx']
    first = setup + _listing(family.stages, rng)
    # A second transformation starts from the actual first return, not the input.
    second = ['mov eax,ecx', 'mov edx,ecx', 'sar edx,0x2'] + _listing(family.stages, rng)
    caller = [f'{rng.choice(("add", "sub", "xor"))} eax,edx',
              f'{rng.choice(("xor", "add", "sub"))} eax,ecx']
    if missing:
        if index % 2:
            first = None
        else:
            second = None
    a = _trace(first, {'ecx': x})[-1] if first else None
    b = _trace(second, {'ecx': a})[-1] if second and a is not None else None
    result = _trace(caller, {'eax': b, 'edx': a, 'ecx': x})[-1] if b is not None else None
    return ({'input': x, 'first': first, 'second': second, 'caller': caller},
            {'returns': [a, b], 'result': result})


def _task(family, category, index, rng):
    if category == 'arithmetic':
        return _arithmetic(index, rng)
    if category == 'branch':
        operand = _number(rng)
        branch, answer = _branch(operand, index + 5 * rng.randrange(6), rng)
        return {'operand': operand, 'branch': branch}, answer
    if category in ('calls', 'missing'):
        return _calls(family, category == 'missing', index, rng)
    code = _listing(family.stages, rng)
    if category == 'registers':
        # Include a read-after-write dependency even in the shortest traces.
        code = code[:2 + index % 3] + [f'{_MIXERS[index % 6]} edx,eax']
    before = {reg: _number(rng) for reg in _REGS}
    values = _trace(code, before)
    question = {'instructions': code, 'before': before}
    if category == 'registers':
        return question, {'values': values}
    if category == 'sequence':
        branch, answer = _branch(values[-1], index + 5 * rng.randrange(6), rng)
        return {**question, 'branch': branch}, {'values': values, **answer}
    # Correct controls prevent a model from succeeding by always claiming a conflict.
    trace = values.copy()
    error = correct = None
    if index % 5 < 3:
        i = rng.randrange(len(trace))
        error, correct = i + 1, trace[i]
        trace[i] = _signed(correct + rng.choice((-1, 1, 16, -8)))
    return {**question, 'trace': trace}, {'first_error': error, 'correct_value': correct}


def _json(data):
    return json.dumps(data, separators=(',', ':'))


def generate(split: str, seen: set[str]) -> list[dict]:
    """Generate benchmark first, then validation and train with shared prompt exclusion."""
    start, count, per_family = SPLITS[split]
    rows = []
    for number, family in enumerate(_FAMILIES[start:start + count]):
        rng = Random(f'veyra-6/{family.name}')
        for category, quota in MIX.items():
            size = quota * per_family // 100
            for j in range(size):
                index = (number * size + j) % quota
                if category == 'arithmetic' and per_family == 20:
                    # Interleave operand forms rather than tying four consecutive
                    # instruction types to a single evaluation family.
                    index = (index * 7) % quota
                for _ in range(64):
                    question, answer = _task(family, category, index, rng)
                    key = _digest(question)
                    if key not in seen:
                        break
                else:
                    raise ValueError('Cannot generate a unique curriculum task.')
                seen.add(key)
                rows.append({'family': family.name, 'category': category, 'messages': [
                    {'role': 'system', 'content': SYSTEM[category]},
                    {'role': 'user', 'content': _json(question)},
                    {'role': 'assistant', 'content': _json(answer)},
                ]})
    Random('veyra-6/' + split).shuffle(rows)
    return rows


def describe(rows):
    return {'rows': len(rows), 'families': sorted({r['family'] for r in rows}),
            'categories': dict(sorted(Counter(r['category'] for r in rows).items()))}
