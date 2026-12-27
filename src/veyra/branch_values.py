"""Evaluate the strict instruction subset used by benign branch benchmark fixtures.

Consumes normalized text, not executable files. Can verify a selected path up to a
caller return or an edge to the fixture's write_report symbol, without executing either.
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from operator import add, and_, eq, ge, gt, le, lt, ne, or_, sub, xor
from typing import Literal, NamedTuple, TypedDict

from .branch_bench import _MISSING_TRANSFORM

_SYMBOLS = ('process_input', 'transform_input', 'should_report')
_HEADER = re.compile(r'(@[0-9a-f]{1,16}) <([a-z_]+)>:')
_LINE = re.compile(r'(@[0-9a-f]{1,16}): (.+)')
_TARGET = re.compile(r'(@[0-9a-f]{1,16})(?: <[a-z_]+(?:\+0x[0-9a-f]+)?>)?')
_IMM = re.compile(r'-?(?:0x[0-9a-f]{1,16}|[0-9]{1,20})')
_STACK = re.compile(r'DWORD PTR \[(rbp|rsp)([+-]0x[0-9a-f]{1,4})?\]')
_LEA = re.compile(
    r'\[([a-z][a-z0-9]*)(?:\*([1248])|\+([a-z][a-z0-9]*)\*([1248]))?([+-]0x[0-9a-f]+)?\]'
)
_SAVED = ('rbp', 'rbx', 'rsi', 'rdi', 'r12', 'r13', 'r14', 'r15')
_REGS = {name: (name, 64) for name in ('rax', 'rcx', 'rdx', 'r8', 'rsp', *_SAVED)}
_REGS.update({name: (base, 32) for name, base in (
    ('eax', 'rax'), ('ecx', 'rcx'), ('edx', 'rdx'), ('r8d', 'r8'),
    ('ebx', 'rbx'), ('esi', 'rsi'), ('edi', 'rdi'), ('ebp', 'rbp'),
    ('r12d', 'r12'), ('r13d', 'r13'), ('r14d', 'r14'), ('r15d', 'r15'),
)})
_LOW_BYTE = {reg: base for reg, base in (
    ('al', 'eax'), ('cl', 'ecx'), ('dl', 'edx'), ('r8b', 'r8d'),
    ('bl', 'ebx'), ('sil', 'esi'), ('dil', 'edi'), ('bpl', 'ebp'),
)}
# A byte source for MOVZX, as the 32-bit register holding it and its bit offset.
_MOVZX_SRC = {
    'al': ('eax', 0), 'ah': ('eax', 8), 'cl': ('ecx', 0), 'ch': ('ecx', 8),
    'dl': ('edx', 0), 'dh': ('edx', 8), 'bl': ('ebx', 0), 'bh': ('ebx', 8),
    'sil': ('esi', 0), 'dil': ('edi', 0), 'bpl': ('ebp', 0), 'r8b': ('r8d', 0),
}
_BINARY = {'add': add, 'sub': sub, 'and': and_, 'or': or_, 'xor': xor}
_RELATIONS: dict[str, tuple[Callable[[int, int], bool], bool]] = {
    'e': (eq, False), 'ne': (ne, False), 'l': (lt, True), 'le': (le, True),
    'g': (gt, True), 'ge': (ge, True), 'b': (lt, False), 'be': (le, False),
    'a': (gt, False), 'ae': (ge, False),
}
_CONDITIONS = frozenset((*_RELATIONS, 's', 'ns'))
_STACK_BASE = 0x10000
_STACK_LIMIT = 4096
_STEPS = 128


class _Unsupported(ValueError):
    pass


class _Withheld(_Unsupported):
    pass


_Status = Literal['computed', 'helper_unavailable', 'unsupported']


class OperandEvidence(TypedDict):
    input: int
    operand: int | None
    status: _Status


class JumpEvidence(OperandEvidence):
    taken: bool | None


class SuccessorEvidence(JumpEvidence):
    report_return: int | None


class ComparisonSite(NamedTuple):
    comparison: str
    jump: str
    mnemonic: str


class CallerPath(NamedTuple):
    test: str
    jump: str
    mnemonic: str
    taken: bool
    terminal: str
    reaches_write: bool


class PathEvidence(SuccessorEvidence):
    comparison_site: ComparisonSite | None
    report_ret_site: str | None
    caller: CallerPath | None


class _Comparison(NamedTuple):
    operand: int | None
    taken: bool | None
    successor: int | None = None
    report_return: int | None = None
    site: ComparisonSite | None = None
    ret_site: str | None = None
    caller: CallerPath | None = None


_UNKNOWN = _Comparison(None, None)


@dataclass(frozen=True)
class _Insn:
    address: str
    op: str
    args: list[str]


@dataclass(frozen=True)
class _Block:
    code: list[_Insn]
    indices: dict[str, int]


def _parse(text: str) -> dict[str, _Block]:
    parts = text.split('\n\n')
    if len(parts) != len(_SYMBOLS):
        raise _Unsupported
    blocks = {}
    addresses = set()
    for name, part in zip(_SYMBOLS, parts, strict=True):
        if name == 'transform_input' and part == _MISSING_TRANSFORM:
            continue
        header, *lines = part.splitlines()
        match = _HEADER.fullmatch(header)
        if not match or match[2] != name or not lines or len(lines) > _STEPS:
            raise _Unsupported
        code = []
        previous = -1
        for line in lines:
            instruction = _LINE.fullmatch(line)
            if not instruction:
                raise _Unsupported
            address, body = instruction.groups()
            offset = int(address[1:], 16)
            if offset <= previous or offset in addresses:
                raise _Unsupported
            previous = offset
            addresses.add(offset)
            op, _, args = body.partition(' ')
            code.append(_Insn(address, op, [arg.strip() for arg in args.split(',')] if args else []))
        if code[0].address != match[1]:
            raise _Unsupported
        blocks[name] = _Block(code, {insn.address: idx for idx, insn in enumerate(code)})
    return blocks


def _unsigned(value: int, bits: int) -> int:
    return value & ((1 << bits) - 1)


def _signed(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (_unsigned(value, bits) ^ sign) - sign


def _number(token: str) -> int:
    if not _IMM.fullmatch(token):
        raise _Unsupported
    value = int(token, 16 if 'x' in token else 10)
    if not -(1 << 63) <= value < (1 << 64):
        raise _Unsupported
    return value


def _width(token: str) -> int:
    if token in _REGS:
        return _REGS[token][1]
    if _STACK.fullmatch(token):
        return 32
    raise _Unsupported


def _target(token: str) -> str:
    match = _TARGET.fullmatch(token)
    if not match:
        raise _Unsupported
    return match[1]


def _matches(condition: str, left: int, right: int, width: int) -> bool:
    if condition in ('s', 'ns'):
        # SF is the sign of the width-limited result, not a signed less-than comparison.
        return (_signed(left - right, width) < 0) == (condition == 's')
    comparison, signed = _RELATIONS[condition]
    if signed:
        left, right = _signed(left, width), _signed(right, width)
    return comparison(left, right)


def _decisive_comparison(block: _Block, site: int, left: int, right: int) -> _Comparison:
    jump = block.code[site + 1]
    operand = _signed(left, 32)
    location = ComparisonSite(block.code[site].address, jump.address, jump.op)
    fallthrough = site + 2
    if len(jump.args) != 1 or fallthrough >= len(block.code):
        return _Comparison(operand, None, site=location)
    match = _TARGET.fullmatch(jump.args[0])
    target = block.indices.get(match[1]) if match else None
    if target is None or target == fallthrough:
        return _Comparison(operand, None, site=location)
    taken = _matches(jump.op[1:], left, right, 32)
    return _Comparison(operand, taken, target if taken else fallthrough, site=location)


class _Machine:
    def __init__(self, input_value: int):
        self.regs = {'rcx': _unsigned(input_value, 32), 'rsp': _STACK_BASE}
        self.stack: dict[int, int] = {}
        self.condition: tuple[int, int, int] | None = None
        self.steps = _STEPS
        self.return_address: str | None = None

    def _read_reg(self, reg: str) -> int:
        base, bits = _REGS[reg]
        return _unsigned(self.regs[base], bits)

    def _stack_range(self, address: int, size: int) -> range:
        if abs(address - _STACK_BASE) + size > _STACK_LIMIT:
            raise _Unsupported
        return range(address, address + size)

    def _slot(self, token: str) -> int:
        match = _STACK.fullmatch(token)
        if not match:
            raise _Unsupported
        return self._read_reg(match[1]) + int(match[2] or '0', 16)

    def _read(self, token: str, bits: int, *, full_immediate: bool = False) -> int:
        if _IMM.fullmatch(token):
            value = _number(token)
            if bits == 64 and not full_immediate and _signed(value, 64) != _signed(value, 32):
                raise _Unsupported
            return _unsigned(value, bits)
        if _width(token) != bits:
            raise _Unsupported
        if token in _REGS:
            return self._read_reg(token)
        span = self._stack_range(self._slot(token), 4)
        return int.from_bytes(bytes(self.stack[i] for i in span), 'little')

    def _write(self, token: str, value: int) -> None:
        value = _unsigned(value, _width(token))
        if token in _REGS:
            self.regs[_REGS[token][0]] = value  # An x64 r32 write always zero-extends.
        else:
            span = self._stack_range(self._slot(token), 4)
            self.stack.update(zip(span, value.to_bytes(4, 'little'), strict=True))

    def _compare(self, condition: str) -> bool:
        if self.condition is None or condition not in _CONDITIONS:
            raise _Unsupported
        return _matches(condition, *self.condition)

    def _step_data(self, op: str, args: list[str]) -> None:
        match op, args:
            case 'mov', [dst, src]:
                self._write(dst, self._read(src, _width(dst), full_immediate=dst in _REGS))
            case 'movsxd', [dst, src] if dst in _REGS and _width(dst) == 64 and src in _REGS:
                self._write(dst, _signed(self._read(src, 32), 32))
            case 'lea', [dst, src] if dst in _REGS:
                expr = _LEA.fullmatch(src)
                if not expr:
                    raise _Unsupported
                first, first_scale, index, scale, offset = expr.groups()
                if _width(first) != 64 or (index and _width(index) != 64):
                    raise _Unsupported
                value = self._read_reg(first) * int(first_scale or '1')
                if offset:
                    value += _number(offset.lstrip('+'))
                if index:
                    value += self._read_reg(index) * int(scale)
                self._write(dst, value)
            case 'cmp', [dst, src]:
                bits = _width(dst)
                self.condition = self._read(dst, bits), self._read(src, bits), bits
            case 'test', [dst, src] if dst == src and dst in _REGS:
                # TEST reg,reg sets the modeled flags as CMP reg,0 does.
                self.condition = self._read_reg(dst), 0, _width(dst)
            case 'test', [low, mask] if low in _LOW_BYTE and _IMM.fullmatch(mask):
                value = _number(mask)
                if not -128 <= value <= 255:
                    raise _Unsupported
                self.condition = self._read_reg(_LOW_BYTE[low]) & value & 0xff, 0, 8
            case 'neg', [dst] if dst in _REGS:
                self._write(dst, -self._read_reg(dst))
                self.condition = None
            case 'push', [reg] if reg in _SAVED:
                self.regs['rsp'] -= 8
                for offset, i in enumerate(self._stack_range(self.regs['rsp'], 8)):
                    if reg in self.regs:
                        self.stack[i] = (self.regs[reg] >> (8 * offset)) & 0xff
                    else:
                        self.stack.pop(i, None)
            case 'pop', [reg] if reg in _SAVED:
                span = self._stack_range(self.regs['rsp'], 8)
                if all(i in self.stack for i in span):
                    self.regs[reg] = int.from_bytes(bytes(self.stack[i] for i in span), 'little')
                else:
                    self.regs.pop(reg, None)
                self.regs['rsp'] += 8
            case 'xor', [dst, src] if dst == src and dst in _REGS:
                self._write(dst, 0)
                self.condition = None
            case op, [dst, src] if op in _BINARY:
                bits = _width(dst)
                self._write(dst, _BINARY[op](self._read(dst, bits), self._read(src, bits)))
                if op in ('and', 'or', 'xor'):
                    # Logical ops clear CF and OF, so the flags equal CMP dst,0 for every
                    # modeled condition; keep them so a following cmov/branch can read ZF/SF.
                    self.condition = self._read(dst, bits), 0, bits
                else:
                    self.condition = None  # ADD/SUB leave CF/OF outside the CMP model.
            case ('shr' | 'sar' | 'shl'), [dst, count]:
                bits = _width(dst)
                value = self._read(dst, bits)
                shift = _number(count)
                if not 0 <= shift <= 255:
                    raise _Unsupported
                shift &= bits - 1
                if op == 'sar':
                    value = _signed(value, bits)
                self._write(dst, value << shift if op == 'shl' else value >> shift)
                if shift:
                    self.condition = None
            case op, [dst, src] if op.startswith('cmov') and dst in _REGS and src in _REGS:
                bits = _width(dst)
                if bits != _width(src):
                    raise _Unsupported
                if self._compare(op[4:]):
                    self._write(dst, self._read(src, bits))
            case 'sbb', [dst, src] if dst == src and dst in _REGS:
                self._write(dst, -int(self._compare('b')))
                self.condition = None
            case 'imul', [dst, src] if dst in _REGS and src in _REGS:
                bits = _width(dst)
                self._write(dst, self._read(dst, bits) * self._read(src, bits))
                self.condition = None
            case 'imul', [dst, src, imm] if dst in _REGS and _IMM.fullmatch(imm):
                bits = _width(dst)
                self._write(dst, self._read(src, bits) * self._read(imm, bits))
                self.condition = None
            case 'movzx', [dst, src] if dst in _REGS and src in _MOVZX_SRC:
                alias, shift = _MOVZX_SRC[src]
                self._write(dst, (self._read_reg(alias) >> shift) & 0xFF)
            case ('nop' | 'data16' | 'cs'), _:
                pass  # Alignment padding and long-NOP encodings have no effect.
            case 'xchg', [left, right] if left == right:
                pass  # xchg reg,reg (e.g. xchg ax,ax) is a two-byte NOP.
            case _:
                raise _Unsupported

    def run(
        self, block: _Block, *, start: int = 0, stop: int | None = None,
        on_call: Callable[[_Insn], _Comparison | None] | None = None,
    ) -> _Comparison | None:
        index = start
        while self.steps and index < len(block.code):
            self.steps -= 1
            insn = block.code[index]
            op, args = insn.op, insn.args
            if index == stop:
                left, right = self._read(args[0], 32), self._read(args[1], 32)
                self.condition = left, right, 32
                return _decisive_comparison(block, index, left, right)
            index += 1
            if op == 'ret' and not args and stop is None:
                self.return_address = insn.address
                return None
            if op == 'call' and on_call and len(args) == 1:
                result = on_call(insn)
                if result is not None:
                    return result
            elif op.startswith('j') and len(args) == 1:
                target = block.indices[_target(args[0])]
                if op == 'jmp' or self._compare(op[1:]):
                    index = target
            else:
                self._step_data(op, args)
        raise _Unsupported


def _trace_caller(
    machine: _Machine, blocks: dict[str, _Block], call: _Insn, report_return: int,
) -> CallerPath | None:
    block = blocks['process_input']
    site = block.indices[call.address] + 1
    if site + 2 >= len(block.code):
        return None
    test, jump = block.code[site:site + 2]
    if test.op != 'test' or test.args != ['eax', 'eax'] or jump.op not in ('je', 'jne'):
        return None
    decision = _decisive_comparison(block, site, _unsigned(report_return, 32), 0)
    if decision.successor is None or decision.taken is None:
        return None
    index = decision.successor
    while machine.steps and index < len(block.code):
        machine.steps -= 1
        insn = block.code[index]
        index += 1
        if insn.op == 'ret' and not insn.args:
            if machine.regs['rsp'] != _STACK_BASE or any(
                i in machine.stack for i in machine._stack_range(_STACK_BASE, 8)
            ):
                return None
            return CallerPath(test.address, jump.address, jump.op,
                              decision.taken, insn.address, False)
        if insn.op in ('call', 'jmp') and len(insn.args) == 1:
            address = _target(insn.args[0])
            if insn.args[0].endswith(' <write_report>'):
                if any(address in section.indices for section in blocks.values()):
                    return None
                return CallerPath(test.address, jump.address, jump.op,
                                  decision.taken, insn.address, True)
            if insn.op != 'jmp':
                return None
            index = block.indices[address]
        else:
            machine._step_data(insn.op, insn.args)
    return None


def _comparison(
    blocks: dict[str, _Block], input_value: int, *, follow: bool, verify_caller: bool,
) -> _Comparison:
    if not 0 <= input_value < (1 << 31):
        raise _Unsupported
    report = blocks['should_report']
    sites = [ix for ix, (insn, jump) in enumerate(zip(report.code, report.code[1:]))
             if insn.op == 'cmp' and jump.op.startswith('j') and jump.op[1:] in _CONDITIONS]
    if len(sites) != 1:
        raise _Unsupported
    stop = sites[0]
    args = report.code[stop].args
    if len(args) != 2 or args[0] not in _REGS or _width(args[0]) != 32 or not _IMM.fullmatch(args[1]):
        raise _Unsupported
    machine = _Machine(input_value)
    called_helper = False

    def visit(call: _Insn) -> _Comparison | None:
        nonlocal called_helper
        token = call.args[0]
        target = _target(token)
        if not called_helper:
            if not token.endswith(' <transform_input>'):
                raise _Unsupported
            if 'transform_input' not in blocks:
                raise _Withheld
            name = 'transform_input'
        else:
            name = 'should_report'
        block = blocks[name]
        if target != block.code[0].address or not token.endswith(f' <{name}>'):
            raise _Unsupported
        original_sp = machine.regs['rsp']
        machine.regs['rsp'] -= 8
        return_slot = machine._stack_range(machine.regs['rsp'], 8)
        for i in return_slot:
            machine.stack.pop(i, None)
        if called_helper:
            comparison = machine.run(block, stop=stop)
            if comparison is None or not follow or comparison.successor is None:
                return comparison
            try:
                machine.run(block, start=comparison.successor)
                if (machine.regs['rsp'] == original_sp - 8
                        and not any(i in machine.stack for i in return_slot)):
                    eax = _signed(machine._read_reg('eax'), 32)
                    comparison = comparison._replace(report_return=eax, ret_site=machine.return_address)
                    if verify_caller:
                        machine.regs['rsp'] = original_sp
                        comparison = comparison._replace(
                            caller=_trace_caller(machine, blocks, call, eax),
                        )
            except (_Unsupported, KeyError):
                pass  # A downstream gap does not invalidate the computed comparison.
            return comparison
        machine.run(block)
        if machine.regs['rsp'] != original_sp - 8:
            raise _Unsupported
        machine.regs['rsp'] = original_sp
        called_helper = True
        return None

    result = machine.run(blocks['process_input'], on_call=visit)
    if result is None:
        raise _Unsupported
    return result


def _evaluations(
    disassembly: str, inputs: list[int], *, follow: bool = False, verify_caller: bool = False,
) -> Iterator[tuple[int, _Comparison, _Status]]:
    try:
        if len(disassembly) > 10_000:
            raise _Unsupported
        blocks = _parse(disassembly)
    except (ValueError, IndexError):
        for value in inputs:
            yield value, _UNKNOWN, 'unsupported'
        return
    for value in inputs:
        try:
            yield value, _comparison(blocks, value, follow=follow,
                                     verify_caller=verify_caller), 'computed'
        except _Withheld:
            yield value, _UNKNOWN, 'helper_unavailable'
        except (_Unsupported, KeyError):
            yield value, _UNKNOWN, 'unsupported'


def evaluate_operands(disassembly: str, inputs: list[int]) -> list[OperandEvidence]:
    """Return signed CMP operands when supported, without reporting direction."""
    return [{'input': value, 'operand': result.operand, 'status': status}
            for value, result, status in _evaluations(disassembly, inputs)]


def evaluate_jumps(disassembly: str, inputs: list[int]) -> list[JumpEvidence]:
    """Return the operand and decisive jump direction without interpreting either outcome."""
    return [{'input': value, 'operand': result.operand, 'taken': result.taken, 'status': status}
            for value, result, status in _evaluations(disassembly, inputs)]


def evaluate_successors(disassembly: str, inputs: list[int]) -> list[SuccessorEvidence]:
    """Return the selected successor's signed EAX result, stopping inside should_report."""
    return [{'input': value, 'operand': result.operand, 'taken': result.taken, 'status': status,
             'report_return': result.report_return}
            for value, result, status in _evaluations(disassembly, inputs, follow=True)]


def verify_paths(disassembly: str, inputs: list[int]) -> list[PathEvidence]:
    """Verify scoped caller reachability without entering write_report or a native program."""
    return [{
        'input': value, 'operand': result.operand, 'taken': result.taken, 'status': status,
        'report_return': result.report_return, 'comparison_site': result.site,
        'report_ret_site': result.ret_site, 'caller': result.caller,
    } for value, result, status in _evaluations(disassembly, inputs, follow=True, verify_caller=True)]
