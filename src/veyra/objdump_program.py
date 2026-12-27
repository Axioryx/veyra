"""Read GNU objdump PE/x64 text and follow bounded concrete paths without executing code."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .branch_values import (
    _CONDITIONS,
    _IMM,
    _REGS,
    _STACK_BASE,
    _Block,
    _Insn,
    _Machine,
    _signed,
    _Unsupported,
)
from .evidence import read_bytes

_SYMBOL = re.compile(r'[A-Za-z_.$][A-Za-z0-9_.$@-]{0,127}')
_HEADER = re.compile(r'([0-9a-fA-F]{1,16}) <([^<>]+)>:')
_LINE = re.compile(r'\s*([0-9a-fA-F]{1,16}):\s+(\S.*)')
_DEST = re.compile(r'([0-9a-fA-F]{1,16})(?: <[^<>]+>)?')
_RAW_BYTE = re.compile(r'[0-9a-fA-F]{2}')
_FORMAT = re.compile(r'(?m)^\S.*:\s+file format pei-x86-64\s*$')
_DEPTH = 4
_JUMPS = frozenset(f'j{suffix}' for suffix in _CONDITIONS)
_OUTPUT = re.compile(r'DWORD PTR \[([a-z0-9]+)(\+0x[0-9a-f]{1,4})?\]')
_VOLATILE = ('rax', 'rcx', 'rdx', 'r8', 'r9', 'r10', 'r11')
_ALL_BITS = (1 << 64) - 1


def _address(token: str) -> str:
    return f'@{int(token, 16):x}'


def _destination(insn: _Insn) -> str:
    match = _DEST.fullmatch(insn.args[0]) if len(insn.args) == 1 else None
    if match is None:
        raise _Unsupported('indirect or unrecognized control transfer')
    return _address(match[1])


@dataclass(frozen=True)
class Program:
    digest: str
    entry: str
    target: str | None
    blocks: dict[str, _Block]
    names: dict[str, str]

    def disassembly(self) -> str:
        """Bound the comparison-model input to direct callees of the selected entry."""
        pending = [self.entry]
        seen = set()
        lines = []
        length = 0
        while pending and len(seen) < 8:
            address = pending.pop()
            if address in seen or address == self.target or address not in self.blocks:
                continue
            seen.add(address)
            block = self.blocks[address]
            label = self.names.get(address) or 'unnamed'
            section = [f'{address} <{label}>:']
            for insn in block.code:
                section.append(f'{insn.address}: {insn.op} {",".join(insn.args)}'.rstrip())
                if insn.op == 'call':
                    try:
                        pending.append(_destination(insn))
                    except _Unsupported:
                        pass
            text = '\n'.join(section)
            length += len(text)
            if length > 10_000:
                raise ValueError('Scoped disassembly exceeds the local model input limit.')
            lines.append(text)
        return '\n\n'.join(lines)


def load_program(path: Path, entry: str, target: str) -> Program:
    """Select two distinct symbols from a regular, bounded disassembly text file."""
    if entry == target or any(not _SYMBOL.fullmatch(name) for name in (entry, target)):
        raise ValueError('Choose distinct entry and target symbols using plain symbol names.')
    raw = read_bytes(path)
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise ValueError('Expected a UTF-8 GNU objdump listing.') from None
    if not _FORMAT.search(text):
        raise ValueError('Expected a GNU objdump listing for Windows PE x86-64.')
    return _parse_program(text, hashlib.sha256(raw).hexdigest(), entry, target)


def _parse_program(text: str, digest: str, entry: str, target: str | None) -> Program:
    blocks = {}
    names = {}
    by_name: dict[str, list[str]] = {}
    code: list[_Insn] | None = None
    addresses = set()
    for line in text.splitlines():
        if header := _HEADER.fullmatch(line):
            address, name = _address(header[1]), header[2]
            if address in blocks:
                raise ValueError('Duplicate function start in the listing.')
            code = []
            blocks[address] = _Block(code, {})
            if _SYMBOL.fullmatch(name):
                names[address] = name
                by_name.setdefault(name, []).append(address)
        elif code is not None and (match := _LINE.fullmatch(line)):
            address = _address(match[1])
            op, *rest = match[2].split(maxsplit=1)
            if _RAW_BYTE.fullmatch(op):
                raise ValueError('Export Intel syntax with --no-show-raw-insn.')
            if address in addresses:
                raise ValueError('Duplicate instruction address in the listing.')
            if code and int(address[1:], 16) <= int(code[-1].address[1:], 16):
                raise ValueError('Instruction addresses must increase within each function.')
            addresses.add(address)
            args = [arg.strip() for arg in rest[0].split(',')] if rest else []
            code.append(_Insn(address, op, args))
        elif line.startswith('Disassembly of section '):
            code = None
        elif code is not None and line.strip():
            # A non-instruction line is an execution barrier, not invisible fallthrough.
            code = None
    usable = {address: _Block(block.code, {insn.address: i for i, insn in enumerate(block.code)})
              for address, block in blocks.items() if block.code and block.code[0].address == address}

    def select(name: str) -> str:
        matches = by_name.get(name, [])
        if len(matches) != 1 or matches[0] not in usable:
            raise ValueError(f'Expected exactly one complete listing entry for {name}.')
        return matches[0]

    return Program(digest, select(entry), select(target) if target else None, usable, names)


def _trace_program(listing: str) -> Program:
    if len(listing) > 10_000:
        raise ValueError('Cross-function listing exceeds the evidence limit.')
    return _parse_program(listing, hashlib.sha256(listing.encode()).hexdigest(), 'entry', None)


def trace_function_returns(listing: str, inputs: list[int]) -> list[dict]:
    """Interpret scoped, headerless objdump text from one benchmark listing in isolation."""
    program = _trace_program(listing)
    return [verify_input(program, value) for value in inputs]


class _PrefixMachine(_Machine):
    """Model only bounded DWORD stores via a declared, write-only output pointer in RDX."""

    def __init__(self, value: int, output_words: int, opaque: str | None = None):
        super().__init__(value)
        self.output_extent = output_words * 4
        self.pointers = {'rdx'} if output_words else set()
        self.return_sources: dict[str, str] = {}
        self.opaque = opaque
        # For a non-concrete register, only these bits may be one. A bit in
        # this mask is not a known one. Concrete registers live in self.regs.
        self.possible_ones: dict[str, int] = {}
        self.flag_return_source: str | None = None

    def _forget(self, base: str, possible_ones: int = _ALL_BITS) -> None:
        self.regs.pop(base, None)
        self.return_sources.pop(base, None)
        self.pointers.discard(base)
        self.possible_ones[base] = possible_ones

    def _depends_on_opaque(self, reg: str) -> bool:
        return reg in _REGS and _REGS[reg][0] in self.possible_ones

    def _possible_ones(self, operand: str, bits: int) -> int:
        if self._depends_on_opaque(operand):
            return self.possible_ones[_REGS[operand][0]] & ((1 << bits) - 1)
        return self._read(operand, bits)

    def _write_masked(self, dst: str, possible_ones: int) -> None:
        # A width-truncated mask also models the implicit zero-extension of
        # a 32-bit destination.
        if possible_ones:
            self._forget(_REGS[dst][0], possible_ones)
        else:
            self._write(dst, 0)

    def skip_opaque_call(self) -> None:
        # The contract promises normal ABI return without mutation of caller memory.
        # It does NOT promise any particular result, volatile register, or flag.
        for base in _VOLATILE:
            self._forget(base)
        self.condition = None
        self.flag_return_source = None

    def _write(self, token: str, value: int) -> None:
        if token in _REGS:
            base = _REGS[token][0]
            self.pointers.discard(base)
            self.possible_ones.pop(base, None)
            self.return_sources.pop(base, None)
        super()._write(token, value)

    def _step_data(self, op: str, args: list[str]) -> None:
        if op == 'test' and len(args) == 2 and args[0] == args[1] and args[0] in _REGS:
            self.flag_return_source = self.return_sources.get(_REGS[args[0]][0])
            if self._depends_on_opaque(args[0]):
                self.condition = None
                return
        elif op not in ('mov', 'lea', 'movsxd', 'movzx', 'nop', 'push', 'pop',
                        'data16', 'cs', 'xchg') and not op.startswith('cmov'):
            self.flag_return_source = None
        if self.opaque and op == 'and' and len(args) == 2 and args[0] in _REGS:
            dst, src = args
            base, bits = _REGS[dst]
            valid_source = _REGS[src][1] == bits if src in _REGS else _IMM.fullmatch(src)
            if (base != 'rsp' and valid_source
                    and (self._depends_on_opaque(dst) or self._depends_on_opaque(src))):
                possible_ones = self._possible_ones(dst, bits) & self._possible_ones(src, bits)
                self._write_masked(dst, possible_ones)
                # AND-zero and CMP 0,0 agree for the condition codes modeled here.
                self.condition = None if possible_ones else (0, 0, bits)
                return
        if self.opaque and len(args) == 2 and all(reg in _REGS for reg in args):
            dst, src = args
            base, bits = _REGS[dst]
            same_width = bits == _REGS[src][1]
            if (same_width and base != 'rsp'
                    and (op == 'add' and any(self._depends_on_opaque(reg) for reg in args)
                         or op.startswith('cmov') and op[4:] in _CONDITIONS
                         and (self.condition is None or
                              self._compare(op[4:]) and self._depends_on_opaque(src)))):
                self._forget(base)
                if op == 'add':
                    self.condition = None
                return
        if op == 'mov' and len(args) == 2:
            dst, src = args
            if src in self.pointers:
                if dst == 'rsp' or _REGS.get(dst) != (dst, 64):
                    raise _Unsupported('output pointer escapes the replay subset')
                self.regs.pop(dst, None)
                self.return_sources.pop(dst, None)
                self.possible_ones.pop(dst, None)
                self.pointers.add(dst)
                return
            output = _OUTPUT.fullmatch(dst)
            if output and output[1] in self.pointers:
                offset = int(output[2] or '0', 16)
                if offset % 4 or offset + 4 > self.output_extent:
                    raise _Unsupported('store outside the declared output buffer')
                # A bounded store of an unknown value is safe in this write-only region.
                if not (self._depends_on_opaque(src) and _REGS[src][1] == 32):
                    self._read(src, 32)
                return
            if dst in _REGS and src in _REGS:
                base, bits = _REGS[dst]
                if self._depends_on_opaque(src) and base != 'rsp' and bits == _REGS[src][1]:
                    self._write_masked(dst, self._possible_ones(src, bits))
                    return
                origin = self.return_sources.get(_REGS[src][0])
                super()._step_data(op, args)
                if origin:
                    self.return_sources[_REGS[dst][0]] = origin
                return
        if op == 'pop' and len(args) == 1:
            self.return_sources.pop(args[0], None)
            self.possible_ones.pop(args[0], None)
        if op in ('push', 'pop') and len(args) == 1 and args[0] in self.pointers:
            if op == 'push':
                raise _Unsupported('output pointer escapes the replay subset')
            self.pointers.remove(args[0])
        super()._step_data(op, args)


def trace_function_prefix(listing: str, inputs: list[int], *, output_words: int = 0) -> list[dict]:
    """Trace ABI arguments and returns without executing the binary or reading its output."""
    if not 0 <= output_words <= 64:
        raise ValueError('A modeled output buffer may have at most 64 DWORDs.')
    program = _trace_program(listing)
    return [_verify(program, value, _PrefixMachine(value, output_words)) for value in inputs]


def trace_contract_prefix(listing: str, inputs: list[int], *, output_words: int,
                          opaque: str) -> list[dict]:
    """Replay under an explicit pure, normally returning ABI contract for one absent helper."""
    if not 0 <= output_words <= 64 or not _SYMBOL.fullmatch(opaque):
        raise ValueError('Invalid opaque-call replay contract.')
    program = _trace_program(listing)
    if opaque in program.names.values():
        raise ValueError('An opaque call contract cannot replace a listed implementation.')
    return [_verify(program, value, _PrefixMachine(value, output_words, opaque)) for value in inputs]


def verify_input(program: Program, value: int) -> dict:
    """Check reachability, or trace the entry return when no target is selected."""
    return _verify(program, value, _Machine(value))


def _verify(program: Program, value: int, machine: _Machine) -> dict:
    tracing = program.target is None
    prefix = machine if isinstance(machine, _PrefixMachine) else None
    frames: list[tuple[str, int, int]] = []
    evidence = []
    body, index, sp = program.entry, 0, _STACK_BASE
    decisive = None
    site = body

    def finish(finding: str, reason: str | None = None) -> dict:
        if tracing:
            if reason:
                evidence.append({'address': site, 'kind': 'gap', 'detail': reason})
            eax = machine.regs.get('rax')
            result = {'input': value, 'events': evidence, 'stop': site,
                      'result': None if reason or eax is None else _signed(eax, 32)}
            if prefix is not None:
                result['completed'] = reason is None
            return result
        evidence.append({'address': site, 'kind': 'gap' if reason else 'terminal',
                         'detail': reason or finding})
        citations = ([decisive, site] if reason is None and decisive is not None else [site])
        return {'input': value, 'finding': finding, 'citations': citations, 'evidence': evidence}

    try:
        while machine.steps:
            block = program.blocks[body]
            if index >= len(block.code):
                raise _Unsupported('function body ended without a modeled return or branch')
            machine.steps -= 1
            insn = block.code[index]
            site, op, args = insn.address, insn.op, insn.args
            index += 1
            if op == 'ret' and not args:
                if machine.regs['rsp'] != sp or any(i in machine.stack for i in machine._stack_range(sp, 8)):
                    raise _Unsupported('unverified return stack state')
                if (tracing and 'rax' not in machine.regs
                        and not (prefix is not None and prefix._depends_on_opaque('eax'))):
                    raise _Unsupported('return value is unknown')
                if not frames:
                    return finish('returns_without_target')
                eax = machine.regs.get('rax')
                function = program.names.get(body)
                if function and prefix is not None and eax is not None:
                    prefix.return_sources['rax'] = function
                event = {'address': site, 'kind': 'return', 'function': function,
                         'eax': None if eax is None else _signed(eax, 32)}
                if tracing:
                    event['saved'] = {name: _signed(machine._read_reg(name), 32)
                                      for name in ('ebx', 'esi') if 'r' + name[1:] in machine.regs}
                evidence.append(event)
                machine.regs['rsp'] = sp + 8
                body, index, sp = frames.pop()
            elif op in ('call', 'jmp'):
                destination = _destination(insn)
                if destination == program.target:
                    return finish('reaches_target')
                if op == 'jmp':
                    if destination not in block.indices:
                        raise _Unsupported('jump leaves the modeled function')
                    index = block.indices[destination]
                    continue
                call = {'address': site, 'kind': 'call', 'callee': destination,
                        'function': program.names.get(destination)}
                if tracing:
                    if prefix is not None:
                        # An unknown or pointer-valued argument is not a numeric observation.
                        for reg in ('ecx', 'edx'):
                            base = _REGS[reg][0]
                            if base in machine.regs:
                                call[reg] = _signed(machine._read_reg(reg), 32)
                                if source := prefix.return_sources.get(base):
                                    call[f'{reg}_return_source'] = source
                    else:
                        call['ecx'] = _signed(machine._read_reg('ecx'), 32)
                    if destination not in program.blocks:
                        # The annotation identifies the missing dependency, never its return.
                        label = args[0].partition(' <')[2].removesuffix('>')
                        call['function'] = label if _SYMBOL.fullmatch(label) else None
                        if prefix is not None:
                            call['missing_body'] = True
                            if prefix.opaque and call['function'] == prefix.opaque:
                                call['opaque'] = True
                                evidence.append(call)
                                prefix.skip_opaque_call()
                                continue
                        evidence.append(call)
                if destination not in program.blocks:
                    raise _Unsupported('direct callee body is unavailable')
                if len(frames) == _DEPTH:
                    raise _Unsupported('direct call depth exceeded')
                evidence.append(call)
                frames.append((body, index, sp))
                body, index, sp = destination, 0, machine.regs['rsp'] - 8
                machine.regs['rsp'] = sp
                for i in machine._stack_range(sp, 8):
                    machine.stack.pop(i, None)
            elif op in _JUMPS:
                destination = _destination(insn)
                if destination not in block.indices or index >= len(block.code):
                    raise _Unsupported('unresolved conditional successor')
                taken = machine._compare(op[1:])
                if taken:
                    index = block.indices[destination]
                decisive = site
                branch = {'address': site, 'kind': 'branch', 'mnemonic': op,
                          'taken': taken, 'successor': block.code[index].address}
                if prefix is not None:
                    branch['in_entry'] = not frames
                    branch['flag_return_source'] = prefix.flag_return_source
                evidence.append(branch)
            else:
                caller = (tracing and not frames and args and args[0] not in ('rsp', 'rbp')
                          and op not in ('push', 'pop', 'cmp', 'test'))
                if caller:
                    operation = {'address': site, 'kind': 'caller',
                                 'instruction': f'{op} {",".join(args)}'}
                    if (op in ('add', 'sub') and len(args) == 2 and args[0] == 'eax'
                            and not (prefix is not None and any(
                                prefix._depends_on_opaque(reg) for reg in args))):
                        # Snapshot before EAX is overwritten, including restored register sources.
                        operation['operands'] = [_signed(machine._read(arg, 32), 32)
                                                 for arg in args]
                machine._step_data(op, args)
                if caller:
                    evidence.append(operation)
        raise _Unsupported('instruction budget exhausted')
    except (_Unsupported, KeyError) as exc:
        reason = (str(exc) if isinstance(exc, _Unsupported) and exc.args else
                  'instruction or register state outside the verifier subset')
        return finish('unknown', reason)
