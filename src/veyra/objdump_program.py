"""Read GNU objdump PE/x64 text and follow bounded concrete paths without executing code."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .branch_values import _COND, _REGS, _STACK_BASE, _Block, _Insn, _Machine, _signed, _Unsupported
from .evidence import read_bytes

_SYMBOL = re.compile(r'[A-Za-z_.$][A-Za-z0-9_.$@-]{0,127}')
_HEADER = re.compile(r'([0-9a-fA-F]{1,16}) <([^<>]+)>:')
_LINE = re.compile(r'\s*([0-9a-fA-F]{1,16}):\s+(\S.*)')
_DEST = re.compile(r'([0-9a-fA-F]{1,16})(?: <[^<>]+>)?')
_RAW_BYTE = re.compile(r'[0-9a-fA-F]{2}')
_FORMAT = re.compile(r'(?m)^\S.*:\s+file format pei-x86-64\s*$')
_DEPTH = 4
_JUMPS = frozenset(f'j{suffix}' for suffix in _COND)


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
    target: str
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

    return Program(hashlib.sha256(raw).hexdigest(), select(entry), select(target), usable, names)


def verify_input(program: Program, value: int) -> dict:
    """Stop at the target edge, a valid entry return, or an unresolved instruction."""
    machine = _Machine(value)
    frames: list[tuple[str, int, int]] = []
    evidence = []
    body, index, sp = program.entry, 0, _STACK_BASE
    decisive = None
    site = body

    def finish(finding: str, reason: str | None = None) -> dict:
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
                if not frames:
                    return finish('returns_without_target')
                eax = machine.regs.get('rax')
                evidence.append({'address': site, 'kind': 'return', 'function': program.names.get(body),
                                 'eax': None if eax is None else _signed(eax, 32)})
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
                if destination not in program.blocks:
                    raise _Unsupported('direct callee body is unavailable')
                if len(frames) == _DEPTH:
                    raise _Unsupported('direct call depth exceeded')
                evidence.append({'address': site, 'kind': 'call', 'callee': destination,
                                 'function': program.names.get(destination)})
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
                evidence.append({'address': site, 'kind': 'branch', 'mnemonic': op,
                                 'taken': taken, 'successor': block.code[index].address})
            elif op == 'test' and len(args) == 2 and args[0] == args[1] and args[0] in _REGS:
                reg = args[0]
                machine.condition = machine._read_reg(reg), 0, _REGS[reg][1]
            else:
                machine._step_data(op, args)
        raise _Unsupported('instruction budget exhausted')
    except (_Unsupported, KeyError) as exc:
        reason = (str(exc) if isinstance(exc, _Unsupported) and exc.args else
                  'instruction or register state outside the verifier subset')
        return finish('unknown', reason)
