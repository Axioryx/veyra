"""Build a supervised corpus from fixed benign programs and observed native execution."""

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field

from .behaviour_bench import _Digest, _digest, _Id, _load, _Row
from .behaviour_lab import (
    _branch_source,
    _compile_fixture,
    _Fixture,
    _native_tools,
    _path_tool,
    _report_outcome,
    _run,
    _toolchain,
    public_branch_families,
)
from .branch_bench import (
    _MISSING_TRANSFORM,
    INSTRUCTIONS,
    BranchAnswer,
    _blocks,
    _checked_private,
    _evidence,
    _mask_transform,
)
from .branch_trace import (
    CHAIN_INSTRUCTIONS,
    TRACE_INSTRUCTIONS,
    ChainAnswer,
    TraceAnswer,
    observed_steps,
    trace_probe,
    validate_trace,
)
from .evidence import read_bytes


@dataclass(frozen=True, slots=True)
class _Program:
    name: str
    expression: str
    mnemonic: Literal['jbe', 'jl', 'jne']
    threshold: int
    taken_writes: bool
    pairs: tuple[tuple[int, int], tuple[int, int]]
    split: Literal['train', 'validation'] = 'train'


_PROGRAMS = (
    _Program('weighted-product', '(input & 7) * (input >> 3)', 'jl', 10, True, ((11, 23), (17, 31))),
    _Program('quadratic-scale', '(input * input) / 12', 'jbe', 30, True, ((17, 21), (18, 24))),
    _Program('stepped-offset', 'input - (input / 5) * 4', 'jbe', 14, False, ((52, 83), (53, 87))),
    _Program('signed-product', 'input * (input - 12)', 'jl', 0, True, ((3, 12), (11, 16))),
    _Program('gray-bucket', '(input ^ (input >> 1)) & 3', 'jbe', 1, False, ((0, 2), (4, 6))),
    _Program('packed-rotation', '((input << 1) | (input >> 7)) & 255', 'jbe', 11, False,
             ((3, 10), (142, 129))),
    _Program('tiered-fee', 'input % 2 ? input + 7 : input - 5', 'jl', 16, True, ((10, 11), (14, 15))),
    _Program('nibble-difference', '((input >> 4) & 15) - (input & 15)', 'jl', -2, False,
             ((20, 49), (39, 66))),
    _Program('block-score', '(input % 9) * 3 + input / 9', 'jbe', 18, True,
             ((18, 26), (28, 35)), 'validation'),
    _Program('exact-grade', 'input % 3 + (input >> 3)', 'jne', 7, False,
             ((49, 50), (56, 57)), 'validation'),
)
# These benign transforms are distinct families, not threshold variants of the pilot programs.
# Each added family pairs one larger-input write with one smaller-input write.
_EXPANDED_PROGRAMS = (
    _Program('folded-bits', '(input ^ (input >> 2)) & 15', 'jbe', 8, True, ((8, 10), (72, 45))),
    _Program('dual-remainders', 'input % 11 - input % 5', 'jl', 3, False, ((21, 47), (76, 59))),
    _Program('offset-square', '(input - 32) * (input - 32) / 16', 'jbe', 25, True,
             ((11, 52), (53, 12))),
    _Program('cap-then-offset', 'input > 44 ? 88 - input : input + 3', 'jl', 21, True,
             ((17, 67), (68, 25))),
    _Program('low-pair-product', '(input & 3) * ((input >> 2) & 7)', 'jbe', 4, False,
             ((72, 78), (66, 43))),
    _Program('conditional-remainder', 'input % 3 == 0 ? input / 3 : input % 17', 'jl', 10, True,
             ((18, 46), (76, 60))),
    _Program('fold-overlap', '((input >> 1) | (input >> 4)) & 7', 'jne', 4, True,
             ((9, 56), (8, 5))),
    _Program('seventh-credit', 'input - 11 * (input / 7)', 'jl', -19, False, ((48, 66), (36, 35))),
    _Program('triangular-credit', '(input * (input + 1) / 2) % 29', 'jbe', 14, True,
             ((68, 75), (65, 40))),
    _Program('mixed-nibbles', '((input << 2) ^ (input >> 1)) & 63', 'jl', 32, True,
             ((16, 45), (75, 56))),
    _Program('weighted-tens', '(input % 10) * 4 - input / 10', 'jbe', 12, False,
             ((32, 55), (85, 71))),
    _Program('odd-absolute', 'input & 1 ? 34 - input : input - 21', 'jl', 0, True,
             ((49, 64), (20, 19))),
    _Program('constant-overshoot', '(input * 3 + 5) % 16', 'jne', 7, True, ((70, 75), (54, 36))),
    _Program('rounded-taper', '(input + 3) / 7 + (96 - input) / 11', 'jl', 11, False,
             ((39, 44), (74, 45))),
    _Program('three-mode', 'input % 3 == 0 ? input / 2 : input % 3 == 1 ? 9 - input : input + 6',
             'jl', 6, True, ((29, 55), (84, 70))),
    _Program('bit-stride-cost', '((input & 0x55) >> 1) - ((input & 0x2a) << 1)', 'jl', -16, True,
             ((46, 64), (32, 16))),
    _Program('bucket-fence', '(input >> 3) == 5 ? (input & 7) - 2 : (input >> 2) + 1', 'jne', 4,
             False, ((45, 46), (63, 15))),
    _Program('signed-foldback', 'input > 29 ? 29 - input / 2 : input % 13 - 8', 'jl', -3, True,
             ((4, 12), (73, 50))),
    _Program('tempered-counter', '(input & 15) + ((input >> 4) << 1) - 9', 'jl', 9, True,
             ((46, 53), (79, 67))),
    _Program('midpoint-product', '(input - 26) * (input % 6 - 1)', 'jl', 8, False,
             ((44, 61), (18, 13))),
    _Program('double-bias', 'input + (input ^ 0x35) - 73', 'jl', 0, True, ((59, 61), (62, 29))),
    _Program('capped-sum', '(input > 40 ? 40 : input) + input % 9 - 17', 'jbe', 20, True,
             ((13, 33), (36, 35))),
    _Program('reverse-chunks', '(input % 8) * 8 + 7 - (input >> 3)', 'jl', 29, False,
             ((24, 52), (82, 63))),
    _Program('centred-slices', '(input - 45) / 4 + (input & 3)', 'jl', 0, True, ((40, 62), (32, 31))),
    _Program('uneven-quotient', '(input + 7) / 9 - (input ^ 6) / 12', 'jne', 3, True,
             ((60, 72), (38, 27))),
    _Program('gated-lane', '(input & 6) == 4 ? (input >> 1) + 2 : input % 13', 'jl', 12, False,
             ((76, 82), (69, 43))),
    _Program('time-bucket-distance', 'input % 17 > 8 ? 17 - input % 17 : input % 17', 'jbe', 4,
             True, ((22, 51), (80, 64))),
    _Program('quotient-mask', '(input / 3) & (input / 5)', 'jne', 0, True, ((37, 53), (20, 7))),
    _Program('shift-lane-sum', '((input << (input & 3)) & 31) + (input >> 4)', 'jbe', 18, False,
             ((53, 71), (32, 24))),
    _Program('band-delta-product', '(input % 7 - 2) * (input % 5 - 1)', 'jl', 2, True,
             ((71, 82), (72, 39))),
    _Program('carry-window', '(input + 19) ^ (input - 5)', 'jl', 25, True, ((17, 37), (80, 69))),
    _Program('lopsided-distance', 'input > 43 ? (input - 43) * 2 : (43 - input) / 3', 'jbe', 8,
             False, ((16, 47), (48, 17))),
    _Program('offset-crossfade', '(input & 1 ? input / 2 : 53 - input) ^ 7', 'jl', 18, True,
             ((51, 70), (28, 21))),
    _Program('five-phase-tally', '(input / 10 + 2 * (input % 5)) % 13', 'jne', 5, True,
             ((68, 104), (69, 36))),
    _Program('range-product-distance', '(input - 17) * (input - 39)', 'jl', 22, False,
             ((17, 40), (39, 16)), 'validation'),
    _Program('complemented-slot', '((input >> 2) ^ ~input) & 31', 'jbe', 18, True,
             ((31, 47), (89, 80)), 'validation'),
    _Program('mixed-ceiling', '(input + 2) / 3 + (input + 8) / 9 - input % 6', 'jl', 15, True,
             ((38, 41), (36, 18)), 'validation'),
    _Program('asymmetric-fold', 'input % 11 < 4 ? 31 - input / 3 : (input % 11) * 3', 'jne', 21,
             False, ((62, 79), (40, 35)), 'validation'),
)
_BY_FAMILY = {program.name: program for program in (*_PROGRAMS, *_EXPANDED_PROGRAMS)}
_INSN = re.compile(r'^\s*([0-9a-f]+):\s+(\w+)\s*(.*)$')
_REGISTER = re.compile(r'^(e[a-z0-9]+|r[89]d|r1[0-5]d),0x[0-9a-f]+$')
_LIMIT = 2 * 1024 * 1024
CorpusProfile = Literal['branch', 'grounded', 'expanded', 'execution']
_VERIFIERS = {
    1: 'native-gdb-branch-and-file',
    2: 'native-gdb-helper-branch-and-file',
    3: 'native-gdb-registers-returns-branch-and-file',
}
_VALUE_INSTRUCTIONS = (
    'Read the Intel-syntax disassembly only. An input enters process_input in ECX. Track the '
    'signed 32-bit value returned in EAX by transform_input and the computed register operand '
    'at the decisive CMP in should_report. Return only JSON with the task id and predictions; '
    'each prediction has input, helper_return, and operand. Do not use tools.'
)


class _Message(_Row):
    role: Literal['system', 'user', 'assistant']
    content: str = Field(min_length=1, max_length=12_000)


class _Prompt(_Row):
    id: _Id
    inputs: list[int] = Field(min_length=2, max_length=2)
    disassembly: str = Field(min_length=1, max_length=10_000)


class _ValuePrediction(_Row):
    input: int
    helper_return: int
    operand: int


class _ValueAnswer(_Row):
    id: _Id
    predictions: list[_ValuePrediction] = Field(min_length=2, max_length=2)


class _Example(_Row):
    family: _Id
    binary_sha256: _Digest
    optimization: Literal['o0', 'o2']
    messages: list[_Message] = Field(min_length=3, max_length=3)


class _SplitManifest(_Row):
    sha256: _Digest
    rows: int = Field(gt=0)
    families: list[_Id] = Field(min_length=1)


class _CorpusManifest(_Row):
    version: Literal[1, 2, 3]
    source: Literal['bundled-benign-programs']
    verification: str
    toolchain: str
    debugger: str
    holdout_sha256: _Digest
    holdout_challenge: _Digest
    train: _SplitManifest
    validation: _SplitManifest


def _observe_branch(
    gdb: Path, binary: Path, cwd: Path, value: int, assembly: str, mnemonic: str,
    *, observe_report_return: bool = False, trace: bool = False,
) -> dict:
    blocks = _blocks(assembly)
    lines = blocks['should_report']
    caller = blocks['process_input']
    caller_base = int(caller[0].partition(' ')[0], 16)
    call_lines = [match for line in caller[1:] if (match := _INSN.fullmatch(line))]

    def return_offset(symbol: str) -> int:
        after, = (nxt for call, nxt in pairwise(call_lines)
                  if call[2] == 'call' and call[3].endswith(f'<{symbol}>'))
        return int(after[1], 16) - caller_base

    observe_report_return = observe_report_return or trace
    helper_probe = trace_probe(blocks['transform_input']) if trace else ()
    report_probe = (
        f'tbreak *((char *)&process_input + {return_offset("should_report")})', 'continue',
        'printf "VEYRA_REPORT_RETURN %d\\n", (int)$eax',
    ) if observe_report_return else ()
    base = int(lines[0].partition(' ')[0], 16)
    instructions = [match for line in lines[1:] if (match := _INSN.fullmatch(line))]
    cmp_line, jump, fallthrough = next(
        (cmp_line, jump, fallthrough) for cmp_line, jump, fallthrough in
        zip(instructions, instructions[1:], instructions[2:])
        if cmp_line[2] == 'cmp' and jump[2] == mnemonic
    )
    register = _REGISTER.fullmatch(cmp_line[3])
    if register is None:
        raise ValueError('Expected a register comparison with an immediate operand.')
    cmp_offset = int(cmp_line[1], 16) - base
    jump_offset = int(jump[1], 16) - base
    target_offset = int(jump[3].split()[0], 16) - base
    fallthrough_offset = int(fallthrough[1], 16) - base
    cwd.mkdir()
    script = cwd / 'branch.gdb'
    script.write_text('\n'.join((
        'set pagination off', 'start', *helper_probe,
        f'tbreak *((char *)&process_input + {return_offset("transform_input")})', 'continue',
        'printf "VEYRA_HELPER %d\\n", (int)$eax',
        'set $fn = (char *)&should_report',
        f'break *($fn + {cmp_offset})', 'continue',
        f'printf "VEYRA_OPERAND %d\\n", (int)${register[1]}', 'si',
        'printf "VEYRA_BRANCH %d\\n", (int)((char *)$pc - $fn)', 'si',
        'printf "VEYRA_NEXT %d\\n", (int)((char *)$pc - $fn)', *report_probe, 'continue', '',
    )), encoding='ascii')
    raw = _run([gdb, '--nx', '--nh', '--batch', '--return-child-result', '-x', script,
                '--args', binary, str(value)], cwd, 'Observing native branch',
               keep_stdout=True, timeout=30)
    found = re.findall(rb'(?m)^VEYRA_(HELPER|OPERAND|BRANCH|NEXT|REPORT_RETURN) (-?\d+)\r?$', raw)
    expected = [b'HELPER', b'OPERAND', b'BRANCH', b'NEXT']
    if observe_report_return:
        expected.append(b'REPORT_RETURN')
    if [field for field, _ in found] != expected:
        raise ValueError('The debugger did not record all requested branch observations.')
    helper, operand, branch, next_pc = (int(number) for _, number in found[:4])
    if branch != jump_offset or next_pc not in (target_offset, fallthrough_offset):
        raise ValueError('The observed program counter does not match the disassembled branch.')
    observed = {'input': value, 'helper_return': helper, 'operand': operand,
                'taken': next_pc == target_offset, 'outcome': _report_outcome(cwd)}
    if observe_report_return:
        observed['report_return'] = int(found[4][1])
    if trace:
        observed['steps'] = observed_steps(blocks['transform_input'], raw)
    return observed


def _row(family, digest, variant, ident, disassembly, predictions, answer, instructions):
    task = _Prompt(id=ident, inputs=[item['input'] for item in predictions], disassembly=disassembly)
    return _Example(family=family, binary_sha256=digest, optimization=variant, messages=[
        _Message(role='system', content=instructions),
        _Message(role='user', content=task.model_dump_json()),
        _Message(role='assistant', content=answer.model_dump_json()),
    ])


def _example(family, digest, variant, ident, disassembly, predictions, citation) -> _Example:
    cmp_address, jump_address, jump_mnemonic = citation
    answer = BranchAnswer(
        id=ident, cmp_address=cmp_address, jump_address=jump_address, jump_mnemonic=jump_mnemonic,
        predictions=[{key: item[key] for key in ('input', 'operand', 'taken', 'outcome')}
                     for item in predictions],
    )
    return _row(family, digest, variant, ident, disassembly, predictions, answer, INSTRUCTIONS)


def _grounded_rows(family, digest, variant, index, evidence, predictions, citation):
    abstain = [{'input': row['input'], 'operand': None, 'taken': None, 'outcome': 'abstain'}
               for row in predictions]
    yield _example(family, digest, variant, f'branch-{index + 1:02d}',
                   _mask_transform(evidence), abstain, citation)
    ident = f'branch-{index + 2:02d}'
    if 'steps' in predictions[0]:
        chain = ChainAnswer(id=ident, predictions=[
            {k: v for k, v in row.items() if k != 'steps'} for row in predictions
        ])
        yield _row(family, digest, variant, ident, evidence, predictions, chain, CHAIN_INSTRUCTIONS)
        ident = f'branch-{index + 3:02d}'
        trace = TraceAnswer(id=ident, predictions=[
            {'input': row['input'], 'steps': row['steps']} for row in predictions
        ])
        yield _row(family, digest, variant, ident, evidence.split('\n\n')[1], predictions,
                   trace, TRACE_INSTRUCTIONS)
        return
    value = _ValueAnswer(id=ident, predictions=[
        {key: row[key] for key in ('input', 'helper_return', 'operand')} for row in predictions
    ])
    yield _row(family, digest, variant, ident, evidence, predictions, value, _VALUE_INSTRUCTIONS)


def _assembly_key(disassembly: str) -> str:
    return re.sub(r'@[0-9a-f]+', '@', disassembly)


def _partition(
    rows: dict[str, list[_Example]], excluded_families: set[str] | frozenset[str],
    excluded_binaries: set[str], excluded_assembly: set[str], *, grounded: bool = False,
    execution: bool = False,
) -> dict:
    family_split, binary_owner = {}, {}
    seen = set()
    disassembly_split = {}
    specs = {}
    for split, items in rows.items():
        families = set()
        groups: dict[tuple, dict] = {}
        if not items:
            raise ValueError(f'Branch corpus needs a nonempty {split} split.')
        for item in items:
            family = item.family
            if family in excluded_families or item.binary_sha256 in excluded_binaries:
                raise ValueError('A corpus row overlaps the frozen holdout.')
            if family_split.setdefault(family, split) != split:
                raise ValueError('A program family crosses the corpus splits.')
            if binary_owner.setdefault(item.binary_sha256, family) != family:
                raise ValueError('A binary occurs in more than one corpus family.')
            if family not in _BY_FAMILY or _BY_FAMILY[family].split != split:
                raise ValueError('A corpus family is not assigned to this split.')
            system, user, assistant = item.messages
            if (system.role, user.role, assistant.role) != ('system', 'user', 'assistant'):
                raise ValueError('Every example needs system, user and assistant messages.')
            task = _Prompt.model_validate_json(user.content)
            if execution and system.content == TRACE_INSTRUCTIONS:
                kind = 'trace'
                answer = TraceAnswer.model_validate_json(assistant.content)
            elif execution and system.content == CHAIN_INSTRUCTIONS:
                kind = 'value'
                answer = ChainAnswer.model_validate_json(assistant.content)
            elif system.content == _VALUE_INSTRUCTIONS and grounded and not execution:
                kind = 'value'
                answer = _ValueAnswer.model_validate_json(assistant.content)
            elif system.content == INSTRUCTIONS:
                answer = BranchAnswer.model_validate_json(assistant.content)
                masked = grounded and _MISSING_TRANSFORM in task.disassembly.split('\n\n')
                kind = 'masked' if masked else 'full'
                outcomes = {row.outcome for row in answer.predictions}
                expected = {'abstain'} if masked else {'write', 'no_write'}
                if outcomes != expected or any(
                    (row.operand is None) != masked or (row.taken is None) != masked
                    for row in answer.predictions
                ):
                    raise ValueError('Branch targets conflict with evidence completeness.')
                lines = task.disassembly.splitlines()
                cmp = f'{answer.cmp_address}: cmp '
                jump = f'{answer.jump_address}: {answer.jump_mnemonic} '
                if not any(a.startswith(cmp) and b.startswith(jump) for a, b in pairwise(lines)):
                    raise ValueError('Training citations must identify adjacent CMP and jump instructions.')
            else:
                raise ValueError('The training instructions do not match the branch benchmark.')
            inputs = tuple(sorted(task.inputs))
            if task.id != answer.id or len(set(inputs)) != 2 or inputs != tuple(
                sorted(row.input for row in answer.predictions)
            ):
                raise ValueError('An answer must cover the two matching inputs.')
            group = groups.setdefault((family, item.binary_sha256, item.optimization, inputs), {})
            if kind in group:
                raise ValueError('Duplicate branch-training example.')
            group[kind] = (task.disassembly, answer)
            assembly_key = _assembly_key(task.disassembly)
            if assembly_key in excluded_assembly:
                raise ValueError('Corpus disassembly overlaps the frozen holdout.')
            owner_split, owner_family = disassembly_split.setdefault(assembly_key, (split, family))
            if owner_split != split:
                raise ValueError(
                    'Identical disassembly crosses the corpus splits: '
                    f'{owner_family} ({owner_split}) and {family} ({split}).'
                )
            fingerprint = _digest(kind, task.disassembly, inputs)
            if fingerprint in seen:
                raise ValueError('Duplicate branch-training example.')
            seen.add(fingerprint)
            families.add(family)
        if grounded:
            required = {'full', 'masked', 'value'}
            if execution:
                required.add('trace')
            for (family, *_), group in groups.items():
                if group.keys() != required:
                    raise ValueError('Missing matched branch corpus targets.')
                full, branch = group['full']
                masked, abstain = group['masked']
                value, tracked = group['value']
                if masked != _mask_transform(full) or value != full or (
                    branch.cmp_address, branch.jump_address, branch.jump_mnemonic
                ) != (abstain.cmp_address, abstain.jump_address, abstain.jump_mnemonic):
                    raise ValueError('Grounded variants do not match the same disassembly evidence.')
                operands = {row.input: row.operand for row in branch.predictions}
                if any(row.helper_return != row.operand or row.operand != operands[row.input]
                       for row in tracked.predictions):
                    raise ValueError('Intermediate values disagree with the branch labels.')
                if execution:
                    helper, trace = group['trace']
                    if helper != full.split('\n\n')[1]:
                        raise ValueError('Trace must use the exact visible helper.')
                    validate_trace(helper, trace, operands)
                    _validate_chain(_BY_FAMILY[family], tracked, branch)
        specs[split] = {'rows': len(items), 'families': sorted(families)}
    return specs


def _validate_chain(program: _Program, chain: ChainAnswer, branch: BranchAnswer) -> None:
    by_input = {row.input: row for row in branch.predictions}
    for row in chain.predictions:
        direct = by_input[row.input]
        taken = {
            'jl': row.operand < program.threshold,
            'jbe': (row.operand & 0xffffffff) <= (program.threshold & 0xffffffff),
            'jne': row.operand != program.threshold,
        }[program.mnemonic]
        if (branch.jump_mnemonic != program.mnemonic or row.taken != taken
                or row.taken != direct.taken or row.outcome != direct.outcome
                or row.report_return != int(taken == program.taken_writes)
                or (row.outcome == 'write') != bool(row.report_return)):
            raise ValueError('Observed return, branch and file outcome disagree.')


def _exclusions(path, manifest):
    bundle, prompt, _, freeze = _checked_private(path, manifest)
    return (
        public_branch_families() | {case.family for case in bundle.capture.cases},
        {case.binary_sha256 for case in bundle.capture.cases},
        {_assembly_key(task['disassembly']) for task in prompt['tasks']},
        freeze,
    )


def _capture_program(program: _Program, gcc: Path, objdump: Path, gdb: Path, root: Path,
                     excluded_binaries: set[str], *, execution: bool):
    all_inputs = tuple(value for pair in program.pairs for value in pair)
    source = _branch_source(program.mnemonic, program.threshold, program.expression,
                            program.taken_writes)
    fixture = _Fixture(program.name, source, 0, all_inputs, ('transform_input', 'should_report'))
    captures = []
    for variant in ('o0', 'o2'):
        binary, digest, assembly = _compile_fixture(gcc, objdump, root, fixture, variant)
        if digest in excluded_binaries:
            raise ValueError(f'{program.name}: a corpus build overlaps the frozen holdout.')
        evidence, citation = _evidence(assembly, program.mnemonic)
        for pair in program.pairs:
            predictions = [
                _observe_branch(gdb, binary, binary.parent / f'run-{value}', value,
                                assembly, program.mnemonic, trace=execution)
                for value in (pair if variant == 'o0' else pair[::-1])
            ]
            if {row['outcome'] for row in predictions} != {'write', 'no_write'}:
                raise ValueError(f'{program.name}/{variant}/{pair}: expected opposite outcomes.')
            captures.append((variant, digest, evidence, citation, predictions))
    return captures


def build_branch_corpus(
    output: Path, holdout: Path, manifest: Path, profile: CorpusProfile = 'grounded'
) -> dict:
    """Compile only the bundled benign fixtures and export debugger-labelled examples."""
    if output.exists():
        raise FileExistsError(output)
    excluded_families, excluded_binaries, excluded_assembly, freeze = _exclusions(holdout, manifest)
    gcc, objdump = _native_tools()
    gdb = _path_tool('gdb.exe')
    if gdb is None:
        raise ValueError('Building the branch corpus requires GNU GDB on PATH.')
    grounded = profile != 'branch'
    execution = profile == 'execution'
    programs = (*_PROGRAMS, *_EXPANDED_PROGRAMS) if profile in ('expanded', 'execution') else _PROGRAMS
    if any(program.name in excluded_families for program in programs):
        raise ValueError('A corpus family overlaps the frozen holdout.')
    rows = {'train': [], 'validation': []}
    with TemporaryDirectory(prefix='veyra-branch-corpus-') as directory:
        root = Path(directory)
        toolchain = _toolchain(gcc, objdump, root)
        debugger = _run([gdb, '--version'], root, 'Checking GDB', keep_stdout=True)
        debugger = debugger.decode('utf-8', errors='replace').splitlines()[0]
        if not debugger.startswith('GNU gdb '):
            raise ValueError('Building the branch corpus requires GNU GDB.')

        def capture(program):
            return _capture_program(program, gcc, objdump, gdb, root, excluded_binaries,
                                    execution=execution)

        # Separate build/run directories and bounded concurrency; keep JSONL in fixture order.
        with ThreadPoolExecutor(max_workers=4) as workers:
            for program, captures in zip(programs, workers.map(capture, programs), strict=True):
                items = rows[program.split]
                for variant, digest, evidence, citation, predictions in captures:
                    index = len(items) + 1
                    items.append(_example(program.name, digest, variant, f'branch-{index:02d}',
                                          evidence, predictions, citation))
                    if grounded:
                        items.extend(_grounded_rows(program.name, digest, variant, index,
                                                    evidence, predictions, citation))
    specs = _partition(rows, excluded_families, excluded_binaries, excluded_assembly,
                       grounded=grounded, execution=execution)
    output.mkdir(parents=True, exist_ok=False)
    for split, items in rows.items():
        payload = ''.join(row.model_dump_json() + '\n' for row in items).encode('utf-8')
        with (output / f'{split}.jsonl').open('xb') as stream:
            stream.write(payload)
        specs[split]['sha256'] = hashlib.sha256(payload).hexdigest()
    version = 3 if execution else 2 if grounded else 1
    metadata = _CorpusManifest(version=version, source='bundled-benign-programs',
                               verification=_VERIFIERS[version], toolchain=toolchain,
                               debugger=debugger, holdout_sha256=freeze.bundle_sha256,
                               holdout_challenge=freeze.challenge, **specs)
    with (output / 'manifest.json').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(metadata.model_dump_json(indent=2) + '\n')
    return metadata.model_dump(mode='json')


def validate_branch_corpus(output: Path, holdout: Path, manifest: Path) -> dict:
    """Verify corpus integrity, model I/O and separation from the frozen holdout."""
    excluded_families, excluded_binaries, excluded_assembly, freeze = _exclusions(holdout, manifest)
    metadata = _load(_CorpusManifest, output / 'manifest.json', 'branch corpus manifest')
    if (metadata.holdout_sha256, metadata.holdout_challenge) != (
        freeze.bundle_sha256, freeze.challenge
    ):
        raise ValueError('The corpus targets a different holdout freeze.')
    rows = {}
    for split in ('train', 'validation'):
        payload = read_bytes(output / f'{split}.jsonl', _LIMIT)
        if hashlib.sha256(payload).hexdigest() != getattr(metadata, split).sha256:
            raise ValueError(f'Branch corpus file digest mismatch: {split}.')
        rows[split] = [_Example.model_validate_json(line) for line in payload.splitlines()]
    if metadata.verification != _VERIFIERS[metadata.version]:
        raise ValueError('Corpus evidence provenance does not match its schema version.')
    for split, spec in _partition(rows, excluded_families, excluded_binaries,
                                  excluded_assembly, grounded=metadata.version >= 2,
                                  execution=metadata.version == 3).items():
        expected = getattr(metadata, split)
        if (spec['rows'], spec['families']) != (expected.rows, expected.families):
            raise ValueError(f'Branch corpus manifest counts do not match: {split}.')
    return metadata.model_dump(mode='json')
