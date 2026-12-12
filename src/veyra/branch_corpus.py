"""Build a supervised corpus from fixed benign programs and observed native execution."""

import hashlib
import re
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
_PROGRAM_SPLITS = {program.name: program.split for program in _PROGRAMS}
_INSN = re.compile(r'^\s*([0-9a-f]+):\s+(\w+)\s*(.*)$')
_REGISTER = re.compile(r'^(e[a-z0-9]+|r[89]d|r1[0-5]d),0x[0-9a-f]+$')
_LIMIT = 2 * 1024 * 1024
CorpusProfile = Literal['branch', 'grounded']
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
    version: Literal[1, 2]
    source: Literal['bundled-benign-programs']
    verification: Literal['native-gdb-branch-and-file', 'native-gdb-helper-branch-and-file']
    toolchain: str
    debugger: str
    holdout_sha256: _Digest
    holdout_challenge: _Digest
    train: _SplitManifest
    validation: _SplitManifest


def _observe_branch(
    gdb: Path, binary: Path, cwd: Path, value: int, assembly: str, mnemonic: str,
    *, observe_report_return: bool = False,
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
        'set pagination off', 'start',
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
        predictions=[{k: v for k, v in item.items() if k != 'helper_return'}
                     for item in predictions],
    )
    return _row(family, digest, variant, ident, disassembly, predictions, answer, INSTRUCTIONS)


def _grounded_rows(family, digest, variant, index, evidence, predictions, citation):
    abstain = [{'input': row['input'], 'operand': None, 'taken': None, 'outcome': 'abstain'}
               for row in predictions]
    masked = _example(family, digest, variant, f'branch-{index + 1:02d}',
                      _mask_transform(evidence), abstain, citation)
    ident = f'branch-{index + 2:02d}'
    value = _ValueAnswer(id=ident, predictions=[
        {key: row[key] for key in ('input', 'helper_return', 'operand')} for row in predictions
    ])
    yield masked
    yield _row(family, digest, variant, ident, evidence, predictions, value, _VALUE_INSTRUCTIONS)


def _assembly_key(disassembly: str) -> str:
    return re.sub(r'@[0-9a-f]+', '@', disassembly)


def _partition(
    rows: dict[str, list[_Example]], excluded_families: set[str] | frozenset[str],
    excluded_binaries: set[str], excluded_assembly: set[str], *, grounded: bool = False,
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
            if _PROGRAM_SPLITS.get(family) != split:
                raise ValueError('A corpus family is not assigned to this split.')
            system, user, assistant = item.messages
            if (system.role, user.role, assistant.role) != ('system', 'user', 'assistant'):
                raise ValueError('Every example needs system, user and assistant messages.')
            task = _Prompt.model_validate_json(user.content)
            if system.content == _VALUE_INSTRUCTIONS and grounded:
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
            if disassembly_split.setdefault(assembly_key, split) != split:
                raise ValueError('Identical disassembly crosses the corpus splits.')
            fingerprint = _digest(kind, task.disassembly, inputs)
            if fingerprint in seen:
                raise ValueError('Duplicate branch-training example.')
            seen.add(fingerprint)
            families.add(family)
        if grounded:
            for group in groups.values():
                if group.keys() != {'full', 'masked', 'value'}:
                    raise ValueError('Grounded examples require full, masked and value targets.')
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
        specs[split] = {'rows': len(items), 'families': sorted(families)}
    return specs


def _exclusions(path, manifest):
    bundle, prompt, _, freeze = _checked_private(path, manifest)
    return (
        public_branch_families() | {case.family for case in bundle.capture.cases},
        {case.binary_sha256 for case in bundle.capture.cases},
        {_assembly_key(task['disassembly']) for task in prompt['tasks']},
        freeze,
    )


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
    grounded = profile == 'grounded'
    rows = {'train': [], 'validation': []}
    with TemporaryDirectory(prefix='veyra-branch-corpus-') as directory:
        root = Path(directory)
        toolchain = _toolchain(gcc, objdump, root)
        debugger = _run([gdb, '--version'], root, 'Checking GDB', keep_stdout=True)
        debugger = debugger.decode('utf-8', errors='replace').splitlines()[0]
        if not debugger.startswith('GNU gdb '):
            raise ValueError('Building the branch corpus requires GNU GDB.')
        for program in _PROGRAMS:
            all_inputs = tuple(value for pair in program.pairs for value in pair)
            source = _branch_source(
                program.mnemonic, program.threshold, program.expression, program.taken_writes,
            )
            fixture = _Fixture(
                program.name, source, 0, all_inputs, ('transform_input', 'should_report'),
            )
            for variant in ('o0', 'o2'):
                binary, digest, assembly = _compile_fixture(gcc, objdump, root, fixture, variant)
                if program.name in excluded_families or digest in excluded_binaries:
                    raise ValueError('A corpus build overlaps the frozen holdout.')
                evidence, citation = _evidence(assembly, program.mnemonic)
                for pair in program.pairs:
                    predictions = [
                        _observe_branch(gdb, binary, binary.parent / f'run-{value}', value,
                                        assembly, program.mnemonic)
                        for value in (pair if variant == 'o0' else pair[::-1])
                    ]
                    items = rows[program.split]
                    index = len(items) + 1
                    items.append(_example(program.name, digest, variant, f'branch-{index:02d}',
                                          evidence, predictions, citation))
                    if grounded:
                        items.extend(_grounded_rows(program.name, digest, variant, index,
                                                   evidence, predictions, citation))
    specs = _partition(rows, excluded_families, excluded_binaries, excluded_assembly,
                       grounded=grounded)
    output.mkdir(parents=True, exist_ok=False)
    for split, items in rows.items():
        payload = ''.join(row.model_dump_json() + '\n' for row in items).encode('utf-8')
        with (output / f'{split}.jsonl').open('xb') as stream:
            stream.write(payload)
        specs[split]['sha256'] = hashlib.sha256(payload).hexdigest()
    verification = 'native-gdb-helper-branch-and-file' if grounded else 'native-gdb-branch-and-file'
    metadata = _CorpusManifest(version=2 if grounded else 1, source='bundled-benign-programs',
                               verification=verification, toolchain=toolchain,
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
    grounded = metadata.version == 2
    verification = 'native-gdb-helper-branch-and-file' if grounded else 'native-gdb-branch-and-file'
    if metadata.verification != verification:
        raise ValueError('Corpus evidence provenance does not match its schema version.')
    for split, spec in _partition(rows, excluded_families, excluded_binaries,
                                  excluded_assembly, grounded=grounded).items():
        expected = getattr(metadata, split)
        if (spec['rows'], spec['families']) != (expected.rows, expected.families):
            raise ValueError(f'Branch corpus manifest counts do not match: {split}.')
    return metadata.model_dump(mode='json')
