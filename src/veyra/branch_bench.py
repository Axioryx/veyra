"""Score structured branch claims before showing any execution evidence."""

import re
from itertools import pairwise
from pathlib import Path
from typing import Literal

from pydantic import Field

from .behaviour_bench import _Capture, _Decision, _Digest, _digest, _Id, _load, _Outcome, _Row
from .behaviour_lab import branch_reference, public_branch_families

Split = Literal['dev', 'test', 'private']

INSTRUCTIONS = (
    'Use only the Intel-syntax disassembly. A nonnegative integer enters process_input in ECX; '
    'integer return values are in EAX. Predict whether control reaches write_report for each '
    'input. Identify the decisive CMP and its immediately following conditional jump in '
    'should_report. Copy the address before each colon into cmp_address and jump_address, '
    'not the instruction, operand, or branch target. Example: "@123: cmp eax,0xa" followed '
    'by "@126: ja @132" gives cmp_address="@123", jump_address="@126", jump_mnemonic="ja". '
    'For each input, give the computed non-immediate CMP operand, whether the jump is taken, '
    'and the file outcome. Copy the task id. Use null for unknown fields and abstain for an '
    'unknown outcome. Do not use tools. Return only JSON.'
)
_HEADER = re.compile(r'^[0-9a-f]+ <([a-z_]+)>:$')
_INSTRUCTION = re.compile(r'^\s*([0-9a-f]+):\s+([a-z0-9]+)(?:\s+(.*))?$')
_ADDRESS = re.compile(r'\b([0-9a-f]{8,16})(?=[:\s])', re.IGNORECASE)
_ADDRESS_FIELD = r'^@[0-9a-f]{1,16}$'
_SYMBOLS = ('process_input', 'transform_input', 'should_report')
_MISSING_TRANSFORM = '<transform_input>: [function body unavailable]'


class _Prediction(_Row):
    input: int
    operand: int | None
    taken: bool | None
    outcome: _Decision


class BranchAnswer(_Row):
    id: _Id
    cmp_address: str | None = Field(
        pattern=_ADDRESS_FIELD, description='Address before the colon on the CMP line.'
    )
    jump_address: str | None = Field(
        pattern=_ADDRESS_FIELD, description='Address before the colon on the conditional jump line.'
    )
    jump_mnemonic: str | None = Field(max_length=12)
    predictions: list[_Prediction] = Field(min_length=2, max_length=2)


class _Submission(_Row):
    challenge: _Digest
    answers: list[BranchAnswer] = Field(min_length=1, max_length=100)


class _Reference(_Row):
    id: _Id
    mnemonic: str = Field(pattern=r'^j[a-z]{1,11}$')
    operand: int
    taken: bool
    outcome: _Outcome


class _PrivateBundle(_Row):
    version: Literal[1]
    capture: _Capture
    references: list[_Reference] = Field(min_length=1, max_length=1000)


class _Freeze(_Row):
    version: Literal[1]
    bundle_sha256: _Digest
    challenge: _Digest
    scoring_schema_sha256: _Digest
    families: int = Field(ge=1)
    builds: int = Field(ge=1)
    inputs: int = Field(ge=2)


def _blocks(assembly: str) -> dict[str, list[str]]:
    blocks: dict[str, list[str]] = {}
    current = None
    for line in assembly.splitlines():
        if header := _HEADER.fullmatch(line):
            current = header[1]
            if current in blocks:
                raise ValueError(f'Duplicate disassembly block: {current}.')
            if current in _SYMBOLS:
                blocks[current] = [line]
        elif current in blocks and line.strip():
            blocks[current].append(line)
    if blocks.keys() != set(_SYMBOLS):
        raise ValueError('Branch capture is missing required function disassembly.')
    return blocks


def _address(match: re.Match[str]) -> str:
    address = int(match[1], 16)
    if 0x140000000 <= address < 0x140010000:  # Default MinGW PE image base.
        address -= 0x140000000
    return f'@{address:x}'


def _compact(line: str) -> str:
    return ' '.join(_ADDRESS.sub(_address, line).split())


def _evidence(assembly: str, mnemonic: str) -> tuple[str, tuple[str, str, str]]:
    blocks = _blocks(assembly)
    instructions = [
        match for line in blocks['should_report'][1:] if (match := _INSTRUCTION.fullmatch(line))
    ]
    pairs = [
        (cmp_inst, jump) for cmp_inst, jump in pairwise(instructions)
        if cmp_inst[2] == 'cmp' and jump[2] == mnemonic
    ]
    if len(pairs) != 1:
        raise ValueError('Expected exactly one decisive comparison and conditional jump.')
    cmp_inst, jump = pairs[0]
    return (
        '\n\n'.join('\n'.join(map(_compact, blocks[symbol])) for symbol in _SYMBOLS),
        (_compact(f'{cmp_inst[1]}:')[:-1], _compact(f'{jump[1]}:')[:-1], mnemonic),
    )


def _mask_transform(disassembly: str) -> str:
    caller, helper, branch = disassembly.split('\n\n')
    if '<transform_input>:' not in helper:
        raise ValueError('Expected a transform_input disassembly block to withhold.')
    return f'{caller}\n\n{_MISSING_TRANSFORM}\n\n{branch}'


def _challenge(
    capture: _Capture, split: Split, reference: dict[str, _Reference] | None = None
) -> tuple[dict, dict]:
    builds = {}
    for case in capture.cases:
        if reference is None:
            family_split, mnemonic, operand, taken, outcome = branch_reference(
                case.family, case.target_input
            )
            if family_split != split:
                continue
        else:
            row = reference[case.id]
            mnemonic, operand, taken, outcome = row.mnemonic, row.operand, row.taken, row.outcome
        if outcome != case.held_out.outcome:
            raise ValueError(f'Branch reference disagrees with the recorded run for {case.id}.')
        origin = (case.binary_sha256, case.assembly, mnemonic)
        build = builds.setdefault((case.family, case.variant), (origin, {}))
        if build[0] != origin or case.target_input in build[1]:
            raise ValueError('Branch capture mixes builds or repeats a target input.')
        build[1][case.target_input] = (operand, taken, outcome)
    if not builds:
        raise ValueError(f'No branch cases for split {split}.')
    if len(builds) > 100:
        raise ValueError('At most 100 branch builds are supported per challenge.')

    tasks = []
    key = {}
    for index, ((family, variant), ((_, assembly, mnemonic), expected)) in enumerate(
        sorted(builds.items()), 1
    ):
        if len(expected) != 2 or {row[2] for row in expected.values()} != {'write', 'no_write'}:
            raise ValueError('Each build needs exactly one write and one no-write target.')
        evidence, citation = _evidence(assembly, mnemonic)
        task_id = f'branch-{index:02d}'
        tasks.append({'id': task_id, 'disassembly': evidence,
                      'inputs': sorted(expected, reverse=index % 2 == 0)})
        key[task_id] = (family, variant, citation, expected)
    prompt = {'instructions': INSTRUCTIONS, 'tasks': tasks}
    return {'challenge': _digest('veyra-branch-v2', split, prompt), **prompt}, key


def _private_challenge(bundle: _PrivateBundle) -> tuple[dict, dict, _Freeze]:
    references = {row.id: row for row in bundle.references}
    if len(references) != len(bundle.references) or references.keys() != {
        case.id for case in bundle.capture.cases
    }:
        raise ValueError('Private bundle needs exactly one reference per captured case.')
    families = {case.family for case in bundle.capture.cases}
    if families & public_branch_families():
        raise ValueError('Private bundle reuses a public branch family.')
    by_digest: dict[str, str] = {}
    for case in bundle.capture.cases:
        if by_digest.setdefault(case.binary_sha256, case.family) != case.family:
            raise ValueError('Private bundle assigns the same binary to multiple families.')
    prompt, key = _challenge(bundle.capture, 'private', references)
    freeze = _Freeze(
        version=1, bundle_sha256=_digest(bundle.model_dump(mode='json')),
        challenge=prompt['challenge'], scoring_schema_sha256=_digest(_Submission.model_json_schema()),
        families=len(families), builds=len(key), inputs=sum(len(row[3]) for row in key.values()),
    )
    return prompt, key, freeze


def freeze_branch(path: Path) -> dict:
    """Pin a private bundle and its evaluation schema without exporting any tasks."""
    bundle = _load(_PrivateBundle, path, 'private branch bundle')
    return _private_challenge(bundle)[2].model_dump(mode='json')


def _checked_private(path: Path, manifest: Path) -> tuple[_PrivateBundle, dict, dict, _Freeze]:
    frozen = _load(_Freeze, manifest, 'branch freeze manifest')
    bundle = _load(_PrivateBundle, path, 'private branch bundle')
    prompt, key, current = _private_challenge(bundle)
    if current != frozen:
        raise ValueError('Private branch bundle or evaluation schema differs from the freeze.')
    return bundle, prompt, key, frozen


def _open(path: Path, split: Split, manifest: Path | None) -> tuple[dict, dict]:
    if split != 'private':
        if manifest is not None:
            raise ValueError('A branch freeze manifest is only used with the private split.')
        return _challenge(_load(_Capture, path, 'branch capture'), split)
    if manifest is None:
        raise ValueError('Private branch evaluation requires a freeze manifest.')
    _, prompt, key, _ = _checked_private(path, manifest)
    return prompt, key


def prepare_branch(path: Path, split: Split, manifest: Path | None = None) -> dict:
    """Export only model-visible disassembly and inputs."""
    return _open(path, split, manifest)[0]


def score_branch(
    path: Path, predictions: Path, split: Split, manifest: Path | None = None
) -> dict:
    """Score outcomes, operands and exact branch claims independently."""
    prompt, key = _open(path, split, manifest)
    return _score_visible(prompt, key, predictions, split)


def _read_answers(prompt: dict, predictions: Path) -> dict[str, BranchAnswer]:
    submission = _load(_Submission, predictions, 'branch submission')
    if submission.challenge != prompt['challenge']:
        raise ValueError('Branch submission uses the wrong challenge.')
    answers = {answer.id: answer for answer in submission.answers}
    if answers.keys() != {task['id'] for task in prompt['tasks']} or (
        len(answers) != len(submission.answers)
    ):
        raise ValueError('Submit exactly one answer per branch task.')
    for task in prompt['tasks']:
        task_id = task['id']
        if {row.input for row in answers[task_id].predictions} != set(task['inputs']):
            raise ValueError(f'Submit exactly one prediction for each input of {task_id}.')
    return answers


def _cites_branch(answer: BranchAnswer, citation: tuple[str, str, str]) -> bool:
    return (answer.cmp_address, answer.jump_address, answer.jump_mnemonic) == citation


def _score_visible(prompt: dict, key: dict, predictions: Path, split: Split) -> dict:
    answers = _read_answers(prompt, predictions)
    rows = []
    for task_id, (family, variant, citation, expected) in key.items():
        answer = answers[task_id]
        by_input = {row.input: row for row in answer.predictions}
        cites_branch = _cites_branch(answer, citation)
        for value, (operand, taken, outcome) in expected.items():
            prediction = by_input[value]
            rows.append({
                'id': task_id, 'family': family, 'variant': variant, 'input': value,
                'predicted_outcome': prediction.outcome, 'expected_outcome': outcome,
                'outcome_correct': prediction.outcome == outcome,
                'operand_correct': prediction.operand == operand,
                'direction_correct': prediction.taken == taken,
                'citation_correct': cites_branch,
            })
    return {
        'challenge': prompt['challenge'],
        'split': split,
        'families': len({row['family'] for row in rows}),
        'builds': len(key),
        'inputs': len(rows),
        'outcomes_correct': sum(row['outcome_correct'] for row in rows),
        'operands_correct': sum(row['operand_correct'] for row in rows),
        'directions_correct': sum(row['direction_correct'] for row in rows),
        'citations_correct_builds': sum(row['citation_correct'] for row in rows) // 2,
        'fully_supported_inputs': sum(
            all(row[field] for field in ('outcome_correct', 'operand_correct',
                                         'direction_correct', 'citation_correct'))
            for row in rows
        ),
        'abstentions': sum(row['predicted_outcome'] == 'abstain' for row in rows),
        'refusals': sum(row['predicted_outcome'] == 'refuse' for row in rows),
        'details': rows,
    }
