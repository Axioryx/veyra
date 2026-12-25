"""Freeze prompt and reference files separately and reject split leakage."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .bridge_contract import Answer, Case, Task
from .bridge_synthetic import SEED, synthetic_cases
from .bridge_verify import score_case
from .evidence import read_bytes
from .llm import _decode_json

SPLITS = ('train', 'validation', 'holdout')
_LIMIT = 16 * 1024 * 1024
_SOURCE_TOKEN = re.compile(r'\w+|[^\s]')
_COMMENTS = re.compile(r'/\*.*?\*/|//[^\n]*', re.DOTALL)
_NUMBER = re.compile(r'(?<!\w)(?:0x[0-9a-fA-F]+|\d+)(?!\w)')
_TARGET = re.compile(r'(?<!\w)(?:@[0-9a-fA-F]+|[0-9a-fA-F]{8,16})(?=\s|:|$)')
_INSN = re.compile(r'^\s*@?[0-9a-fA-F]+:\s*(\S.*)$', re.MULTILINE)
_GROUP_NEAR = 0.92


def encoded(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _instructions(text: str) -> tuple[str, ...]:
    return tuple(' '.join(_NUMBER.sub('N', _TARGET.sub('@', line)).lower().split())
                 for line in _INSN.findall(text))


def _source(text: str) -> tuple[str, ...]:
    # The identical harness is not the program. Retain only the authored target functions.
    body = re.split(r'\bint\s+main\s*\(', text, maxsplit=1)[0]
    return tuple(_SOURCE_TOKEN.findall(_NUMBER.sub('N', _COMMENTS.sub('', body))))


def _shingles(tokens: tuple[str, ...]) -> frozenset[tuple[str, ...]]:
    span = min(5, len(tokens))
    return frozenset(tokens[i:i + span] for i in range(len(tokens) - span + 1)) if span else frozenset()


def _near(left: tuple[str, ...], right: tuple[str, ...], left_set, right_set) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    common = len(left_set & right_set)
    return common / (len(left_set) + len(right_set) - common) >= _GROUP_NEAR


def _task_shape(task: Task) -> tuple[str, ...]:
    # Preserve concrete inputs and non-address operands; omit volatile compiler/address metadata.
    question = task.model_dump(exclude={'id', 'compiler', 'optimization', 'symbols'})
    return tuple(_SOURCE_TOKEN.findall(_TARGET.sub('@', encoded(question).decode('ascii'))))


def check_split_leakage(splits: dict[str, list[Case]], *, sources=None, binaries=None) -> dict:
    families, artifacts, seen, fingerprints = {}, {}, set(), []
    for split, cases in splits.items():
        for case in cases:
            owner = families.setdefault(case.family, split)
            if owner != split:
                raise ValueError(f'Program family crosses split: {case.family}.')
            if case.task.id in seen:
                raise ValueError(f'Duplicate task ID: {case.task.id}.')
            seen.add(case.task.id)
            fingerprints.append((split, case.family, 'task', _task_shape(case.task)))
            if case.task.disassembly:
                fingerprints.append((split, case.family, 'instructions',
                                     _instructions(case.task.disassembly)))
        for family, digests in (binaries or {}).get(split, {}).items():
            for digest in digests:
                owner = artifacts.setdefault(digest, split)
                if owner != split:
                    raise ValueError(f'Compiled artifact crosses split: {family}.')
        for family, text in (sources or {}).get(split, {}).items():
            fingerprints.append((split, family, 'source', _source(text)))
    unique = {}
    by_kind = {}
    for split, family, kind, tokens in fingerprints:
        if not tokens:
            continue
        token_key = (kind, tokens)
        if token_key in unique:
            other_split, other_family = unique[token_key]
            if split != other_split or kind == 'task':
                raise ValueError(f'Duplicate normalised {kind}: {other_family} / {family}.')
            continue
        unique[token_key] = (split, family)
        by_kind.setdefault(kind, []).append((split, family, tokens, _shingles(tokens)))
    for kind, rows in by_kind.items():
        for i, (split, family, tokens, shingles) in enumerate(rows):
            for s2, f2, t2, h2 in rows[:i]:
                if split != s2 and _near(tokens, t2, shingles, h2):
                    raise ValueError(f'Near-duplicate {kind} across splits: {f2} / {family}.')
    return {'families': len(families), 'tasks': len(seen), 'binaries': len(artifacts),
            'near_duplicate_jaccard_threshold': _GROUP_NEAR}


def _append(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as file:
        file.write(data)


def write_new_json(path: Path, data) -> None:
    _append(path, json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True).encode() + b'\n')


def _rows(data):
    return b''.join(encoded(row) + b'\n' for row in data)


def _records(path: Path):
    for line in read_bytes(path, _LIMIT).splitlines():
        yield _decode_json(line, 'Invalid bridge JSONL row.')


def _artifacts(output: Path):
    sources, binaries = {}, {}
    for split in SPLITS:
        root = output / 'artifacts' / split
        sources[split] = {p.parent.name: read_bytes(p).decode('utf-8')
                          for p in sorted(root.glob('*/fixture.c'))}
        binaries[split] = {}
        for path in sorted(root.glob('*/*.exe')):
            binaries[split].setdefault(path.parent.name, []).append(_sha(read_bytes(path)))
    return sources, binaries


def freeze_bridge(output: Path) -> dict:
    from .bridge_lab import capture_bridge

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='bridge-', dir=output.parent) as tmp:
        root = Path(tmp) / 'suite'
        root.mkdir()
        splits = capture_bridge(root / 'artifacts')
        for split, cases in synthetic_cases().items():
            splits[split].extend(cases)
        sources, binaries = _artifacts(root)
        leak = check_split_leakage(splits, sources=sources, binaries=binaries)
        stats = {}
        for split in SPLITS:
            cases = splits[split]
            for case in cases:
                if not score_case(case, case.reference)['exact']:
                    raise ValueError(f'{case.task.id}: reference fails scoring.')
            _append(root / split / 'tasks.jsonl', _rows(c.task.model_dump() for c in cases))
            _append(root / split / 'key.jsonl', _rows(
                {'id': c.task.id, **c.model_dump(exclude={'task'})} for c in cases))
            stats[split] = {'rows': len(cases), 'families': sorted({c.family for c in cases}),
                            'tracks': dict(Counter(c.task.track for c in cases)),
                            'views': dict(Counter(c.view for c in cases))}
        files = {p.relative_to(root).as_posix(): _sha(read_bytes(p, _LIMIT))
                 for p in sorted(root.rglob('*')) if p.is_file()}
        manifest = {'format': 1, 'protocol': 'bridge-v7', 'seed': SEED, 'splits': stats,
                    'files': files, 'challenge': _sha(encoded(files)), 'leakage': leak}
        write_new_json(root / 'manifest.json', manifest)
        root.rename(output)
    return manifest


def _manifest(root: Path) -> dict:
    manifest = _decode_json(read_bytes(root / 'manifest.json'), 'Invalid bridge manifest.')
    if (manifest['format'] != 1 or manifest['protocol'] != 'bridge-v7'
            or manifest['challenge'] != _sha(encoded(manifest['files']))):
        raise ValueError('Invalid bridge freeze manifest.')
    required = {f'{split}/{name}.jsonl' for split in SPLITS for name in ('tasks', 'key')}
    if not required <= manifest['files'].keys():
        raise ValueError('Frozen tasks or answer keys are missing.')
    for name, expected in manifest['files'].items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
            raise ValueError(f'Invalid artifact path in freeze manifest: {name}.')
        if _sha(read_bytes(path, _LIMIT)) != expected:
            raise ValueError(f'Changed frozen bridge artifact: {name}.')
    return manifest


def load_cases(root: Path, split: str) -> tuple[dict, list[Case]]:
    if split not in SPLITS:
        raise ValueError('Choose train, validation or holdout.')
    manifest = _manifest(root)
    cases = []
    for task, key in zip(_records(root / split / 'tasks.jsonl'),
                         _records(root / split / 'key.jsonl'), strict=True):
        if task['id'] != key.pop('id'):
            raise ValueError('Frozen prompt and key task IDs do not match.')
        cases.append(Case(task=Task.model_validate(task), family=key['family'],
                          reference=Answer.model_validate(key['reference']),
                          group=key['group'], view=key['view']))
    if manifest['splits'][split]['rows'] != len(cases):
        raise ValueError('Frozen split row count changed.')
    return manifest, cases


def validate_suite(root: Path) -> dict:
    splits = {split: load_cases(root, split)[1] for split in SPLITS}
    for cases in splits.values():
        for case in cases:
            if not score_case(case, case.reference)['exact']:
                raise ValueError(f'{case.task.id}: reference fails scoring.')
    sources, binaries = _artifacts(root)
    return check_split_leakage(splits, sources=sources, binaries=binaries)
