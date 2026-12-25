"""Build the V8 (process-supervised) training archive from the V6 benchmark families.

Mirrors :mod:`veyra.curriculum_archive`: ``validation`` and ``train`` splits whose program
families are disjoint from the frozen benchmark and from each other, each split verified
against the independent x86 interpreter, and a deterministic, byte-reproducible ZIP with a
per-split SHA-256 in the manifest. The V8 assistant target carries a leading ``work`` trace
on the hidden-computation categories; the native x86 check runs on the answer with ``work``
removed (the work is already asserted to reconstruct that answer in
:func:`veyra.curriculum_cot._cot`), so the stored label stays byte-for-byte the emitted
target. Build only from the V6 generator. Never execute or extract data from an upload.
"""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo
from zlib import error as ZlibError

from .curriculum_bench import _prompts, frozen_rows
from .curriculum_cot import _COT, VERSION, describe, generate
from .native_check import verify_examples


def _verifiable(rows: list[dict]) -> list[dict]:
    """Copies with the ``work`` trace removed, for the native x86 label check."""
    out = []
    for row in rows:
        messages = row['messages']
        label = json.loads(messages[2]['content'])
        if 'work' in label:
            label = {key: value for key, value in label.items() if key != 'work'}
            messages = [messages[0], messages[1], {'role': 'assistant',
                        'content': json.dumps(label, separators=(',', ':'))}]
        out.append({**row, 'messages': messages})
    return out


def _contents(benchmark: Path):
    seen = set()
    test = frozen_rows(benchmark, seen)
    verify_examples(test)
    families = {r['family'] for r in test}
    manifest = {'version': VERSION, 'source': 'bundled-benign-programs',
                'verification': 'x86-checked-v6', 'process_supervision': sorted(_COT),
                'excluded_challenge': _prompts(test)['challenge']}
    for split in ('validation', 'train'):
        rows = generate(split, seen)
        stats = describe(rows)
        if not families.isdisjoint(stats['families']):
            raise ValueError('Program family is shared between splits.')
        families.update(stats['families'])
        verify_examples(_verifiable(rows))
        blob = b''.join((json.dumps(r, separators=(',', ':')) + '\n').encode() for r in rows)
        manifest[split] = {**stats, 'sha256': hashlib.sha256(blob).hexdigest()}
        yield f'{split}.jsonl', blob
    yield 'manifest.json', (json.dumps(manifest, indent=2) + '\n').encode()


def build_archive(benchmark: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    files = dict(_contents(benchmark))
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x') as archive:
        for name, data in files.items():
            entry = ZipInfo(name)
            entry.create_system = 3
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
    return json.loads(files['manifest.json'])


def validate_archive(benchmark: Path, archive: Path) -> dict:
    if not archive.is_file() or archive.stat().st_size > 8 * 1024 * 1024:
        raise ValueError('Supply a curriculum ZIP of at most 8 MiB.')
    try:
        with ZipFile(archive) as z:
            if sorted(z.namelist()) != ['manifest.json', 'train.jsonl', 'validation.jsonl']:
                raise ValueError('Expected only the manifest, training and validation files.')
            for name, data in _contents(benchmark):
                member = z.getinfo(name)
                if (member.file_size != len(data) or member.compress_type != ZIP_DEFLATED
                        or member.flag_bits & 1 or z.read(member) != data):
                    raise ValueError(f'{name} differs from the native-checked curriculum.')
            return json.loads(z.read('manifest.json'))
    except (BadZipFile, EOFError, ZlibError):
        raise ValueError('Invalid curriculum ZIP.') from None
