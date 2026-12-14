"""Build only from the V6 generator. Never execute or extract data from an upload."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo
from zlib import error as ZlibError

from .curriculum import describe, generate
from .curriculum_bench import _prompts, frozen_rows
from .native_check import verify_examples


def _contents(benchmark: Path):
    seen = set()
    test = frozen_rows(benchmark, seen)
    verify_examples(test)
    families = {r['family'] for r in test}
    manifest = {'version': 6, 'source': 'bundled-benign-programs',
                'verification': 'x86-checked-v6', 'excluded_challenge': _prompts(test)['challenge']}
    for split in ('validation', 'train'):
        rows = generate(split, seen)
        stats = describe(rows)
        if not families.isdisjoint(stats['families']):
            raise ValueError('Program family is shared between splits.')
        families.update(stats['families'])
        verify_examples(rows)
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
