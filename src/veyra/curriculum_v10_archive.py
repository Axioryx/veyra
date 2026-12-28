"""Build the V10 training archive: V9's routed curriculum with the ``missing`` category
down-sampled in the trained splits to pull the route null (abstain) share from ~42% to
~18%, which the blind-holdout diagnosis blamed for V9's over-abstention.

Mirrors :mod:`veyra.curriculum_route_archive` exactly -- disjoint ``validation``/``train``
splits, each verified against the independent x86 interpreter, a deterministic
byte-reproducible ZIP with per-split SHA-256 -- and differs only in drawing the two trained
splits from :mod:`veyra.curriculum_v10` instead of V9. The evaluation ``benchmark`` is
unchanged from V9, so the frozen-benchmark read and the family-disjointness anchor reuse
V9's :func:`veyra.curriculum_route_bench.frozen_rows` and ``_verifiable``/``_prompts``. Every
stored label is the emitted target, already asserted to reduce to the exact V6 answer in
:mod:`veyra.curriculum_route`. Build only from the generator. Never execute or extract data
from an upload.
"""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo
from zlib import error as ZlibError

from .curriculum_route_bench import _prompts, _verifiable, frozen_rows
from .curriculum_v10 import ROUTED, VERSION, describe, generate
from .native_check import verify_examples


def _contents(benchmark: Path):
    seen = set()
    test = frozen_rows(benchmark, seen)  # V9's frozen benchmark; populates `seen`.
    verify_examples(_verifiable(test))
    families = {r['family'] for r in test}
    manifest = {'version': VERSION, 'source': 'bundled-benign-programs',
                'verification': 'x86-checked-v6-resolved', 'routed': list(ROUTED),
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
