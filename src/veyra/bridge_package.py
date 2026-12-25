"""Prepare, pin and verify local-only QLoRA inputs; no GPU or network operation."""

import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .bridge_contract import Answer, Case
from .bridge_suite import (
    _rows,
    _sha,
    check_split_leakage,
    encoded,
    load_cases,
    validate_suite,
    write_new_json,
)
from .evidence import read_bytes

ARCHIVE = 'veyra_bridge_inputs.zip'
NOTEBOOK = 'veyra_bridge_qlora.ipynb'
_MAX_BYTES = 12 * 1024 * 1024

# Standalone loader cell: the imported notebook does not require a checkout or local answer keys.
_LOADER = '''import json
import re
from collections import Counter
from hashlib import sha256
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

MIB = 1024 * 1024


def parse_bridge(payload, expected):
    if len(payload) > 12 * MIB:
        raise ValueError('Expected the bounded bridge training ZIP.')
    with ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        if (len(members) != 3 or {m.filename for m in members} != {
            'manifest.json', 'train.jsonl', 'validation.jsonl',
        } or any(m.file_size > 12 * MIB for m in members)):
            raise ValueError('Expected manifest and two bounded development splits only.')
        return parse_bridge_files(archive.read, expected)


def parse_bridge_files(read_file, expected):
    raw = read_file('manifest.json')
    if sha256(raw).hexdigest() != expected:
        raise ValueError('Bridge training manifest differs from the pinned digest.')
    manifest = json.loads(raw)
    if manifest.get('version') != 7 or manifest.get('protocol') != 'bridge-v7':
        raise ValueError('Expected bridge-v7 data.')
    splits = {}
    for split in ('train', 'validation'):
        data = read_file(f'{split}.jsonl')
        info = manifest[split]
        if sha256(data).hexdigest() != info['sha256']:
            raise ValueError(f'{split} hash mismatch.')
        rows = [json.loads(line) for line in data.splitlines()]
        roles = ['system', 'user', 'assistant']
        if (len(rows) != info['rows'] or not rows
                or sorted({r['family'] for r in rows}) != info['families']
                or dict(Counter(r['category'] for r in rows)) != info['categories']
                or any([m['role'] for m in r['messages']] != roles for r in rows)):
            raise ValueError(f'{split} metadata does not match the manifest.')
        splits[split] = rows
    if set(manifest['train']['families']) & set(manifest['validation']['families']):
        raise ValueError('Training and validation families overlap.')
    return manifest, splits
'''

_INPUT = '''def bounded_read(path):
    if path.stat().st_size > 12 * MIB:
        raise ValueError('Bridge input exceeds the size limit.')
    return path.read_bytes()


if IS_KAGGLE:
    archives = [p for p in KAGGLE_INPUT.rglob('veyra_bridge_inputs.zip') if p.is_file()]
    folders = [p.parent for p in KAGGLE_INPUT.rglob('manifest.json')
               if all((p.parent / n).is_file() for n in ('train.jsonl', 'validation.jsonl'))]
    if len(archives) + len(folders) != 1:
        raise ValueError('Attach exactly one bridge input ZIP or its extracted private dataset.')
    if archives:
        manifest, splits = parse_bridge(bounded_read(archives[0]), BRIDGE_MANIFEST_SHA256)
    else:
        manifest, splits = parse_bridge_files(
            lambda name: bounded_read(folders[0] / name), BRIDGE_MANIFEST_SHA256)
else:
    from google.colab import files

    uploaded = files.upload()
    if list(uploaded) != ['veyra_bridge_inputs.zip']:
        raise ValueError('Select only veyra_bridge_inputs.zip.')
    manifest, splits = parse_bridge(uploaded.pop('veyra_bridge_inputs.zip'), BRIDGE_MANIFEST_SHA256)
    del uploaded
print({name: len(rows) for name, rows in splits.items()})
'''


def _settings(text: str, profile: str, context: int, save_steps: int) -> str:
    provenance = (
        "        'suite_challenge': manifest['suite_challenge'],\n"
        "        **({'bridge_manifest_sha256': BRIDGE_MANIFEST_SHA256,\n"
        "            'checkpoint_gate_sha256': manifest['checkpoint_gate_sha256']}\n"
        "           if 'checkpoint_gate_sha256' in manifest else {}),\n"
    )
    for pattern, replacement in (
        (r'^EPOCHS = .+$', 'EPOCHS = 2'),
        (r'^MAX_LENGTH = .+$', f'MAX_LENGTH = {context}'),
        (r'^RUN_NAME = [^\n]+\n(?: {12}[^\n]+\n)+', f"RUN_NAME = 'bridge-v7-{profile}'\n"),
        (r'^SAVE_STEPS = .+$', f'SAVE_STEPS = {save_steps}'),
        (r"^        \*\*\(\{'excluded_challenges'.*\n", provenance),
    ):
        text, count = re.subn(pattern, replacement, text, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f'Training template changed: expected one settings match for {pattern}.')
    return text.replace('<= 2048', '<= 4096').replace('256 to 2048', '256 to 4096')


def _notebook(template: Path, pin: str, profile: str, context: int, save_steps: int) -> dict:
    book = json.loads(read_bytes(template))
    cells = {cell['id']: cell for cell in book['cells']}

    def set_cell(name, code):
        if cells[name]['cell_type'] == 'code':
            compile(code, name, 'exec')
        cells[name]['source'] = code.splitlines(keepends=True)

    overview = ''.join(cells['overview']['source'])
    checkpoints = overview[overview.index('### Checkpoint storage'):]
    set_cell('overview', f'# Veyra bridge-v7 · {profile}\n\n'
             'Local preflight package. Do not upload until approved. When approved, attach only '
             '`veyra_bridge_inputs.zip` to a private notebook with a free T4; do not attach a '
             'freeze directory, reference keys or native artifacts. This notebook checks the '
             'exact manifest digest before loading the pinned Qwen3.5-4B NF4 base.\n\n' +
             checkpoints.replace('V7 may', 'Bridge-v7 may'))
    set_cell('data-validation', _LOADER + f"\nBRIDGE_MANIFEST_SHA256 = '{pin}'\n")
    set_cell('upload-training-data', _INPUT)
    set_cell('settings-and-encoding', _settings(''.join(cells['settings-and-encoding']['source']),
                                                profile, context, save_steps))
    book.setdefault('metadata', {})['veyra_bridge'] = {'manifest_sha256': pin, 'profile': profile}
    for cell in cells.values():
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None
    return book


def _select(cases, profile):
    if profile == 'full':
        return cases
    families = {}
    for case in cases:
        families.setdefault(case.task.track, case.family)
    selected = set(families.values())
    return [case for case in cases if case.family in selected]


def prepare_training(root: Path, template: Path, output: Path, profile: str,
                     context: int = 4096) -> dict:
    from .bridge_runner import SYSTEM, prompt_for

    if profile not in ('pilot', 'full') or context not in (2048, 3072, 4096):
        raise ValueError('Choose pilot/full and a 2048, 3072 or 4096 token context.')
    if output.exists():
        raise FileExistsError(output)
    manifest, train = load_cases(root, 'train')
    _, validation = load_cases(root, 'validation')
    validate_suite(root)
    train = _select(train, profile)
    # Uniform four microbatches per update. Drop at most three deterministic tail rows.
    dropped = len(train) % 4
    if dropped:
        train = train[:-dropped]
    if not train or not validation:
        raise ValueError('Both verified training and validation splits must have examples.')
    result = {'version': 7, 'protocol': 'bridge-v7', 'source': 'bundled-benign-programs',
              'verification': 'frozen-native-claims', 'suite_challenge': manifest['challenge'],
              'profile': profile, 'context': context, 'epochs': 2, 'accumulation': 4,
              'updates': len(train) // 2, 'dropped_for_batch_alignment': dropped}
    files = {}
    for split, cases in [('train', train), ('validation', validation)]:
        data = []
        for case in cases:
            user = prompt_for(case.task, 'combined')
            if user is None:
                raise ValueError(f'{case.task.id}: combined training view unavailable.')
            data.append({'family': case.family, 'category': case.task.track, 'messages': [
                {'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user},
                {'role': 'assistant', 'content': case.reference.model_dump_json()},
            ]})
        raw = _rows(data)
        result[split] = {'rows': len(data), 'families': sorted({r['family'] for r in data}),
                         'categories': dict(Counter(r['category'] for r in data)),
                         'sha256': _sha(raw)}
        files[f'{split}.jsonl'] = raw
    return _write_package(output, template, result, files)


def _write_package(output: Path, template: Path, result: dict, files: dict[str, bytes],
                   *, gate: dict | None = None) -> dict:
    files['manifest.json'] = json.dumps(result, sort_keys=True, indent=2).encode() + b'\n'
    pin = _sha(files['manifest.json'])
    save_steps = result.get('save_steps', 10)
    book = _notebook(template, pin, result['profile'], result['context'], save_steps)
    output.mkdir(parents=True)
    with ZipFile(output / ARCHIVE, 'x', compression=ZIP_DEFLATED) as archive:
        for name, payload in files.items():
            archive.writestr(ZipInfo(name), payload, compress_type=ZIP_DEFLATED)
    write_new_json(output / NOTEBOOK, book)
    if gate is not None:
        from .bridge_checkpoint import GATE_FILE

        write_new_json(output / GATE_FILE, gate)
    return {**validate_training(output), 'manifest_sha256': pin}


def _mode_first_answer(answer: Answer) -> str:
    """Write every unknown explicitly as null and match the local field order."""
    def fields(claim):
        result = {'slot': claim.slot, 'mode': claim.mode, 'value': claim.value,
                  'citations': claim.citations}
        if claim.gap is not None:
            result['gap'] = claim.gap
        if claim.symbols:
            result['symbols'] = claim.symbols
        return result

    return json.dumps({'paths': [{'input': p.input, 'claims': [fields(c) for c in p.claims]}
                                for p in answer.paths]}, ensure_ascii=True, separators=(',', ':'))


def _compiled_rows(cases: list[Case]) -> list[dict]:
    from .bridge_runner import SYSTEM, prompt_for
    from .bridge_verify import score_case

    data = []
    for case in cases:
        mode = 'combined' if case.task.disassembly else 'pseudocode'
        user = prompt_for(case.task, mode)
        if user is None:
            raise ValueError(f'{case.task.id}: training view unavailable.')
        visible = {e['id'] for e in json.loads(user)['evidence']}
        if not score_case(case, case.reference, visible_evidence=visible)['exact']:
            raise ValueError(f'{case.task.id}: target not supported by its training view.')
        data.append({'family': case.family, 'category': case.task.track, 'messages': [
            {'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user},
            {'role': 'assistant', 'content': _mode_first_answer(case.reference)},
        ]})
    return data


def prepare_compiled_training(root: Path, template: Path, output: Path) -> dict:
    """Create a small SFT pilot and pin a separate local mixed checkpoint gate."""
    from .bridge_checkpoint import GATE_FAMILY, checkpoint_plan
    from .bridge_compiled_examples import build_compiled_examples
    from .bridge_mixed_examples import build_expanded_mixed_examples

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    manifest, core = load_cases(root, 'train')
    _, development = load_cases(root, 'validation')
    gate = checkpoint_plan(manifest['challenge'], development)
    validation = [case for case in development if case.family != GATE_FAMILY]
    local = [case for case in development if case.family == GATE_FAMILY]
    compiled_catalog = build_compiled_examples()
    synthetic_catalog = build_expanded_mixed_examples()
    compiled = [row.case for row in compiled_catalog.entries]
    selected = {-(1 << 31), -37, -17, -11, -1, 0, 47, (1 << 31) - 1}
    synthetic = [row.case for row in synthetic_catalog.entries
                 if row.case.task.inputs[0] in selected]
    if len(compiled) != 36 or set(Counter(c.family for c in synthetic).values()) != {8}:
        raise ValueError('Unexpected compiled or synthetic pilot curriculum.')
    accumulation, epochs = 4, 2
    dropped = (len(core) + len(compiled) + len(synthetic)) % accumulation
    if dropped:
        core = core[:-dropped]
    train = [*core, *synthetic, *compiled]
    leakage = check_split_leakage({'train': train, 'validation': validation, 'local_gate': local})
    updates = epochs * (len(train) // accumulation)
    save_steps = updates // 2
    result = {
        'version': 7, 'protocol': 'bridge-v7', 'source': 'compiled-mixed-development',
        'verification': 'native-cross-checked-claims', 'suite_challenge': manifest['challenge'],
        'profile': 'compiled-pilot', 'context': 4096, 'epochs': epochs,
        'accumulation': accumulation, 'updates': updates, 'save_steps': save_steps,
        'checkpoint_candidates': [save_steps, updates], 'dropped_for_batch_alignment': dropped,
        'local_only_families': [GATE_FAMILY], 'checkpoint_gate_sha256': _sha(encoded(gate)),
        'leakage': leakage,
        'curriculum': {
            'frozen_train_rows': len(core),
            'synthetic_mixed_rows': len(synthetic),
            'compiled_mixed_rows': len(compiled),
            'synthetic_catalog_sha256': _sha(synthetic_catalog.payload()),
            'compiled_catalog_sha256': _sha(compiled_catalog.payload()),
        },
    }
    files = {}
    for split, cases in [('train', train), ('validation', validation)]:
        raw = _rows(_compiled_rows(cases))
        result[split] = {'rows': len(cases), 'families': sorted({c.family for c in cases}),
                         'categories': dict(Counter(c.task.track for c in cases)),
                         'sha256': _sha(raw)}
        files[f'{split}.jsonl'] = raw
    return _write_package(output, template, result, files, gate=gate)


def prepare_selective_training(
    root: Path, benchmark: Path, template: Path, output: Path,
) -> dict:
    """Package the new splits but keep the unchanged mixed checkpoint gate local."""
    from .bridge_checkpoint import GATE_FAMILY, checkpoint_plan

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    manifest, train = load_cases(root, 'train')
    _, development = load_cases(root, 'validation')
    if (manifest.get('purpose') != 'selective-abstention-sft'
            or manifest['splits']['holdout']['rows'] or not train or not development
            or len(train) % 4):
        raise ValueError('Expected a selective-abstention suite with batch-aligned training rows.')
    leakage = validate_suite(root)
    gate_manifest, gate_cases = load_cases(benchmark, 'validation')
    if manifest['excluded_suites'][0] != gate_manifest['challenge']:
        raise ValueError('The training suite was not screened against this checkpoint benchmark.')
    gate = checkpoint_plan(gate_manifest['challenge'], gate_cases)
    if GATE_FAMILY in {c.family for c in (*train, *development)}:
        raise ValueError('The local checkpoint family must not enter either SFT split.')
    updates = len(train) // 2
    result = {
        'version': 7, 'protocol': 'bridge-v7', 'source': 'selective-abstention-native',
        'verification': 'native-observations-and-explicit-dependencies',
        'suite_challenge': manifest['challenge'], 'profile': 'selective-pilot',
        'context': 4096, 'epochs': 2, 'accumulation': 4, 'updates': updates,
        'save_steps': updates // 2, 'checkpoint_candidates': [updates // 2, updates],
        'checkpoint_gate_sha256': _sha(encoded(gate)),
        'checkpoint_gate_suite_challenge': gate['suite_challenge'],
        'local_only_families': [GATE_FAMILY],
        'leakage': leakage,
    }
    files = {}
    for split, cases in [('train', train), ('validation', development)]:
        raw = _rows(_compiled_rows(cases))
        files[f'{split}.jsonl'] = raw
        result[split] = {'rows': len(cases), 'families': sorted({c.family for c in cases}),
                         'categories': dict(Counter(c.task.track for c in cases)),
                         'sha256': _sha(raw)}
    return _write_package(output, template, result, files, gate=gate)


def prepare_api_stub_training(
    root: Path, benchmark: Path, template: Path, output: Path,
) -> dict:
    """Package the exact reduced API requests without importing any local gate labels."""
    from .bridge_api_stubs import _reduced_rows
    from .bridge_checkpoint import GATE_FAMILY, checkpoint_plan
    from .bridge_suite import _records

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    manifest, train = load_cases(root, 'train')
    _, development = load_cases(root, 'validation')
    if (manifest.get('purpose') != 'compiled-api-stubs'
            or manifest['splits']['holdout']['rows'] or not train or not development):
        raise ValueError('Expected a compiled API-stub suite with only train and development rows.')
    leakage = validate_suite(root)
    gate_manifest, gate_cases = load_cases(benchmark, 'validation')
    if manifest['excluded_suites'][0] != gate_manifest['challenge']:
        raise ValueError('The API suite was not screened against this checkpoint benchmark.')
    gate = checkpoint_plan(gate_manifest['challenge'], gate_cases)
    if GATE_FAMILY in {case.family for case in (*train, *development)}:
        raise ValueError('The local checkpoint family must not enter either SFT split.')
    files, stats = {}, {}
    for split, cases in [('train', train), ('validation', development)]:
        prompts = list(_records(root / split / 'reduced.jsonl'))
        if (len(prompts) != manifest['splits'][split]['reduced_rows']
                or prompts != [row for case in cases for row in _reduced_rows(case)]):
            raise ValueError(f'{split}: reduced rows differ from the live inference protocol.')
        raw = _rows({k: row[k] for k in ('family', 'category', 'messages')} for row in prompts)
        files[f'{split}.jsonl'] = raw
        stats[split] = {'rows': len(prompts), 'families': sorted({r['family'] for r in prompts}),
                        'categories': dict(Counter(r['category'] for r in prompts)), 'sha256': _sha(raw)}
    accumulation, epochs = 4, 2
    step = (stats['train']['rows'] + accumulation - 1) // accumulation
    updates = step * epochs
    result = {
        'version': 7, 'protocol': 'bridge-v7', 'source': 'compiled-api-stubs-mixed-remainder',
        'verification': 'native-observations-and-runtime-request-parity',
        'suite_challenge': manifest['challenge'], 'profile': 'api-stub-pilot',
        'context': 4096, 'epochs': epochs, 'accumulation': accumulation,
        'updates': updates, 'save_steps': step, 'checkpoint_candidates': [step, updates],
        'checkpoint_gate_sha256': _sha(encoded(gate)),
        'checkpoint_gate_suite_challenge': gate['suite_challenge'],
        'local_only_families': [GATE_FAMILY], 'leakage': leakage, **stats,
    }
    return _write_package(output, template, result, files, gate=gate)


def validate_training(output: Path) -> dict:
    book = json.loads(read_bytes(output / NOTEBOOK))
    pin = book['metadata']['veyra_bridge']['manifest_sha256']
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell['id'], 'exec')
    pinned_cell = next(cell for cell in book['cells'] if cell['id'] == 'data-validation')
    if ''.join(pinned_cell['source']) != _LOADER + f"\nBRIDGE_MANIFEST_SHA256 = '{pin}'\n":
        raise ValueError('Notebook input validation or manifest pin was modified.')
    ctx = {}
    exec(_LOADER, ctx)  # noqa: S102 - repository-owned constant, never notebook or data input.
    manifest, splits = ctx['parse_bridge'](read_bytes(output / ARCHIVE, _MAX_BYTES), pin)
    if 'checkpoint_gate_sha256' in manifest:
        from .bridge_checkpoint import GATE_FILE

        gate = json.loads(read_bytes(output / GATE_FILE))
        archive_families = set(manifest['train']['families'] + manifest['validation']['families'])
        if archive_families & set(manifest['local_only_families']):
            raise ValueError('A local-only checkpoint family is present in the training ZIP.')
        settings = next(''.join(c['source']) for c in book['cells'] if c['id'] == 'settings-and-encoding')
        step, updates = manifest['save_steps'], manifest['updates']
        if (step * 2 != updates or manifest['checkpoint_candidates'] != [step, updates]
                or not re.search(rf'^SAVE_STEPS = {step}$', settings, flags=re.MULTILINE)):
            raise ValueError('Notebook checkpoint schedule differs from the package manifest.')
        if (_sha(encoded(gate)) != manifest['checkpoint_gate_sha256']
                or gate['suite_challenge'] != manifest.get(
                    'checkpoint_gate_suite_challenge', manifest['suite_challenge'])
                or [gate['excluded_family']] != manifest['local_only_families']):
            raise ValueError('Local checkpoint gate differs from the training package pin.')
    for rows in splits.values():
        for row in rows:
            answer = Answer.model_validate_json(row['messages'][2]['content'])
            if any(not c.citations for path in answer.paths for c in path.claims):
                raise ValueError('Uncited bridge training target.')
    return manifest
