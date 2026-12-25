"""Freeze native v7 tasks before generating a single training example."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from .behaviour_bench import _digest
from .branch_corpus import _assembly_key
from .cross_function_bench import prepare_cross_function
from .curriculum import generate
from .curriculum_bench import _prompts
from .evidence import read_bytes
from .state_bench import _checkpoints, prepare_state
from .state_controls import _operands, prepare_controls
from .state_lab import capture_fresh_state
from .transition_corpus import _canonical, _verify_step


def _listing(build: dict) -> str:
    text = build['disassembly']
    if 'runs' in build:
        return _assembly_key(text.split('\n\n')[1])
    # Cross-function cases retain objdump's long absolute addresses, unlike state prompts.
    return re.sub(r'\b[0-9a-f]{9,16}\b', '@', text)


@dataclass
class Exclusions:
    challenges: dict[str, str] = field(default_factory=dict)
    families: set[str] = field(default_factory=set)
    binaries: set[str] = field(default_factory=set)
    listings: set[str] = field(default_factory=set)
    prompts: set[str] = field(default_factory=set)

    def exclude(self, builds: list[dict]) -> None:
        self.families.update(b['family'] for b in builds)
        self.binaries.update(b['binary_sha256'] for b in builds)
        self.listings.update(_listing(b) for b in builds)

    def check_split(self, builds: list[dict]) -> None:
        for build in builds:
            if (build['family'] in self.families or build['binary_sha256'] in self.binaries
                    or _listing(build) in self.listings):
                raise ValueError(f'{build["family"]}: reused family, binary or listing across splits.')
        self.exclude(builds)


def _without_id(task):
    return {k: v for k, v in task.items() if k != 'id'}


def _native_tasks(root: Path, name: str, blocked: Exclusions, *, create: bool) -> dict:
    folder = root / name
    capture = folder / 'capture.json'
    data = json.loads(read_bytes(capture))
    state = 'builds' in data
    builds = data['builds' if state else 'cases']
    if name in ('fresh', 'cross'):
        blocked.check_split(builds)
    else:
        blocked.exclude(builds)
    prompts = prepare_state(capture) if state else prepare_cross_function(capture)
    files = {'prompts': prompts}
    if state:
        controls = prepare_controls(capture)
        files['controls'] = controls
        for q in controls['operations'] + controls['singles']:
            blocked.prompts.add(_canonical(_without_id(q)))
        for task in prompts['tasks']:
            points = _checkpoints(task['disassembly'])
            slots = [f'{a} {reg}' for a, _, reg in points[:-1]] + ['RET eax']
            blocked.prompts.add(_canonical({**_without_id(task), 'checkpoints': slots}))
        for build in builds:
            for run in build['runs']:
                for address, text, before in _operands(
                    build['disassembly'], run['input'], run['steps'],
                ):
                    _verify_step(text, before, run['steps'][address])
    else:
        for task in prompts['tasks']:
            blocked.prompts.add(_canonical(_without_id(task)))
    for kind, content in files.items():
        path = folder / f'{kind}.json'
        if create:
            path.write_bytes(json.dumps(content, indent=2).encode())
        elif _digest(json.loads(read_bytes(path))) != _digest(content):
            raise ValueError(f'Modified {name} {kind}.')
        if content['challenge'] in blocked.challenges.values():
            raise ValueError('Benchmark captures must be distinct.')
        blocked.challenges[f'{name}-{kind}'] = content['challenge']
    return {'families': len({b['family'] for b in builds}), 'binaries': len(builds),
            'capture_sha256': _digest(data), 'requests': len(prompts['tasks']),
            'controls': len(controls['operations']) + len(controls['singles']) if state else 0}


def _collect(root: Path, extra: int, *, create: bool) -> tuple[dict, Exclusions]:
    blocked = Exclusions()
    rows = generate('benchmark', set())
    blocked.challenges['curriculum'] = _prompts(rows)['challenge']
    blocked.prompts.update(_canonical(json.loads(r['messages'][1]['content'])) for r in rows)
    names = ['original', 'transfer', *(f'prior-cross-{i}' for i in range(extra)), 'fresh', 'cross']
    suites = {n: _native_tasks(root, n, blocked, create=create) for n in names}
    return {'version': 7, 'extra_cross': extra, 'suites': suites,
            'challenges': blocked.challenges}, blocked


def exclusions(root: Path) -> Exclusions:
    manifest = json.loads(read_bytes(root / 'manifest.json'))
    count = manifest['extra_cross']
    if type(count) is not int or not 0 <= count <= 10:
        raise ValueError('Invalid number of cross-function regression sets.')
    expected, blocked = _collect(root, count, create=False)
    if _digest(manifest) != _digest(expected):
        raise ValueError('Frozen hybrid benchmark changed.')
    return blocked


def freeze_hybrid(output: Path, original: Path, transfer: Path, prior_cross: list[Path]) -> dict:
    """Only bundled fixtures execute. Existing capture files are read as JSON, never as code."""
    from .hybrid_cross import capture_cross_split

    if output.exists():
        raise FileExistsError(output)
    if len(prior_cross) > 10:
        raise ValueError('At most ten previous cross-function captures.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / 'bench'
        prior = {'original': original, 'transfer': transfer,
                 **{f'prior-cross-{i}': p for i, p in enumerate(prior_cross)}}
        for name, path in prior.items():
            (root / name).mkdir(parents=True)
            raw = read_bytes(path)
            if ('cases' if name.startswith('prior-cross') else 'builds') not in json.loads(raw):
                raise ValueError(f'Wrong capture type for {name}.')
            (root / name / 'capture.json').write_bytes(raw)
        for name, data in [('fresh', capture_fresh_state()),
                           ('cross', capture_cross_split('benchmark'))]:
            (root / name).mkdir()
            (root / name / 'capture.json').write_bytes(json.dumps(data).encode())
        manifest, _ = _collect(root, len(prior_cross), create=True)
        (root / 'manifest.json').write_bytes(json.dumps(manifest, indent=2).encode())
        root.rename(output)
    return manifest
