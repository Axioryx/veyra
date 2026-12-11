import asyncio
import json
import os
import shutil
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import ValidationError

from . import dataset, evidence, investigation, reporting, storage
from .artifacts import analyze_file
from .behaviour_bench import prepare, reveal, score, validate_capture
from .behaviour_lab import capture, capture_branch
from .branch_bench import Split as BranchSplit
from .branch_bench import freeze_branch, prepare_branch, score_branch
from .branch_corpus import CorpusProfile, build_branch_corpus, validate_branch_corpus
from .branch_run import run_branch
from .llm import ModelConfig
from .program_bench import Split, export_tasks, score_program
from .temporal import benchmark_file
from .training import read_plan

app = typer.Typer(no_args_is_help=True, help='Local, read-only defensive research.')
providers = typer.Typer(no_args_is_help=True)
analysis = typer.Typer(no_args_is_help=True)
reports = typer.Typer(no_args_is_help=True)
datasets = typer.Typer(no_args_is_help=True)
benchmark = typer.Typer(no_args_is_help=True)
behaviour_bench = typer.Typer(no_args_is_help=True)
branch_bench = typer.Typer(no_args_is_help=True)
benchmark.add_typer(behaviour_bench, name='behaviour')
benchmark.add_typer(branch_bench, name='branch')
train = typer.Typer(no_args_is_help=True)
for name, commands in [('providers', providers), ('analyze', analysis), ('reports', reports),
                       ('dataset', datasets), ('benchmark', benchmark), ('train', train)]:
    app.add_typer(commands, name=name)

Db = Annotated[Path, typer.Option(envvar='VEYRA_DB', help='Local SQLite database.')]
DEFAULT_DB = Path('data/veyra.sqlite3')


def guard(func):
    @wraps(func)
    def wrapped(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ValidationError:
            message = 'Invalid configuration or structured input.'
        except ValueError as exc:
            message = str(exc)
        except FileExistsError:
            message = 'Destination already exists; choose a new path.'
        except (OSError, sqlite3.Error):
            message = 'Could not read or write the requested local file or database.'
        typer.echo(f'Error: {message}', err=True)
        raise typer.Exit(1)
    return wrapped


def emit(value):
    typer.echo(json.dumps(value, indent=2))


def model_config():
    data = {field: os.environ[env] for field, env in (
        ('provider', 'VEYRA_BACKEND'), ('base_url', 'VEYRA_ENDPOINT'), ('model', 'VEYRA_MODEL'),
        ('timeout', 'VEYRA_TIMEOUT'), ('max_output_tokens', 'VEYRA_OUTPUT_TOKENS'),
        ('context_length', 'VEYRA_CONTEXT_LENGTH'), ('temperature', 'VEYRA_TEMPERATURE'),
    ) if env in os.environ}
    return ModelConfig.model_validate(data)


@app.command()
@guard
def doctor():
    """Validate local configuration without contacting any service."""
    config = model_config()
    emit({'sqlite': sqlite3.sqlite_version, 'backend': config.provider,
          'model_config_valid': True, 'ollama_on_path': shutil.which('ollama') is not None,
          'live_inference_checked': False})


@app.command()
@guard
def init(db: Db = DEFAULT_DB):
    """Initialize or check the local WAL database."""
    with storage.connect(db) as conn:
        emit({'schema': conn.execute('PRAGMA user_version').fetchone()[0],
              'journal': conn.execute('PRAGMA journal_mode').fetchone()[0]})


@providers.command('status')
def provider_status():
    """List actually supported archive formats and operations."""
    emit({'native-jsonl': ['archive_ingest', 'local_lookup'],
          'threatfox-json': ['saved_get_iocs_ingest', 'local_lookup'], 'live_apis': []})


@app.command('collect')
@guard
def collect(path: Path, format: Annotated[str, typer.Option()] = 'native',
            available_at: Annotated[str | None, typer.Option()] = None, db: Db = DEFAULT_DB):
    """Import supplied historical records; never query an indicator or remote provider."""
    if format == 'native' and available_at is None:
        records = evidence.load_native(path)
    elif format == 'threatfox' and available_at:
        records = evidence.load_threatfox(path, available_at=datetime.fromisoformat(available_at))
    else:
        raise ValueError('Use native, or threatfox with --available-at and an explicit UTC offset.')
    with storage.connect(db) as conn:
        count = storage.ingest(conn, records)
    emit({'accepted': len(records), 'inserted': count, 'duplicates': len(records) - count})


@app.command()
@guard
def enrich(kind: str, value: str, db: Db = DEFAULT_DB):
    """Look up a known indicator in the local archive only."""
    with storage.connect(db) as conn:
        emit(storage.lookup(conn, checked_kind(kind), value))


def checked_kind(kind: str) -> evidence.Kind:
    if kind == 'domain':
        return 'domain'
    if kind == 'ip':
        return 'ip'
    if kind == 'sha256':
        return 'sha256'
    raise ValueError('Indicator kind must be domain, ip, or sha256.')


@app.command()
@guard
def investigate(kind: str, value: str, group: str, cutoff: str, db: Db = DEFAULT_DB,
                limit: Annotated[int, typer.Option(min=1, max=96)] = 32):
    """Freeze a case to evidence known at a specified ISO-8601 cutoff."""
    with storage.connect(db) as conn:
        ident = storage.scope(conn, checked_kind(kind), value, group,
                              datetime.fromisoformat(cutoff), limit)
    emit({'id': ident, 'state': 'scoped'})


@app.command()
@guard
def draft(ident: int, model: Annotated[bool, typer.Option('--model')] = False,
          db: Db = DEFAULT_DB):
    """Produce an archive-only draft or explicitly invoke the configured loopback model."""
    config = model_config() if model else None
    with storage.connect(db) as conn:
        result = investigation.draft(conn, ident, config=config)
    emit({'review_status': 'unreviewed', **result})


@app.command()
@guard
def review(ident: int, disposition: Literal['verified', 'corroborated', 'suspected',
           'insufficient_evidence', 'false_positive'],
           cite: Annotated[list[int] | None, typer.Option('--cite')] = None, db: Db = DEFAULT_DB):
    """Record the analyst's final disposition and citations."""
    with storage.connect(db) as conn:
        result = investigation.review(conn, ident, disposition, cite or [])
    emit(result)


@analysis.command('sample')
@guard
def analyze_sample(path: Path, authorized: Annotated[bool, typer.Option('--authorized')] = False,
                   record: Annotated[bool, typer.Option('--record')] = False,
                   db: Db = DEFAULT_DB):
    """Statically inspect a supplied, authorized local file; never execute it."""
    if not authorized:
        raise ValueError('Confirm that you are authorized to inspect this file with --authorized.')
    result = analyze_file(path)
    if result['status'] not in {'ok', 'warning'}:
        emit(result)
        raise typer.Exit(1)
    if record:
        with storage.connect(db) as conn:
            storage.record_artifact(conn, result)
    emit(result)


@analysis.command('show')
@guard
def show_artifact(sha256: str, db: Db = DEFAULT_DB):
    """Show recorded static metadata by fingerprint without reopening the file."""
    with storage.connect(db) as conn:
        emit(storage.artifact(conn, sha256))


@reports.command('list')
@guard
def list_reports(db: Db = DEFAULT_DB):
    """List investigation IDs and their persisted workflow states."""
    with storage.connect(db) as conn:
        emit([dict(row) for row in conn.execute('SELECT id, state, cutoff FROM investigations')])


@reports.command('show')
@guard
def show_report(ident: int, format: Literal['markdown', 'json'] = 'markdown', db: Db = DEFAULT_DB):
    """Render a defanged report with cutoff and evidence provenance."""
    with storage.connect(db) as conn:
        typer.echo(reporting.render(reporting.report(storage.investigation(conn, ident)), format))


@app.command('detect')
@guard
def detect(ident: int, db: Db = DEFAULT_DB):
    """Emit a clearly unvalidated exact-hash YARA candidate from a reviewed finding."""
    with storage.connect(db) as conn:
        emit(reporting.yara_candidate(storage.investigation(conn, ident)))


@app.command('backup')
@guard
def backup(output: Path, db: Db = DEFAULT_DB):
    """Write a consistent SQLite backup to a new file."""
    storage.backup(db, output)


@datasets.command('export')
@guard
def export_dataset(output: Path, db: Db = DEFAULT_DB):
    """Export sanitized, analyst-reviewed CC0 examples to a new JSONL file."""
    with storage.connect(db) as conn:
        emit({'examples': dataset.export(conn, output)})


@datasets.command('validate')
@guard
def validate_dataset(path: Path):
    """Validate sanitized examples and check the group split."""
    emit(dataset.validate(path))


@datasets.command('build-branches')
@guard
def build_branches(
    output: Path, holdout: Annotated[Path, typer.Option()], manifest: Annotated[Path, typer.Option()],
    profile: Annotated[CorpusProfile, typer.Option()] = 'grounded',
):
    """Build debugger-verified disassembly training examples from bundled benign programs."""
    emit(build_branch_corpus(output, holdout, manifest, profile))


@train.command('validate-branches')
@guard
def validate_branches(
    path: Path, config: Annotated[Path, typer.Option()], holdout: Annotated[Path, typer.Option()],
    manifest: Annotated[Path, typer.Option()],
):
    """Validate a branch corpus against a frozen holdout without starting training."""
    plan = read_plan(config)
    emit({'plan': plan.model_dump(), 'corpus': validate_branch_corpus(path, holdout, manifest)})


@train.command('validate')
@guard
def validate_training(path: Path, config: Annotated[Path, typer.Option()]):
    """Check the training plan and disjoint nonempty splits without starting training."""
    plan = read_plan(config)
    emit({'plan': plan.model_dump(), 'split_counts': dataset.validate(path, training=True)})


@benchmark.command('run')
@guard
def run_benchmark(path: Path, format: Literal['json', 'markdown'] = 'json'):
    """Replay the independent temporal baseline on a labelled fixture."""
    result = benchmark_file(path)
    if format == 'json':
        emit(result)
    else:
        lines = ['# Veyra-Temporal benchmark', '', '| Metric | Value |', '| --- | --- |']
        for key, value in result.items():
            display = (', '.join(map(str, value)) or '—') if isinstance(value, list) else value
            lines.append(f'| {key.replace("_", " ")} | {display} |')
        typer.echo('\n'.join(lines))


@benchmark.command('program-tasks')
@guard
def program_tasks(tasks: Path, split: Annotated[Split, typer.Option()] = 'test'):
    """Print one split's program-understanding prompts, without answers."""
    emit(export_tasks(tasks, split))


@benchmark.command('score-program')
@guard
def program_score(tasks: Path, key: Path, predictions: Path,
                  split: Annotated[Split, typer.Option()] = 'test'):
    """Score offline behaviour claims, evidence and abstention against the answer key."""
    emit(score_program(tasks, key, predictions, split))


def _write_benchmark_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as file:
        json.dump(payload, file, indent=2)
        file.write('\n')


@behaviour_bench.command('capture')
@guard
def capture_behaviour(output: Path):
    """Build and run the bundled benign Windows fixtures; save private observations."""
    _write_benchmark_json(output, validate_capture(capture()))


@behaviour_bench.command('prepare')
@guard
def prepare_behaviour(capture_file: Path, output: Path):
    """Export static and visible-run evidence; withhold the target outcomes."""
    _write_benchmark_json(output, prepare(capture_file))


@behaviour_bench.command('reveal')
@guard
def reveal_behaviour(capture_file: Path, predictions: Path, output: Path):
    """Freeze submitted predictions and export the target observations for revision."""
    _write_benchmark_json(output, reveal(capture_file, predictions))


@behaviour_bench.command('score')
@guard
def score_behaviour(capture_file: Path, revealed: Path, revisions: Path):
    """Compare pre-trace predictions and trace-cited revisions with observed outcomes."""
    emit(score(capture_file, revealed, revisions))


@branch_bench.command('capture')
@guard
def capture_branches(output: Path):
    """Build and run bundled benign branch fixtures; save private observations."""
    _write_benchmark_json(output, validate_capture(capture_branch()))


@branch_bench.command('freeze')
@guard
def freeze_branches(bundle: Path, output: Path):
    """Pin a private branch bundle without exporting its tasks or answers."""
    _write_benchmark_json(output, freeze_branch(bundle))


@branch_bench.command('prepare')
@guard
def prepare_branches(
    capture_file: Path, output: Path, split: Annotated[BranchSplit, typer.Option()] = 'test',
    manifest: Annotated[Path | None, typer.Option()] = None,
):
    """Export branch prompts containing disassembly and inputs, never run results."""
    _write_benchmark_json(output, prepare_branch(capture_file, split, manifest))


@branch_bench.command('run')
@guard
def run_branches(prompts: Path, output: Path):
    """Collect trace-free answers from the configured loopback model server."""
    if output.exists():
        raise FileExistsError(output)
    _write_benchmark_json(output, asyncio.run(run_branch(prompts, model_config())))


@branch_bench.command('score')
@guard
def score_branches(
    capture_file: Path, predictions: Path, split: Annotated[BranchSplit, typer.Option()] = 'test',
    manifest: Annotated[Path | None, typer.Option()] = None,
):
    """Score branch operands, direction, citations and outcomes independently."""
    emit(score_branch(capture_file, predictions, split, manifest))
