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
from .branch_counterfactual import (
    prepare_caller_counterfactual,
    prepare_counterfactual,
    score_caller_counterfactual,
    score_counterfactual,
)
from .branch_pairs import Condition, prepare_pair, score_pair
from .branch_report import build_branch_report, render_branch_report
from .branch_run import (
    branch_jumps,
    branch_operands,
    branch_successors,
    run_assisted_branch,
    run_branch,
    run_jump_assisted_branch,
    run_successor_assisted_branch,
)
from .cross_function_bench import (
    cross_function_evidence,
    prepare_cross_function,
    run_cross_function,
    score_cross_function,
)
from .cross_function_lab import capture_cross_function
from .curriculum_archive import build_archive, validate_archive
from .curriculum_bench import freeze as freeze_curriculum
from .curriculum_bench import run_curriculum, score_curriculum
from .curriculum_cot_archive import build_archive as build_cot_archive
from .curriculum_cot_archive import validate_archive as validate_cot_archive
from .curriculum_cot_bench import freeze as freeze_cot
from .curriculum_cot_bench import run as run_cot
from .curriculum_cot_bench import score as score_cot
from .curriculum_route_archive import build_archive as build_route_archive
from .curriculum_route_archive import validate_archive as validate_route_archive
from .curriculum_route_bench import freeze as freeze_route
from .curriculum_route_bench import run as run_route
from .curriculum_route_bench import score as score_route
from .curriculum_v10_archive import build_archive as build_v10_archive
from .curriculum_v10_archive import validate_archive as validate_v10_archive
from .disassembly_bench import freeze_disassembly, run_disassembly_benchmark
from .disassembly_report import ReviewMode, build_disassembly_report, render_disassembly_report
from .hybrid_bench import freeze_hybrid
from .hybrid_corpus import build_hybrid, validate_hybrid
from .llm import ModelConfig
from .program_bench import Split, export_tasks, score_program
from .state_bench import prepare_state, run_state, score_state
from .state_controls import prepare_controls, run_controls, score_controls
from .state_lab import capture_state
from .temporal import benchmark_file
from .training import read_plan
from .transition_corpus import build_transitions, validate_transitions
from .value_bench import prepare_value, run_value, score_value

app = typer.Typer(no_args_is_help=True, help='Local, read-only defensive research.')
providers = typer.Typer(no_args_is_help=True)
analysis = typer.Typer(no_args_is_help=True)
reports = typer.Typer(no_args_is_help=True)
datasets = typer.Typer(no_args_is_help=True)
benchmark = typer.Typer(no_args_is_help=True)
behaviour_bench = typer.Typer(no_args_is_help=True)
branch_bench = typer.Typer(no_args_is_help=True)
cross_function_bench = typer.Typer(no_args_is_help=True)
curriculum_bench = typer.Typer(no_args_is_help=True)
curriculum_cot_bench = typer.Typer(no_args_is_help=True)
curriculum_route_bench = typer.Typer(no_args_is_help=True)
disassembly_bench = typer.Typer(no_args_is_help=True)
state_bench = typer.Typer(no_args_is_help=True)
value_bench = typer.Typer(no_args_is_help=True)
benchmark.add_typer(behaviour_bench, name='behaviour')
benchmark.add_typer(branch_bench, name='branch')
benchmark.add_typer(cross_function_bench, name='cross-function')
benchmark.add_typer(curriculum_bench, name='curriculum')
benchmark.add_typer(curriculum_cot_bench, name='curriculum-cot')
benchmark.add_typer(curriculum_route_bench, name='curriculum-route')
benchmark.add_typer(disassembly_bench, name='disassembly')
benchmark.add_typer(state_bench, name='state')
benchmark.add_typer(value_bench, name='value')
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


@datasets.command('build-curriculum')
@guard
def build_curriculum(output: Path, benchmark: Annotated[Path, typer.Option()]):
    """Generate and natively check the V6 training ZIP against a frozen benchmark."""
    emit(build_archive(benchmark, output))


@train.command('validate-curriculum')
@guard
def validate_curriculum(archive: Path, benchmark: Annotated[Path, typer.Option()]):
    """Recompute V6 labels and compare the uploaded archive without training."""
    emit(validate_archive(benchmark, archive))


@datasets.command('build-curriculum-cot')
@guard
def build_curriculum_cot(output: Path, benchmark: Annotated[Path, typer.Option()]):
    """Generate and natively check the V8 process-supervised ZIP against a frozen benchmark."""
    emit(build_cot_archive(benchmark, output))


@train.command('validate-curriculum-cot')
@guard
def validate_curriculum_cot(archive: Path, benchmark: Annotated[Path, typer.Option()]):
    """Recompute V8 labels (work trace stripped) and compare the uploaded archive."""
    emit(validate_cot_archive(benchmark, archive))


@datasets.command('build-curriculum-route')
@guard
def build_curriculum_route(output: Path, benchmark: Annotated[Path, typer.Option()]):
    """Generate and natively check the V9 verifier-routed ZIP against a frozen benchmark."""
    emit(build_route_archive(benchmark, output))


@train.command('validate-curriculum-route')
@guard
def validate_curriculum_route(archive: Path, benchmark: Annotated[Path, typer.Option()]):
    """Resolve V9 routes (audit work stripped) to V6 labels and compare the uploaded archive."""
    emit(validate_route_archive(benchmark, archive))


@datasets.command('build-curriculum-v10')
@guard
def build_curriculum_v10(output: Path, benchmark: Annotated[Path, typer.Option()]):
    """Build the V10 ZIP: V9 routing with `missing` down-sampled in the trained splits."""
    emit(build_v10_archive(benchmark, output))


@train.command('validate-curriculum-v10')
@guard
def validate_curriculum_v10(archive: Path, benchmark: Annotated[Path, typer.Option()]):
    """Recompute the rebalanced V10 labels and compare the uploaded archive."""
    emit(validate_v10_archive(benchmark, archive))


@datasets.command('build-hybrid')
@guard
def build_hybrid_data(output: Path, benchmark: Annotated[Path, typer.Option()]):
    """Capture bundled Windows programs and build the v7 training ZIP."""
    emit(build_hybrid(output, benchmark))


@train.command('validate-hybrid')
@guard
def validate_hybrid_data(directory: Path, benchmark: Annotated[Path, typer.Option()]):
    """Check the v7 archive against native observations and frozen holdouts."""
    emit(validate_hybrid(directory, benchmark))


@datasets.command('build-transitions')
@guard
def build_transition_data(
    output: Path, holdout: Annotated[Path, typer.Option()],
    transfer: Annotated[Path | None, typer.Option(
        help='Build v5 instead of v4 and exclude this second frozen state capture.',
    )] = None,
):
    """Capture bundled programs and exclude frozen state benchmark tasks."""
    emit(build_transitions(output, holdout, transfer))


@train.command('validate-transitions')
@guard
def validate_transition_data(
    path: Path, holdout: Annotated[Path, typer.Option()],
    transfer: Annotated[Path | None, typer.Option(help='Second frozen state capture for v5.')] = None,
):
    """Reconstruct transition labels offline and check the upload ZIP."""
    emit(validate_transitions(path, holdout, transfer))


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


@benchmark.command('freeze-hybrid')
@guard
def freeze_v7(
    output: Path, original: Annotated[Path, typer.Option()], transfer: Annotated[Path, typer.Option()],
    prior_cross: Annotated[list[Path] | None, typer.Option()] = None,
):
    """Freeze fresh compiled Windows state and cross-function tasks before training."""
    emit(freeze_hybrid(output, original, transfer, prior_cross or []))


@curriculum_bench.command('freeze')
@guard
def freeze_v6(output: Path):
    """Check 400 synthetic tasks on x86-64 and freeze a prompt-only file and manifest."""
    emit(freeze_curriculum(output))


@curriculum_bench.command('run')
@guard
def run_v6(prompts: Path, output: Path):
    """Submit the frozen questions to a trusted loopback chat server without a key."""
    if output.exists():
        raise FileExistsError(output)
    _write_benchmark_json(output, asyncio.run(run_curriculum(prompts, model_config())))


@curriculum_bench.command('score')
@guard
def score_v6(benchmark: Path, predictions: Path):
    """Score exact answers, state tracking, equality cases and missing evidence."""
    emit(score_curriculum(benchmark, predictions))


@curriculum_cot_bench.command('freeze')
@guard
def freeze_v8(output: Path):
    """Freeze the V8 process-supervised benchmark (work trace in the frozen labels)."""
    emit(freeze_cot(output))


@curriculum_cot_bench.command('run')
@guard
def run_v8(prompts: Path, output: Path):
    """Submit the frozen V8 questions to a trusted loopback chat server without a key."""
    if output.exists():
        raise FileExistsError(output)
    _write_benchmark_json(output, asyncio.run(run_cot(prompts, model_config())))


@curriculum_cot_bench.command('score')
@guard
def score_v8(benchmark: Path, predictions: Path):
    """Score V8 answers (work stripped) plus the self-consistency of each work trace."""
    emit(score_cot(benchmark, predictions))


@curriculum_route_bench.command('freeze')
@guard
def freeze_v9(output: Path):
    """Freeze the V9 benchmark: routed call labels, V8 work labels for audit."""
    emit(freeze_route(output))


@curriculum_route_bench.command('run')
@guard
def run_v9(prompts: Path, output: Path):
    """Submit the frozen V9 questions to a trusted loopback chat server without a key."""
    if output.exists():
        raise FileExistsError(output)
    _write_benchmark_json(output, asyncio.run(run_route(prompts, model_config())))


@curriculum_route_bench.command('score')
@guard
def score_v9(benchmark: Path, predictions: Path):
    """Resolve each route through the verifier and score routing, abstention and audit."""
    emit(score_route(benchmark, predictions))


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
def run_branches(
    prompts: Path, output: Path,
    operand_assist: Annotated[bool, typer.Option(
        help='Supply statically computed CMP operands, never traces or outcomes.',
    )] = False,
    jump_assist: Annotated[bool, typer.Option(
        help='Supply CMP operands and decisive jump directions, never traces or outcomes.',
    )] = False,
    successor_assist: Annotated[bool, typer.Option(
        help='Also supply the selected successor’s callee return, not the file outcome.',
    )] = False,
):
    """Collect trace-free answers from the configured loopback model server."""
    if sum((operand_assist, jump_assist, successor_assist)) > 1:
        raise ValueError('Choose at most one of --operand-assist, --jump-assist, --successor-assist.')
    if output.exists():
        raise FileExistsError(output)
    if successor_assist:
        run = run_successor_assisted_branch
    elif jump_assist:
        run = run_jump_assisted_branch
    elif operand_assist:
        run = run_assisted_branch
    else:
        run = run_branch
    _write_benchmark_json(output, asyncio.run(run(prompts, model_config())))


@branch_bench.command('operands')
@guard
def inspect_branch_operands(
    prompts: Path, output: Path,
    with_direction: Annotated[bool, typer.Option(
        help='Also export the direction of the decisive jump.',
    )] = False,
    with_return: Annotated[bool, typer.Option(
        help='Export the direction and static should_report return value.',
    )] = False,
):
    """Save static comparison evidence derived from the exported prompts."""
    evidence = branch_successors if with_return else (
        branch_jumps if with_direction else branch_operands
    )
    _write_benchmark_json(output, evidence(prompts))


@state_bench.command('capture')
@guard
def capture_states(
    output: Path,
    transfer: Annotated[bool, typer.Option(
        help='Use the separate post-v4 transfer programs instead of the original diagnostic.',
    )] = False,
):
    """Record native register writes from bundled Windows x64 arithmetic fixtures."""
    _write_benchmark_json(output, capture_state(transfer=transfer))


@state_bench.command('prepare')
@guard
def prepare_states(capture: Path, output: Path):
    """Freeze two input orders per build plus a withheld-helper control."""
    _write_benchmark_json(output, prepare_state(capture))


@state_bench.command('run')
@guard
def run_states(prompts: Path, output: Path):
    """Predict registers and branch effects on a loopback inference server."""
    if output.exists():
        raise FileExistsError(output)
    _write_benchmark_json(output, asyncio.run(run_state(prompts, model_config())))


@state_bench.command('score')
@guard
def score_states(capture: Path, predictions: Path):
    """Locate the first divergent register, then score outcomes and uncertainty."""
    emit(score_state(capture, predictions))


@state_bench.command('prepare-controls')
@guard
def prepare_state_controls(capture: Path, output: Path):
    """Separate inputs and construct one-step tasks with observed source operands."""
    _write_benchmark_json(output, prepare_controls(capture))


@state_bench.command('run-controls')
@guard
def run_state_controls(prompts: Path, output: Path):
    """Run independent single-input and isolated instruction requests on loopback."""
    if output.exists():
        raise FileExistsError(output)
    _write_benchmark_json(output, asyncio.run(run_controls(prompts, model_config())))


@state_bench.command('score-controls')
@guard
def score_state_controls(capture: Path, paired: Path, predictions: Path):
    """Compare with paired answers and audit EAX/RET contradictions without rewriting them."""
    emit(score_controls(capture, paired, predictions))


@cross_function_bench.command('capture')
@guard
def capture_functions(output: Path):
    """Build and observe the six bundled Windows x64 arithmetic programs."""
    if output.exists():
        raise FileExistsError(output)
    _write_benchmark_json(output, capture_cross_function())


@cross_function_bench.command('prepare')
@guard
def prepare_functions(capture: Path, output: Path):
    """Export matched intact and missing-helper listings without traces."""
    _write_benchmark_json(output, prepare_cross_function(capture))


@cross_function_bench.command('evidence')
@guard
def inspect_function_paths(prompts: Path, output: Path):
    """Audit static calls, branches, returns and blockers without a model."""
    _write_benchmark_json(output, cross_function_evidence(prompts))


@cross_function_bench.command('run')
@guard
def run_functions(
    prompts: Path, output: Path,
    evidence_assist: Annotated[bool, typer.Option(
        help='Supply static intermediate paths but not final entry returns.',
    )] = False,
):
    """Ask a loopback model for intermediate and final returns on both inputs."""
    if output.exists():
        raise FileExistsError(output)
    _write_benchmark_json(output, asyncio.run(run_cross_function(
        prompts, model_config(), evidence_assist=evidence_assist,
    )))


@cross_function_bench.command('score')
@guard
def score_functions(capture: Path, predictions: Path):
    """Score exact paths, returns, abstention and paired correctness offline."""
    emit(score_cross_function(capture, predictions))


@disassembly_bench.command('freeze')
@guard
def freeze_disassembly_suite(suite: Path, manifest: Path):
    """Freeze reviewed disassembly labels and both listing views."""
    _write_benchmark_json(manifest, freeze_disassembly(suite))


@disassembly_bench.command('run')
@guard
def run_disassembly_suite(
    suite: Path, manifest: Path, output: Path,
    review: Annotated[ReviewMode | None, typer.Option(help='Optional local model evidence mode.')]
    = None,
):
    """Score verifier or model findings against the frozen, independently observed cases."""
    if output.exists():
        raise FileExistsError(output)
    report = asyncio.run(run_disassembly_benchmark(
        suite, manifest, review, model_config() if review else None,
    ))
    _write_benchmark_json(output, report)


@analysis.command('disassembly')
@guard
def analyze_disassembly(
    listing: Path, output: Path,
    entry: Annotated[str, typer.Option(help='Entry symbol; called with the given signed ECX.')],
    target: Annotated[str, typer.Option(help='Direct call or tail-jump target to check.')],
    inputs: Annotated[list[int], typer.Option('--input', help='Concrete input; repeat as needed.')],
    markdown: Annotated[Path | None, typer.Option()] = None,
    observations: Annotated[Path | None, typer.Option(help='Separate recorded effect JSON.')] = None,
    review: Annotated[ReviewMode | None, typer.Option(help='Optional local model evidence mode.')]
    = None,
):
    """Verify supported concrete paths in GNU objdump PE/x64 text, without execution."""
    if markdown is not None and markdown.resolve() == output.resolve():
        raise ValueError('Use different paths for the JSON and Markdown reports.')
    for path in (output, markdown):
        if path is not None and path.exists():
            raise FileExistsError(path)
    report = asyncio.run(build_disassembly_report(
        listing, entry, target, inputs, observations=observations,
        mode=review, config=model_config() if review else None,
    ))
    _write_benchmark_json(output, report)
    if markdown is not None:
        with markdown.open('x', encoding='utf-8') as stream:
            stream.write(render_disassembly_report(report))


@branch_bench.command('report')
@guard
def report_branches(
    prompts: Path, output: Path,
    markdown: Annotated[Path | None, typer.Option(help='Also save a readable Markdown report.')]
    = None,
    explain: Annotated[bool, typer.Option(help='Review cited claims from the configured local model.')]
    = False,
):
    """Verify paths and save cited findings without executing a binary."""
    if markdown is not None and markdown.resolve() == output.resolve():
        raise ValueError('Use different paths for the JSON and Markdown reports.')
    for path in (output, markdown):
        if path is not None and path.exists():
            raise FileExistsError(path)
    report = asyncio.run(build_branch_report(prompts, model_config() if explain else None))
    _write_benchmark_json(output, report)
    if markdown is not None:
        with markdown.open('x', encoding='utf-8') as stream:
            stream.write(render_branch_report(report))


@branch_bench.command('score')
@guard
def score_branches(
    capture_file: Path, predictions: Path, split: Annotated[BranchSplit, typer.Option()] = 'test',
    manifest: Annotated[Path | None, typer.Option()] = None,
):
    """Score branch operands, direction, citations and outcomes independently."""
    emit(score_branch(capture_file, predictions, split, manifest))


@branch_bench.command('prepare-pair')
@guard
def prepare_branch_pair(
    bundle: Path, output: Path, manifest: Annotated[Path, typer.Option()],
    condition: Annotated[Condition, typer.Option()],
):
    """Export only the visible or the withheld condition of a frozen paired benchmark."""
    _write_benchmark_json(output, prepare_pair(bundle, manifest, condition))


@branch_bench.command('score-pair')
@guard
def score_branch_pair(
    bundle: Path, visible_answers: Path, withheld_answers: Path,
    manifest: Annotated[Path, typer.Option()],
):
    """Compare grounded full-evidence predictions with justified abstentions."""
    emit(score_pair(bundle, manifest, visible_answers, withheld_answers))


@branch_bench.command('prepare-counterfactual')
@guard
def prepare_branch_counterfactual(
    bundle: Path, output: Path, manifest: Annotated[Path, typer.Option()],
    condition: Annotated[Condition, typer.Option()],
    caller: Annotated[bool, typer.Option(
        help='The caller condition, not the callee, is inverted.',
    )] = False,
):
    """Verify opposite-outcome twins and export their isolated prompts."""
    prepare = prepare_caller_counterfactual if caller else prepare_counterfactual
    _write_benchmark_json(output, prepare(bundle, manifest, condition))


@branch_bench.command('score-counterfactual')
@guard
def score_branch_counterfactual(
    bundle: Path, visible_answers: Path, withheld_answers: Path,
    manifest: Annotated[Path, typer.Option()],
    caller: Annotated[bool, typer.Option(
        help='Score the caller-inverted counterfactual split.',
    )] = False,
):
    """Score individual answers and both sides of each opposite-outcome twin."""
    score = score_caller_counterfactual if caller else score_counterfactual
    emit(score(bundle, manifest, visible_answers, withheld_answers))


@value_bench.command('prepare')
@guard
def prepare_values(reference: Path, output: Path):
    """Export signed register-value tasks without expected answers."""
    _write_benchmark_json(output, prepare_value(reference))


@value_bench.command('run')
@guard
def run_values(prompts: Path, output: Path):
    """Predict EAX from disassembly on the configured loopback model."""
    if output.exists():
        raise FileExistsError(output)
    _write_benchmark_json(output, asyncio.run(run_value(prompts, model_config())))


@value_bench.command('score')
@guard
def score_values(reference: Path, predictions: Path):
    """Score exact register values and abstentions by operation."""
    emit(score_value(reference, predictions))
