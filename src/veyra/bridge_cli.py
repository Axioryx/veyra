"""Local-only commands for the verifier-first research iteration."""

import asyncio
import json
from pathlib import Path
from typing import Annotated, Literal

import typer

from .bridge_contract import Answer
from .bridge_package import prepare_training, validate_training
from .bridge_reconstruct import compare_reconstruction
from .bridge_suite import freeze_bridge, load_cases, validate_suite, write_new_json
from .bridge_verify import score_case
from .cli import emit, guard, model_config
from .evidence import read_bytes

app = typer.Typer(no_args_is_help=True, help='Freeze, score and package local benign bridge tasks.')
Split = Literal['train', 'validation', 'holdout']


@app.command()
@guard
def audit(output: Path, root: Path = Path('.')):
    """Re-score saved experiments without rerunning inference."""
    from .bridge_audit import audit as replay

    if output.exists():
        raise FileExistsError(output)
    write_new_json(output, replay(root))


@app.command()
@guard
def freeze(output: Path):
    """Build bundled native fixtures and freeze local-only datasets and keys."""
    emit(freeze_bridge(output))


@app.command('freeze-holdout')
@guard
def freeze_holdout(output: Path):
    """Build and freeze the Phase 4 self-written C holdout; the answer key stays under data/."""
    from .holdout_lab import freeze_holdout as build

    emit(build(output))


_HOLDOUT_SLICE = Path('data/phase4-holdout-slice')


@app.command('holdout-review-packets')
@guard
def holdout_review_packets(output: Path, suite: Path = _HOLDOUT_SLICE):
    """Write human-readable reviewer packets (Markdown) for a frozen holdout."""
    from .holdout_review import build_packets, render_packets_markdown

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    result = build_packets(suite)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as handle:
        handle.write(render_packets_markdown(result).encode() + b'\n')
    emit({'protocol': result['protocol'], 'challenge': result['challenge'],
          'task_count': result['task_count'], 'mechanical_qa': result['mechanical_qa'],
          'packets': output.as_posix()})


@app.command('holdout-review-template')
@guard
def holdout_review_template(output: Path, suite: Path = _HOLDOUT_SLICE):
    """Write a blank sign-off a reviewer fills in, pinned to the live freeze."""
    from .holdout_review import signoff_template

    write_new_json(output, signoff_template(suite))


@app.command('holdout-review-verify')
@guard
def holdout_review_verify(signoff: Path, suite: Path = _HOLDOUT_SLICE):
    """Validate a completed sign-off against the frozen holdout; accept or reject."""
    from .holdout_review import SignOff, validate_signoff

    record = SignOff.model_validate_json(read_bytes(signoff))
    emit(validate_signoff(suite, record))


@app.command('holdout-review-bind')
@guard
def holdout_review_bind(signoff: Path, suite: Path = _HOLDOUT_SLICE):
    """Bind an accepted sign-off into the frozen holdout as review.json."""
    from .holdout_review import SignOff, bind_signoff

    record = SignOff.model_validate_json(read_bytes(signoff))
    emit(bind_signoff(suite, record))


@app.command('mixed-examples')
@guard
def mixed_examples(output: Path):
    """Export independent native-checked synthetic examples to a fresh local directory."""
    from .bridge_mixed_examples import export_mixed_examples

    emit(export_mixed_examples(output))


@app.command('expanded-mixed-examples')
@guard
def expanded_mixed_examples(output: Path):
    """Export the balanced expanded synthetic catalog without touching the original."""
    from .bridge_mixed_examples import export_expanded_mixed_examples

    emit(export_expanded_mixed_examples(output))


@app.command('compiled-mixed-examples')
@guard
def compiled_mixed_examples(output: Path):
    """Build bundled PE32+ omission examples and preserve local native witnesses."""
    from .bridge_compiled_examples import export_compiled_examples

    emit(export_compiled_examples(output))


@app.command()
@guard
def validate(suite: Path):
    """Verify archive integrity, reference consistency and split isolation."""
    emit(validate_suite(suite))


def _require_case(suite: Path, split: Split, task: str):
    _, cases = load_cases(suite, split)
    for case in cases:
        if case.task.id == task:
            return case
    raise ValueError('Task not found in the selected split.')


@app.command()
@guard
def verify(suite: Path, task: str, answer: Path, split: Split = 'validation'):
    """Score one answer against the local key; never run generated code."""
    emit(score_case(_require_case(suite, split, task), Answer.model_validate_json(read_bytes(answer))))


@app.command()
@guard
def reconstruct(suite: Path, task: str, slot: str, source: Path, split: Split = 'validation'):
    """Compare a restricted uint32_t expression against native reference outputs."""
    emit(compare_reconstruction(_require_case(suite, split, task),
                                read_bytes(source, 4096).decode('utf-8'), slot))


@app.command()
@guard
def evaluate(
    suite: Path, output: Path, split: Split = 'validation',
    mode: Annotated[list[str] | None, typer.Option()] = None,
    model: bool = False, repair: bool = False,
    task: Annotated[list[str] | None, typer.Option()] = None,
    limit: Annotated[int | None, typer.Option(min=1)] = None,
):
    """Evaluate identical frozen cases in requested views; model prefers loopback only."""
    from .bridge_runner import MODES, run_bridge

    if output.exists():
        raise FileExistsError(output)
    manifest, cases = load_cases(suite, split)
    if task:
        selected = set(task)
        cases = [case for case in cases if case.task.id in selected]
        if {case.task.id for case in cases} != selected:
            raise ValueError('At least one selected task is not in this split.')
    if limit is not None:
        cases = cases[:limit]
    report = asyncio.run(run_bridge(cases, model_config() if model else None,
                                    modes=mode or MODES, repair=repair))
    write_new_json(output, {'suite_challenge': manifest['challenge'], 'split': split,
                            'tasks': [case.task.id for case in cases], 'evaluation': report})


@app.command()
@guard
def vulkan(
    suite: Path, output: Path, task: Annotated[list[str], typer.Option()],
    model: Annotated[list[str] | None, typer.Option()] = None,
    mode: Annotated[list[str] | None, typer.Option()] = None,
    split: Split = 'validation', repair: bool = False, assets: Path = Path('data'),
    v7_adapter: Path | None = None,
):
    """Run on local Radeon Vulkan, or skip model startup for verifier-only modes."""
    from .bridge_vulkan import ADAPTERS, run_vulkan

    run_vulkan(suite, output, model or list(ADAPTERS), task, assets=assets, split=split,
               modes=mode or ['combined'], repair=repair, v7_adapter=v7_adapter)


@app.command()
@guard
def report(evaluation: Path):
    """Print concise report metadata and baseline metrics, not predictions or answer keys."""
    data = json.loads(read_bytes(evaluation))
    result = data['evaluation']
    emit({'suite_challenge': data['suite_challenge'], 'split': data['split'],
          'task_count': len(data['tasks']), 'model': result['model'], 'budget': result['budget'],
          'modes': {name: {k: v for k, v in scores.items() if k != 'details'}
                    for name, scores in result['modes'].items()}})


@app.command()
@guard
def package(suite: Path, output: Path, profile: Literal['pilot', 'full'] = 'pilot',
            template: Path = Path('training/veyra_branch_colab.ipynb'), context: int = 4096):
    """Prepare a pinned notebook and train/validation inputs without uploads or training."""
    emit(prepare_training(suite, template, output, profile, context))


@app.command('package-compiled')
@guard
def package_compiled(suite: Path, output: Path,
                     template: Path = Path('training/veyra_branch_colab.ipynb')):
    """Prepare the compiled SFT pilot and its separate local checkpoint gate."""
    from .bridge_package import prepare_compiled_training

    emit(prepare_compiled_training(suite, template, output))


@app.command('selective-examples')
@guard
def selective_examples(benchmark: Path, output: Path, exclude_suite: list[Path] | None = None):
    """Build new native-checked train/validation families with selective abstentions."""
    from .bridge_selective import export_selective

    emit(export_selective(benchmark, output, exclude=exclude_suite or ()))


@app.command('api-stub-examples')
@guard
def api_stub_examples(benchmark: Path, output: Path, exclude_suite: list[Path] | None = None):
    """Build benign compiled API wrappers and exact mixed-remainder SFT requests."""
    from .bridge_api_stubs import export_api_stubs

    emit(export_api_stubs(benchmark, output, exclude=exclude_suite or ()))


@app.command('package-selective')
@guard
def package_selective(suite: Path, benchmark: Path, output: Path,
                      template: Path = Path('training/veyra_branch_colab.ipynb')):
    """Pin selective-abstention SFT inputs and the unchanged local checkpoint gate."""
    from .bridge_package import prepare_selective_training

    emit(prepare_selective_training(suite, benchmark, template, output))


@app.command('package-api-stubs')
@guard
def package_api_stubs(suite: Path, benchmark: Path, output: Path,
                      template: Path = Path('training/veyra_branch_colab.ipynb')):
    """Pin the exact reduced API-stub training messages and keep the checkpoint gate local."""
    from .bridge_package import prepare_api_stub_training

    emit(prepare_api_stub_training(suite, benchmark, template, output))


@app.command('check-checkpoint')
@guard
def check_checkpoint_report(suite: Path, package: Path, evaluation: Path,
                            adapter: Path | None = None):
    """Rescore a saved Vulkan checkpoint evaluation against the pinned local gate."""
    from .bridge_checkpoint import GATE_FILE, check_checkpoint

    manifest = validate_training(package)
    if 'checkpoint_gate_sha256' not in manifest:
        raise ValueError('Expected a package with a pinned local checkpoint gate.')
    plan = json.loads(read_bytes(package / GATE_FILE))
    result = check_checkpoint(suite, plan, evaluation, adapter)
    emit(result)
    if not result['pass']:
        raise typer.Exit(1)


@app.command('check-package')
@guard
def check_package(output: Path):
    """Verify the notebook pin and contents of a prepared local input ZIP."""
    emit(validate_training(output))


if __name__ == '__main__':
    app()
