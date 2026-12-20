# Veyra

**Beyond decompilation. Towards program understanding.**

Veyra is [Axioryx’s flagship research project](https://axioryx.github.io/veyra/) for semantic program understanding and evidence-grounded malware behaviour reconstruction. The goal is a specialised, open-weight model that runs locally. The initial research focuses on unfamiliar Windows x86/x64 programs, cross-function behaviour and conclusions that can be checked independently.

**This repository contains a workbench, not trained Veyra weights.** It replays archived evidence, inspects authorised files without executing them, and captures analyst-reviewed investigations. The [behaviour prediction pilot](evaluation/BEHAVIOUR.md) uses compiled benign Windows programs to check whether predictions agree with withheld run observations. The [Veyra-Bench protocol](evaluation/PROTOCOL.md) describes the full research plan.

**Latest experiment:** The [v7 compiled pilot](evaluation/V7-PILOT.md) completed training, but neither checkpoint passed the mixed known/unknown checkpoint gate. Separately, a verifier fix raised exact paths from 6/8 to 8/8 in a two-program benign development check with the same checkpoints. That improvement came from the verifier, not the adapters.

**Synthetic benchmark:** [Full v6 solved 4/80 complete sequences](evaluation/PROTOCOL.md#v6-results-on-vulkan), up from zero for the pilot. Across all 400 synthetic tasks it scored 144, versus 112 for the pilot and 32 for untuned Qwen3.5-4B. It missed all 12 corrupted traces. The [training curriculum](evaluation/BRANCH.md#v6-curriculum) and [benchmark](evaluation/PROTOCOL.md#v6-transfer-benchmark) are reproducible; these scores do not measure malware comprehension.

## Install

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). From the repository root:

```text
uv sync --locked
uv run --locked veyra doctor
```

The CLI works on local files without provider keys or a model. Set `VEYRA_DB` or pass `--db` on commands that use SQLite. Default: `data/veyra.sqlite3` relative to the working directory.

## Replay an investigation

Run the following against the included synthetic fixtures in a fresh local database. Investigation ID `1` and evidence IDs `1`, `2` assume a fresh database and this import order; choose the IDs shown by your own report otherwise.

```text
uv run veyra init
uv run veyra providers status
uv run veyra collect evaluation/fixtures/intelligence.jsonl
uv run veyra enrich domain example.invalid
uv run veyra investigate domain example.invalid demo-case 2026-01-01T10:00:00Z
uv run veyra draft 1
uv run veyra reports show 1
uv run veyra review 1 corroborated --cite 1 --cite 2
uv run veyra reports show 1 --format json
uv run veyra dataset export data/reviewed.jsonl
uv run veyra dataset validate data/reviewed.jsonl
uv run veyra benchmark run evaluation/fixtures/temporal.jsonl
```

`draft` without `--model` records that an archive was replayed; it does not impersonate model inference. The optional local model draft cannot mark a case verified. Analyst review records a new conclusion and preserves the draft and the exact original scope. A source label records provenance, not proof that sources are independent. Use a distinct, stable campaign or case grouping key in the native archive. Two labels from one observation are not independent.

To import a saved [ThreatFox `get_iocs` response](https://threatfox.abuse.ch/api/), pass the time when it was actually available to your investigation:

```text
uv run veyra collect evaluation/fixtures/threatfox.json --format threatfox --available-at 2026-01-01T10:00:00Z
```

Only domain, IP (from `ip:port`, with the port discarded) and SHA-256 indicators are supported. Unsupported indicator types are skipped. The import treats ThreatFox data as private, since it does not infer redistribution rights. It does not fetch live data or require an Auth-Key. Native archives are JSONL with the fields shown in `evaluation/fixtures/intelligence.jsonl`. Timestamps must include a UTC offset. Record identity is `(source, source_ref)`; conflicting metadata fails the whole import instead of rewriting history.

## Optional local model and static analysis

Install Ollama from its official distribution if wanted and make a local model available explicitly. Set `OLLAMA_NO_CLOUD=1` in the Ollama daemon's environment to [disable cloud features](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features), then restart the daemon as needed. The default model is `qwen3:8b`; a compatible smaller local model is useful on limited RAM. Configuration names are in `.env.example` (copy them to your shell environment; the file is not sourced). Veyra only connects to an explicit loopback endpoint, does not pull models, and never sends model-generated tool requests. Run `uv run veyra draft ID --model` on a still-scoped case to use it. A compatible local server can use `VEYRA_BACKEND=openai` and its loopback `VEYRA_ENDPOINT`; do not point Veyra at a local relay to an external provider.

```text
uv run veyra analyze sample path/to/authorized/file --authorized
uv run veyra backup data/backup.sqlite3
```

Static analysis does not open network connections or execute the file. Imports are not runtime behaviour. Use an isolated workstation or VM for untrusted artifacts: parser bugs are possible. Add `--record` to persist static metadata by SHA-256 without keeping the file or its path; retrieve it with `veyra analyze show SHA256`. `veyra detect ID` emits an exact-hash YARA candidate only for a reviewed SHA-256 finding. The CLI does not claim engine validation or deploy rules.

## Analyse ordinary disassembly

Export a benign Windows x64 binary you control with `objdump -d -M intel --no-show-raw-insn program.exe > program.asm`. Veyra reads the resulting text, not the executable. Select an entry symbol (one signed integer in `ECX`), a direct target symbol, and concrete inputs:

```sh
uv run --locked veyra analyze disassembly program.asm report.json --entry choose_recording --target save_measurement --input 5 --input 19 --markdown report.md
```

A finding identifies a reachable direct call or tail jump, a verified return without reaching that target, or an unresolved path. The verifier can follow sign-flag jumps (`js` and `jns`) after a supported comparison or register self-test. It is not a general disassembler: stripped listings without the required symbols, indirect control flow, unmodeled instructions and unknown state cannot prove reachability. The report does not enter the target or observe runtime effects.

Optionally attach externally recorded effects with `--observations FILE.json`. The file contains `listing_sha256` (SHA-256 of the exact input listing bytes), `entry`, `target`, and `observations` (rows with `input` and `effect`, which is `observed` or `not_observed`). The report identifies these as supplied records; Veyra does not authenticate them. `--review evidence` gives a local model the verifier's stopping point and, for a completed path, the last conditional branch if there was one. A blocked path calls for `unknown` and only the blocker citation. The report retains the full static path evidence separately. `--review disassembly` supplies scoped disassembly instead for comparison. Neither mode sees the recorded effects or can modify the deterministic findings.

### Frozen disassembly benchmark

Use `veyra benchmark disassembly freeze SUITE.json FREEZE.json`, then `veyra benchmark disassembly run SUITE.json FREEZE.json SCORES.json`. Add `--review disassembly` or `--review evidence` for a matched local-model comparison. The scorer uses the suite's independent labels, not agreement with the verifier. It separates exact findings, exact citations, supported abstentions, and claims made despite unresolved evidence.

The private suite holds `version: 1` and a `families` array. Each family has `id`, `binary_sha256`, `entry`, `target`, `omitted_symbol`, an `intact` and `withheld` listing descriptor (`file` and `sha256`, files beside the suite), and two `cases`. Each case contains `input`, `intact`, and `withheld` labels; each label has a `finding` (`reaches_target`, `returns_without_target`, or `unknown`) and `citations` (hex addresses prefixed by `@`). Use a native trace to label the last conditional jump and terminal instruction, or just the call or jump blocked by the omitted body. Withholding an irrelevant helper does not require abstention. Keep suite data private and keep entire program families out of training.

### Cross-function comprehension

Can the model follow a value through nested calls, select the right helper and combine its return with a saved value? The [paired cross-function pilot](evaluation/PROTOCOL.md#cross-function-pilot) tests this on intact Windows x64 listings and with one helper omitted. Compare direct disassembly predictions with `--evidence-assist`, which sends one static path at a time instead of the listing and withholds the final entry return. Neither mode receives runtime observations.

On a [frozen 10-family holdout](evaluation/PROTOCOL.md#frozen-cross-function-holdout), untuned Qwen3.5-4B with isolated static evidence got all four fields right on **31/40 cases** and both views right on **14/20 input pairs**. Four cases exposed a verifier limitation and five more exposed model errors. This measures evidence interpretation, not a new trained checkpoint.

## Verify a branch path

[Export branch prompts](evaluation/BRANCH.md#reproduce) from the bundled benign fixtures, then run:

```sh
uv run --locked veyra benchmark branch report reports/branch-prompts.json reports/branch-report.json --markdown reports/branch-report.md
```

The default report runs offline without a model. It cites the callee return, caller jump, and terminal instruction for each supported input, or reports what evidence is missing. Reaching `write_report` in static analysis does not prove a file was written.

Add `--explain` to request a [checked explanation from a local model](evaluation/BRANCH.md#analyst-report). Model claims cannot change the deterministic findings. Keep private prompts, labels, and generated reports out of Git.

## Training and evaluation

[State tracking on Vulkan](evaluation/PROTOCOL.md#state-tracking-results-on-vulkan) compares
Qwen3.5-4B and three adapters. [Transitions v4](evaluation/BRANCH.md#register-transitions-v4)
got 64/70 register writes right given the starting values, but only 41/70 from single-input
listings. It solved 4/16 complete paths, up from 1/16 for v3. These four benign programs
informed the training design, so this is a diagnostic rather than a blind test.

Export only emits CC0 evidence from analyst-reviewed cases. It strips raw indicator values, source IDs, absolute timestamps, reviewer notes and model prose. It produces a JSONL `messages` column readable by Hugging Face Datasets, plus separate group and split metadata. Treat relative event timing as potentially sensitive. Inspect the file before sharing it. `veyra train validate DATASET --config configs/training.json` checks the plan and requires both splits to contain valid, disjoint groups. This does not start training; the single-case smoke fixture is deliberately too small to satisfy that gate.

The temporal benchmark uses independently labelled case windows. It scores a defensive rule against later endpoint corroboration, not the discovery or prediction of attack methods. Re-run it with `--format markdown` for a shareable scorecard. Do not use the synthetic fixture to make claims about a model or live defence performance.

The [Veyra-Bench pilot](evaluation/PROTOCOL.md#run-the-pilot) exports prompts for controlled program-understanding cases and scores submitted behaviour claims, citations and abstentions offline. These public exercises validate the scorer; they are not a blind benchmark or a corpus for training. Build and freeze an independently reviewed test set before fine-tuning.

The [behaviour prediction and revision pilot](evaluation/BEHAVIOUR.md) is a separate Veyra-Bench track. It measures predictions before the target run is revealed, then checks whether revisions agree with that run and cite it. It only runs bundled benign fixtures and does not expose execution to the model.

The [disassembly-only branch benchmark](evaluation/BRANCH.md) withholds every run. It measures whether a model can predict a write, compute the decisive comparison operand, and cite the instructions that justify its branch decision.

The [branch training workflow](evaluation/BRANCH.md#build-a-supervised-branch-corpus) supports Kaggle and Colab. The expanded bundle contains 504 training and 72 validation examples. The private cross-function holdout is not part of the bundle.

[Execution v3, Expanded v2 and Qwen vs static analysis](evaluation/BRANCH.md#execution-v3-on-vulkan): v3 correctly withheld unsupported claims on 8/8 missing-helper cases, but fully supported only 1/20 complete inputs. Static analysis alone solved 20/20 in this controlled subset; giving v3 static intermediate values yielded 18/20. These are not general malware-comprehension results.

## Layout and checks

- `src/veyra/`: archive normalization, SQLite state, loopback inference, static analysis, reporting, reviewed datasets and temporal scoring.
- `evaluation/fixtures/`: synthetic archives and labelled evaluation windows.
- `configs/`: an example training-plan configuration.
- `tests/`: contract and end-to-end tests with synthetic inputs and local HTTP fixtures.

```text
uv run --locked ruff check
uv run --locked pytest -q
uv build
```

No live provider queries, continuous monitoring, interactive detonation, arbitrary tools, build-to-train integration, campaign attribution, or managed cloud/GPU jobs are included. Reports and databases may still contain sensitive operator-supplied metadata. Keep them local and restrict access; retention and encryption are managed by the operator.
