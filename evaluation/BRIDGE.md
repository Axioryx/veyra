# Veyra bridge-v7: evidence and native reference behaviour

This is a separate, local experiment. It does not replace the earlier 15,000-row hybrid-v7 run. The public page reports v5/v6; the workspace additionally has a compiled-Windows v6 comparison and an earlier hybrid-v7 launch receipt. Neither implies the bridge-v7 package was uploaded or trained. Results on benign programs do not establish malware comprehension.

## Contract and evidence

`bridge_contract.py` is the version-1 JSON contract. A task supplies concrete signed inputs, architecture, compiler/optimisation metadata, named slots, disassembly and/or pseudocode, and typed evidence items. Slots may describe registers, memory, flags, decisions, callees and their returns, output buffers, API stubs and errors. Additional input details can describe concrete buffers or prestate. Evidence may identify an instruction, function excerpt, static finding, recorded fact or missing body. Inventory fields can name calls, cross-references, APIs, strings, types or constants. An answer contains one path per input, one typed claim per slot, and a citation list. `known` is a direct observation, `inferred` a deduction, `unknown` a null with a declared evidence gap. A null `first_error` in an answerable audit means the trace passed; it is not an abstention. Confidence is optional and is not calibrated or part of exact scoring.

Exact credit requires the reference value, evidence mode and gap and the full supporting citation set for every slot and input. Wrong helper selection or a wrong intermediate value fails even when the final outcome matches. Partial values, abstentions, citations and outcome-only success are independent measurements. For compiled fixtures, citation IDs identify visible function excerpts; synthetic fixtures use individual instructions. The verifier rejects invented or unscoped references even in ablations that leave the underlying key unchanged. Cases deliberately withhold relevant bodies without erasing independent prefix facts.

The native lab compiles only the six checked-in benign fixtures with MinGW-w64 GCC and retains the PE digests, source, assembly, build command and typed observations locally. Independent Python oracles check these observations. Recorded values, including API-stub sequences and arrays, are not sent to the model except for a disclosed recorded-result inversion control. The static workbench still never executes a supplied binary and stops at an unsupported instruction, operand, call or path. That stop is authoritative about what the workbench proved, not proof that the program does not run.

Optional reconstruction compares one unsigned 32-bit arithmetic or bitwise function against a numeric reference over the frozen inputs. The tool parses a small expression subset and emits fresh C inside a fixed harness; it never compiles or executes the submitted source text. The candidate has no calls, loops, pointers, file operations or network operations. Temporary directories, process timeouts and fixed-format output apply to this harness. Windows temporary directories are **not** a security sandbox. Arbitrary C, live malware, actual Windows API effects and crash-parity cases are not supported by this experiment. The sampled differential comparison is not a proof of functional equivalence.

## Build and replay in PowerShell

From the Axioryx checkout, use new directories so neither existing data nor reports are overwritten. MinGW-w64 `gcc.exe` and GNU `objdump.exe` must be on `PATH`; Python 3.12+ and `uv` are required.

```powershell
Set-Location labs/veyra
$Suite = 'data/bridge-v7-repro/frozen'
$Out = 'reports/bridge-v7-repro'
$Pilot = 'data/bridge-v7-repro/pilot'
$Full = 'data/bridge-v7-repro/full'
$LintFiles = @(Get-ChildItem src/veyra/bridge_*.py, tests/test_bridge_*.py | ForEach-Object FullName)
uv run --locked ruff check @LintFiles training/preflight_bridge.py
uv run --locked pytest -q tests/test_bridge_verify.py tests/test_bridge_runner.py tests/test_state_bench.py tests/test_cross_function_bench.py tests/test_curriculum.py
uv run --locked python -m veyra.bridge_cli audit "$Out/historical.json"
uv run --locked python -m veyra.bridge_cli freeze $Suite
uv run --locked python -m veyra.bridge_cli validate $Suite
uv run --locked python -m veyra.bridge_cli evaluate $Suite "$Out/offline.json"
uv run --locked python -m veyra.bridge_cli report "$Out/offline.json"
```

To verify a single saved answer, use the same frozen task and split:

```powershell
$Task = 'syn-dd68d1cfe40c'
$Eval = Get-Content "$Out/offline.json" -Raw | ConvertFrom-Json
$Row = $Eval.evaluation.modes.static.details | Where-Object id -eq $Task
$Answer = Join-Path (Get-Location) "$Out/static-answer.json"
[IO.File]::WriteAllText($Answer, ($Row.blind.answer | ConvertTo-Json -Depth 20), [Text.UTF8Encoding]::new($false))
uv run --locked python -m veyra.bridge_cli verify $Suite $Task $Answer --split validation
```

`reconstruct $Suite TASK SLOT FILE.c --split validation` accepts only `uint32_t reconstruct(uint32_t x) { return EXPRESSION; }`, with unsigned arithmetic, bitwise operators and constant shift counts. Run it on a known integer slot, not a trace buffer or withheld value.

## Matched local measurements

`vulkan` launches the installed local server serially, verifies AMD Vulkan and all 33 layers offloaded, and exits the server after each model. All aliases use the same Qwen GGUF, context 4,096, output cap 768, seed 42, temperature zero, reasoning off and one slot. Prompt batch and microbatch are limited to 128 and 64 to reduce Radeon dispatch size. For an existing local server, `evaluate --model` reads the standard `VEYRA_*` variables; use `--no-context-shift` for llama.cpp. No remote endpoints or model downloads are used. Time per attempted task and backend-reported tokens are retained. The Vulkan launcher additionally records Windows peak process working set, which does not include all shared GPU allocations.

```powershell
uv run --locked python -m veyra.bridge_cli vulkan $Suite "$Out/matched" --task syn-a9ef7f385c43 --task window-filter.audit-corrupt
uv run --locked python -m veyra.bridge_cli vulkan $Suite "$Out/ablation" --model qwen35-4b --task syn-dd68d1cfe40c --mode raw --mode cards --mode combined --mode intermediate --mode pseudocode --repair
uv run --locked python -m veyra.bridge_cli vulkan $Suite "$Out/missing-ablation" --model qwen35-4b --task stub-ledger.missing-first --mode missing
uv run --locked python -m veyra.bridge_cli report "$Out/matched/qwen35-4b.json"
```

Supported aliases: `qwen35-4b`, `veyra-v5`, `veyra-v6-pilot`, `veyra-v6-full`, and `veyra-v7 --v7-adapter PATH` when a matching local GGUF exists. Smoke cases are validation examples, not blind model evidence. Modes can be `raw`, `pseudocode`, `cards`, `combined`, `intermediate`, `missing`, `static`, or `rules`. Use an explicitly withheld task for `missing`. Absent pseudocode or adapter is reported as not run. Unavailable outputs do not count as exact; tool limits and incomplete responses are reported separately. Raw, cards and intermediate ablations may expose different supporting citation IDs; assess partial values separately from exact grounded claims.

Task-shaped decoding bounds the number of paths and claims in each response and rejects reordered, duplicate or missing inputs and slots, even if the server ignores its schema. Wide tasks are split into contiguous input batches, or slot batches for an unusually wide single path. The output budget and timeout apply per request. An incomplete batch is not retried and cannot earn an exact task score; earlier complete batches remain available for partial scoring. Reports include the decoding protocol and per-request statuses. Split runs test isolated batches, not shared-context reasoning across all inputs, so report them separately from earlier unsplit outputs.

Evidence-first decoding has the model choose the evidence mode before the value, restricts citations to visible IDs, and requires support for resolved claims. A directly recorded observation must cite a record; a computed value remains inferred. An unknown is JSON `null`, not a string; when a body is withheld, an unknown must name a listed gap and cite the visible dependency. A resolved `null`, such as a clean audit with no mismatch, stays distinct from abstention. The prompt asks the model to preserve prefix values and abstain only on affected slots. These rules constrain encoding and evidence scope, not whether a citation proves a value or which slots depend on the gap. The native oracle still scores both independently. If a backend returns a correctly shaped answer that violates grounding rules, the report records `grounding_error` and scores what was actually submitted; it does not silently fix it.

With `--repair`, one blind pass may be followed by at most one revision of each affected batch. The revision sees only public citation, gap and static contradiction or omission diagnostics, not native reference answers or score mismatches. The evaluator independently reports both passes and gained/lost exact cases. Format failures have no valid answer to revise. Do not combine repair and blind rates.

`--mode assisted-missing` is opt-in and reported separately from blind `missing` and repair. For supported benign x64 caller layouts, the workbench replays visible assembly and preserves proven call arguments, earlier returns and complete early exits. It stops at a missing body or unsupported instruction. The bundled stub ledger declares a six-DWORD writable output; replay permits bounded stores through its opaque RDX pointer, but does not read that memory, execute the program, or infer downstream values. The model receives only the remaining slots and the public proof for those inputs. Fully resolved inputs skip inference; the model cannot replace a proven slot. Reports score `verifier_prefix` and `model_remainder` separately against the original key, including unanswered requests. Neither partition is measured as a blind model score.

```powershell
$Adapter = 'data/v7/kaggle-completed/veyra_hybrid_v7-f32.gguf'
uv run --locked python -m veyra.bridge_cli vulkan $Suite "$Out/assisted-missing" --mode assisted-missing --model veyra-v7 --v7-adapter $Adapter --task stub-ledger.missing-first --task stub-ledger.missing-middle
uv run --locked python -m veyra.bridge_cli report "$Out/assisted-missing/veyra-v7.json"
```

`--mode contract-missing` adds an explicit assumption **only for the bundled benign stub ledger**: the hidden stub returns normally under the Windows x64 ABI and does not modify caller memory. Replay invalidates volatile registers and flags; it can use an independently known saved value after the call, but stops at a branch whose condition is unknown. For unknown claims on a path with an identified gap, decoding requires the visible call-site citation exactly once. The model still selects the evidence mode and value of each remaining slot; the runner does not fill them in. This mode scores against the unchanged frozen keys and reports the assumption, certified facts, and model remainder separately. Its results are not comparable to blind model performance without noting the added ABI premise and citation constraint.

```powershell
uv run --locked python -m veyra.bridge_cli vulkan $Suite "$Out/contract-missing" --mode contract-missing --model veyra-v7 --v7-adapter $Adapter --task stub-ledger.missing-first --task stub-ledger.missing-middle
uv run --locked python -m veyra.bridge_cli report "$Out/contract-missing/veyra-v7.json"
```

`--mode mixed-remainder` keeps the same continuation assumption and gap-citation constraint, but reserves selected proven values for the model to compute. A path reaching the gap must have both a reserved proven slot and an unproved slot. The first-helper view reserves `open_key`, the middle-helper view reserves `close_result`, and the final-helper view reserves `take_result` and any proved `result`. The reserved values and the probe labels are not sent to the model. Complete early exits remain verifier-only. The report breaks out the known probes (`mixed_probe`) and all model-submitted claims (`model_remainder`), so blanket abstention cannot pass the mixed check. This is an assisted development test, not a blind or held-out result.

```powershell
uv run --locked python -m veyra.bridge_cli vulkan $Suite "$Out/mixed-remainder" --mode mixed-remainder --model veyra-v7 --v7-adapter $Adapter --task stub-ledger.missing-first --task stub-ledger.missing-middle --task stub-ledger.missing-final
uv run --locked python -m veyra.bridge_cli report "$Out/mixed-remainder/veyra-v7.json"
```

`mixed-examples OUTPUT` writes a separate development-only JSONL catalog and SHA-256 manifest. Three authored synthetic families demonstrate a known signed-shift argument before a missing call, an independent bit-mask result after one, and a signed guard that can make a final result independent of a missing return. Each known label has explicit supporting evidence. Unknowns require distinct native-checked counterfactual values; the x86 harness checks arithmetic and the signed guard, not real hidden calls. The counterfactual records are provenance, not model prompt content.

`--mode mixed-examples` adds one fixed example per omission position to the matched mixed-remainder prompt. The task evidence, requested slots, decoding limits and native keys are unchanged. The examples have different program families from the evaluation tasks, with overlap checks run before inference. The report binds the catalog hash and selected example IDs. This measures in-context assistance with existing weights, not training or a blind holdout.

```powershell
uv run --locked python -m veyra.bridge_cli mixed-examples 'data/bridge-v7/mixed-examples'
uv run --locked python -m veyra.bridge_cli vulkan $Suite "$Out/mixed-examples" --mode mixed-examples --model veyra-v7 --v7-adapter $Adapter --task stub-ledger.missing-first --task stub-ledger.missing-middle --task stub-ledger.missing-final
uv run --locked python -m veyra.bridge_cli report "$Out/mixed-examples/veyra-v7.json"
```

`expanded-mixed-examples OUTPUT` writes the larger catalog to a separate directory: three families per omission position, 24 inputs per family, and five counterfactual hidden returns per input. It adds signed boundaries, wraparound, a known value computed after an unknown-dependent operation, and both sides of signed guards. `--mode expanded-mixed-examples` keeps the original worked example and appends one fixed contrast from a different development family. The local comparison uses the same scored slots and decoding settings; only the demonstration text changes. The catalog is not merged into any training package.

```powershell
uv run --locked python -m veyra.bridge_cli expanded-mixed-examples 'data/bridge-v7/expanded-mixed-examples'
uv run --locked python -m veyra.bridge_cli vulkan $Suite "$Out/expanded-mixed-examples" --mode expanded-mixed-examples --model veyra-v7 --v7-adapter $Adapter --task stub-ledger.missing-first --task stub-ledger.missing-middle --task stub-ledger.missing-final
uv run --locked python -m veyra.bridge_cli report "$Out/expanded-mixed-examples/veyra-v7.json"
```

`compiled-mixed-examples OUTPUT` builds three independent benign Windows x64 PE families. Each uses three actual versions of the hidden helper. The build checks native observations against a separate Python oracle and requires identical visible disassembly across the three versions. It retains source, PE, objdump output and native observations under `artifacts/`; `examples.jsonl` contains the omission views and local reference claims. The source and full disassembly reveal the hidden implementation and are not inputs to the model.

`--mode compiled-mixed-examples` uses one compact, cited PE example per omission position instead of the synthetic example. It checks family and normalized task/instruction overlap with the requested development cases and reports the selected example IDs and prompt hashes. The matched stub-ledger probe and output constraints are unchanged. No holdout or training package is modified.

```powershell
uv run --locked python -m veyra.bridge_cli compiled-mixed-examples 'data/bridge-v7/compiled-mixed-examples'
uv run --locked python -m veyra.bridge_cli vulkan $Suite "$Out/compiled-mixed-examples" --mode compiled-mixed-examples --model veyra-v7 --v7-adapter $Adapter --task stub-ledger.missing-first --task stub-ledger.missing-middle --task stub-ledger.missing-final
uv run --locked python -m veyra.bridge_cli report "$Out/compiled-mixed-examples/veyra-v7.json"
```

## Freeze, packages and gates

The freeze binds every prompt, answer key and associated native artifact with SHA-256. `train`, `validation`, and `holdout` are split by family, not by compiler flag, input or task view. The validator rejects cross-split families, binary hashes, exact normalised source/instruction/task duplicates and near-duplicates using Jaccard on five-token shingles (0.92 threshold). Shared driver scaffolding is not counted as a duplicate program. Paired input permutations and audit variants are intentional within-family controls. The small holdout is self-authored, not independently reviewed or proven absent from any pretraining corpus. Keep keys and freeze folders local; record the challenge digest outside the working directory before blind trials. Validation can guide iteration; the holdout cannot.

```powershell
uv run --locked python -m veyra.bridge_cli package $Suite $Pilot --profile pilot
uv run --locked python -m veyra.bridge_cli package $Suite $Full --profile full
uv run --locked python -m veyra.bridge_cli check-package $Pilot
uv run --locked python -m veyra.bridge_cli check-package $Full
$Tok = 'data/v6/kaggle/full/veyra_branch_adapter_20261215T102108464384Z.zip'
uv run --offline --no-project --python 3.14 --with transformers==4.57.6 --with jinja2 python training/preflight_bridge.py $Pilot $Tok
uv run --offline --no-project --python 3.14 --with transformers==4.57.6 --with jinja2 python training/preflight_bridge.py $Full $Tok
```

Each output is a pinned notebook and a ZIP containing only train/validation messages and a corpus manifest. The pilot selects one training family per track; the full package uses all training families, dropping at most three final rows to align four microbatches per update. Both are small smoke experiments, not adequate to establish useful specialization. The package uses the existing pinned Qwen3.5-4B NF4 QLoRA workflow: rank 16, alpha 32, FP32 on one T4, one example per microbatch, four per update, two epochs, 4,096 tokens without truncation, checkpoint every 10 steps. The offline preflight checks token lengths, not CUDA memory. **Estimate:** the smoke runs may fit in 10–30 minutes including setup, depending on Kaggle queue and the GPU software image. A T4's ~15 GiB is the constraint, not a measured peak for this notebook. Verify a maximum-length forward and backward pass before treating the configuration as proven.

Select checkpoints by exact cited paths on held-out development families, separately reporting unsupported claims, preserved prefix, corrupt-trace rejection and repair. Reject a checkpoint for regression in absence of a clear prespecified trade-off, even if validation loss drops. On a sealed larger blind set, require consistent gains over both the best matched adapter and static/verifier-only on the intersection they can score; report how often model predictions are useful when the static verifier abstains. Do not accept a model that simply agrees with an incorrect verifier replay or guesses when evidence is genuinely missing.

### Compiled SFT pilot and promotion gate

`package-compiled` builds a separate pilot with all 36 compiled omission examples, 72 synthetic mixed examples sampled evenly across nine families, and 56 frozen training rows. Its cloud validation has 29 rows. The entire `stub-ledger` family is excluded from both ZIP splits. The ZIP contains only the two message splits and manifest; keep `checkpoint-gate.json`, the frozen suite, keys, reports, source and PE artifacts local. The notebook emits two retained checkpoints, at updates 41 and 82. Validation loss is diagnostic and does not select the promoted checkpoint.

```powershell
$Package = 'data/bridge-v7/compiled-pilot'
uv run --locked python -m veyra.bridge_cli package-compiled $Suite $Package
uv run --locked python -m veyra.bridge_cli check-package $Package
uv run --offline --no-project --python 3.14 --with transformers==4.57.6 --with jinja2 python training/preflight_bridge.py $Package $Tok
```

For each retained checkpoint, convert its PEFT adapter to a distinct local GGUF using the pinned Qwen base config. With `$Candidate` set to that GGUF and `$Run` to a fresh reports directory:

```powershell
uv run --locked python -m veyra.bridge_cli vulkan $Suite $Run --mode mixed-remainder --model veyra-v7 --v7-adapter $Candidate --task stub-ledger.missing-first --task stub-ledger.missing-middle --task stub-ledger.missing-final
uv run --locked python -m veyra.bridge_cli check-checkpoint $Suite $Package "$Run/veyra-v7.json" --adapter $Candidate
```

The checker re-scores saved answers against local keys and verifies the frozen suite, candidate GGUF digest, Vulkan mode and decoding settings. It excludes verifier-only early exits from the mixed score. Promotion requires **at least 12/16 exact knowable claims, 60/62 exact unknown claims, 7/14 exact mixed paths, one exact mixed path per omission position, and 95% model citation precision**. It also rejects incomplete or ungrounded requests and any changed verifier-owned claim. If both checkpoints pass, prefer the one with more exact mixed paths, then more exact knowable claims, then more exact unknown claims; if neither passes, promote neither. This is a development gate, not a blind or generalization claim.

Rejection sampling and preference pairs should only use verified labels from development families, retaining correct prefix and citations rather than selecting for prose. Before DPO or RL: independently review labels and evidence sufficiency; measure validator agreement and reward false positives on deliberately wrong traces, invented citations, equivalent implementations, omissions and reordered inputs; verify no hidden-key feedback or family leakage; freeze a separate benchmark and keep verifier-only baselines. Arbitrary candidate execution requires a separately validated isolation environment. No preference optimisation or RL has been run.
