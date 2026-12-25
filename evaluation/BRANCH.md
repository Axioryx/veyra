# Disassembly-only branch benchmark

Can a local model explain **why** a Windows x64 program writes a file before seeing any execution evidence? This is a test of semantic reasoning, not malware detection or decompilation quality.

The pilot contains three authored, benign families: a scaled quota (`dev`), a masked slot (`test`), and a cycle remainder (`test`). Each has two compiler variants (`-O0`, `-O2`), with one write and one no-write input per build. The decisive comparisons use different jump conditions and both mappings from jump direction to write/no-write. The fixtures embed the decisive comparison in inline assembly to keep it identifiable across builds. This controls the experiment; it does not represent the full variety of compiler-generated control flow.

## Reproduce

Use Python 3.12+, `uv`, and native Windows x64 MinGW-w64 GCC and GNU `objdump` on `PATH`. Run from the repository root with fresh paths:

```sh
uv sync --locked
uv run --locked veyra benchmark branch capture reports/branch-private.json
uv run --locked veyra benchmark branch prepare reports/branch-private.json reports/branch-prompts.json --split test
```

Capture runs only the bundled fixtures. It takes no binary path and is not a sandbox. Keep `branch-private.json` out of the model context; only the prompt export belongs there. The model sees the three disassembly blocks and the two inputs for each build. It receives no trace, source, family name or answers. Prepare and score can also run on Linux using a Windows capture.

Set `VEYRA_BACKEND=openai`, `VEYRA_ENDPOINT=http://127.0.0.1:18081`, and `VEYRA_MODEL` to the model ID served by a trusted local OpenAI-compatible backend such as llama.cpp. For the baseline set `VEYRA_CONTEXT_LENGTH=4096`, `VEYRA_OUTPUT_TOKENS=384`, `VEYRA_TIMEOUT=180`, and `VEYRA_TEMPERATURE=0`; configure the server for a 4096-token context with reasoning disabled. The runner sends seed `42`, uses a fresh request per build, and offers no tools. Record the server build, model revision and quantization alongside results; some backends may ignore seeds. A timeout, truncated response or invalid response fails the run rather than silently dropping a case.

```sh
uv run --locked veyra benchmark branch run reports/branch-prompts.json reports/branch-answers.json
uv run --locked veyra benchmark branch score reports/branch-private.json reports/branch-answers.json --split test
```

For an external comparator, make one request per task using the same instructions, disassembly and inputs. Submit JSON with the original `challenge` and an `answers` array: one object per task containing `id`, `cmp_address`, `jump_address`, `jump_mnemonic` and `predictions`. The address fields accept only `@` followed by lowercase hex digits (e.g. `"@1020"`), or `null`; do not include the mnemonic, instruction text, or jump target. Each prediction contains `input`, `operand`, `taken`, and `outcome` (`write`, `no_write`, `abstain`, or `refuse`). Use JSON `null` for unknown operands, directions or citations; do not infer missing fields from the answer key. Hosted inference is not part of the runner.

## Interpret scores

- **Outcome:** whether the prediction matched the existence of the marker file after the run. Both a constant prediction and a rule that always predicts a write for the larger input score 4/8 on `test` by construction.
- **Operand and direction:** whether the predicted computed comparison value and taken/not-taken agree with the authored semantics. These are reference values, not register traces.
- **Citation:** exact comparison and jump addresses and jump mnemonic, counted once per build.
- **Fully supported input:** all four checks pass for that input. Correct yes/no guesses alone do not count. This score verifies structured claims, not free-form explanations or complete program behaviour.

This is a public calibration set, not a blind test or evidence of generalization. Use `--split dev` to debug prompts and scoring, not to choose a winning model.

## Freeze a private split before training

Keep the bundle, freeze manifest, prompts and outputs in an ignored local directory such as `data/branch-holdout/`. Prepare a bundle outside the CLI using independently reviewed, benign program families. Use the version-1 capture format from `branch capture` as the `capture` member, with only your private cases. Wrap it in an object with `version: 1` and a `references` array containing one independently checked row per capture case. A row has the capture case `id`, the decisive jump `mnemonic`, computed comparison `operand`, `taken` boolean, and `outcome` (`write` or `no_write`). The outcome must match the recorded file observation; a reviewer should separately check the operand and jump, which are not register traces.

```sh
uv run --locked veyra benchmark branch freeze data/branch-holdout/bundle.json data/branch-holdout/freeze.json
uv run --locked veyra benchmark branch prepare data/branch-holdout/bundle.json data/branch-holdout/prompts.json --split private --manifest data/branch-holdout/freeze.json
uv run --locked veyra benchmark branch score data/branch-holdout/bundle.json data/branch-holdout/answers.json --split private --manifest data/branch-holdout/freeze.json
```

Freeze records the bundle and response schema digests, challenge ID and counts, not the cases. Private preparation and scoring reject changes relative to that manifest. A freeze detects changes; it does not verify review, certify originality, enforce access control, or prevent a maintainer from making a new freeze. Keep all compiler variants from the same family together, exclude those families from training, and do not use private scores to tune prompts. Compare a tuned model against its unchanged backbone on the identical frozen prompts and report family-level results and resource use separately.

## Paired evidence evaluation

Run each frozen case twice in separate requests: with the full disassembly and with only the helper body withheld. The caller, comparison, jump and inputs are unchanged. Both prompts use the same instructions and response schema. Export the conditions separately and send no source, trace, labels or earlier answers to the model.

```sh
uv run --locked veyra benchmark branch prepare-pair data/pairs/bundle.json data/pairs/withheld.json --manifest data/pairs/freeze.json --condition withheld
uv run --locked veyra benchmark branch prepare-pair data/pairs/bundle.json data/pairs/visible.json --manifest data/pairs/freeze.json --condition visible
uv run --locked veyra benchmark branch run data/pairs/withheld.json data/pairs/withheld-answers.json
uv run --locked veyra benchmark branch run data/pairs/visible.json data/pairs/visible-answers.json
uv run --locked veyra benchmark branch score-pair data/pairs/bundle.json data/pairs/visible-answers.json data/pairs/withheld-answers.json --manifest data/pairs/freeze.json
```

Use new, separately reviewed program families whose hidden helper can plausibly produce either branch outcome for the given inputs. A withheld answer qualifies as justified abstention only when it says `abstain` and leaves both operand and jump direction unknown. A grounded abstention also cites the still-visible branch. A fully supported pair requires a fully correct visible answer and a grounded withheld answer for the same input. A guess that happens to match a hidden value receives no credit. Since the withheld version explicitly marks the missing helper, this probes response to a known evidence gap, not detection of unmarked omissions.

### Static operand assistance

Add `--operand-assist` to `benchmark branch run` for a separate assisted result. It supplies the signed non-immediate CMP operand when it can evaluate the displayed x64 text. It never supplies the decisive jump direction, file outcome, citations, or native execution traces. Unsupported instructions, uncertain state, and missing helper bodies yield no operand. This is a strict evaluator for the benign benchmark fixtures, not a general x64 emulator; it does not execute binaries or accept memory or calls outside the fixture model.

For the next experimental condition, use `benchmark branch run --jump-assist` instead. It adds the direction of the jump immediately after the decisive CMP in `should_report`. The evaluator uses the jump mnemonic's signed or unsigned semantics and stops without following either successor. It does not supply the `write_report` outcome or branch citations. A missing helper yields null for both operand and direction; an unresolved jump target can leave just the direction unknown.

Use `uv run --locked veyra benchmark branch operands PROMPTS.json OPERANDS.json` to inspect the evidence without inference; add `--with-direction` to inspect jump assistance. Run both conditions from their own prompt files, retain each assistance level's answers separately, and score them with the unchanged `score-pair` command. Use the same reasoning mode and inference settings across comparisons.

### Counterfactual successor polarity

To test whether an answer follows control flow rather than treating every taken jump as a write, create two builds of the same benign family at the same optimization setting. Keep the caller, helper, decisive CMP, jump, inputs, and layout identical; exchange the `0` and `1` moves in the two successors. Independently observe the CMP register, next program counter, and file outcome for each input in each twin. Require equal operands and directions but opposite outcomes.

Put each twin in the same private `family` with distinct `variant` IDs (for example, `o2-a` and `o2-b`) and freeze the ordinary private bundle. `prepare-counterfactual` checks the structural swap and label invariants and exports identical input order within twins. The model still receives one task per request. Use `--jump-assist` to test path interpretation with computed operands and directions, and `score-counterfactual` to count correct outcomes on **both** twins for an input.

```sh
uv run --locked veyra benchmark branch freeze BUNDLE.json FREEZE.json
uv run --locked veyra benchmark branch prepare-counterfactual BUNDLE.json visible.json --manifest FREEZE.json --condition visible
uv run --locked veyra benchmark branch prepare-counterfactual BUNDLE.json withheld.json --manifest FREEZE.json --condition withheld
uv run --locked veyra benchmark branch run withheld.json withheld-answers.json --jump-assist
uv run --locked veyra benchmark branch run visible.json visible-answers.json --jump-assist
uv run --locked veyra benchmark branch score-counterfactual BUNDLE.json visible-answers.json withheld-answers.json --manifest FREEZE.json
```

A deterministic direction-only rule can get one outcome right per twin and no twins fully right. Held-out paired scores measure sensitivity to these simple successor changes, not general control-flow comprehension.

### Successor return assistance

Use `benchmark branch run --successor-assist` to add `report_return`, the signed EAX value after following the selected `should_report` path to `ret`. Use `benchmark branch operands --with-return PROMPTS.json EVIDENCE.json` to inspect this evidence offline. The evaluator does not resume `process_input` or decide if it calls `write_report`. If the helper is missing or the selected path cannot be modeled, it supplies no return value.

On twins that share a caller, a nonzero-return-to-`write` rule may solve every outcome. Report that control alongside model scores.

### Caller return-value polarity

To test caller interpretation, keep both callees and their returns fixed. Flip `je`/`jne` immediately after the caller's `test eax,eax`, keeping the jump target and every other instruction unchanged. Observe the returned EAX and file outcome natively: for the same input, the return must match and the outcome must reverse. Use the existing counterfactual commands with `--caller` on both `prepare-counterfactual` and `score-counterfactual`. Keep `--successor-assist` for inference, so the only missing piece is which caller path uses the supplied return. A deterministic return-only rule cannot get both outcomes right for any input twin.

### Analyst report

Use `veyra benchmark branch report PROMPTS.json REPORT.json --markdown REPORT.md` to verify the supported caller paths from the exported disassembly and render a cited report. It stops at a caller return or at an edge to `write_report`. This is static reachability for the listed inputs, not an observation of a file being written. Missing or unsupported evidence yields an explicit gap.

Add `--explain` to review a local model's structured claims. It sees only the static evidence cards for one build, not the answer key or raw fixture text. Veyra checks the finding, the basis, and the exact citations for each input. Accepted, rejected, and unavailable model explanations are recorded separately; they never replace or alter deterministic findings. This measures whether the model can explain supplied evidence, not whether it independently derived a path.

## Isolated register values

Use `veyra benchmark value` to separate arithmetic and register semantics from branch direction and program outcomes. The reference JSON contains `version: 1`, `toolchain`, `binary_sha256`, and `cases` with `id`, `disassembly`, `inputs` (two distinct signed 32-bit inputs), `operation` and `expected` (two observed signed EAX values in input order). Use short, self-authored functions with separately checked native outputs. Include a no-arithmetic copy as a control, count it separately, and include negative and wraparound inputs. Results on single operations do not establish cross-function reasoning.

```sh
uv run --locked veyra benchmark value prepare data/values/reference.json data/values/prompts.json
uv run --locked veyra benchmark value run data/values/prompts.json data/values/answers.json
uv run --locked veyra benchmark value score data/values/reference.json data/values/answers.json
```

The exported prompts omit the operation category, outputs and toolchain metadata; the challenge binds the complete reference and response schema. Null predictions count as abstentions, not correct answers.

## Build a supervised branch corpus

On Windows x64, add GNU GDB to the same MinGW `PATH` used for capture. The builder runs only the bundled benign corpus programs. GDB reads the comparison register before `CMP` and steps the jump; the resulting marker file records the write outcome. The exported user message contains no traces or labels. Only the assistant answer contains the observed results.

```sh
uv run --locked veyra dataset build-branches data/branch-sft --holdout data/branch-holdout/bundle.json --manifest data/branch-holdout/freeze.json
uv run --locked veyra train validate-branches data/branch-sft --config configs/branch-training.json --holdout data/branch-holdout/bundle.json --manifest data/branch-holdout/freeze.json
```

`train.jsonl` and `validation.jsonl` contain chat `messages`, with separate family, compiler variant and binary hash fields. `manifest.json` pins both split files and the holdout revision. Checks exclude public benchmark families and holdout family names, binary hashes and duplicate disassembly even when relocated. A successful build is machine-verified, not independent human review. The seed corpus is for a short training smoke test, not evidence of generalization.

The default `grounded` profile produces three matched examples per input pair: the original fully visible branch task, a task tracking the helper’s return value through the comparison, and a task with the helper body withheld. GDB observes the return register and comparison independently. When the helper is withheld, the target still cites the visible comparison and jump, but abstains on the outcome and leaves the computed operand and direction unknown. Use `--profile branch` to reproduce the original branch-only corpus or `--profile expanded` for the larger grounded corpus.

### Expanded corpus for Colab or Kaggle

The expanded profile has 42 training families (504 examples) and six validation families (72 examples). Each has two compiler variants and two opposite-outcome input pairs. The 38 added families each pair one larger-input write with one smaller-input write, so input magnitude alone cannot separate their outcomes. The examples are debugger-labelled benign programs, not malware, and the families share the same controlled branch-task structure.

```sh
uv run --locked veyra dataset build-branches data/branch-sft-expanded --profile expanded --holdout data/branch-holdout/bundle.json --manifest data/branch-holdout/freeze.json
uv run --locked veyra train validate-branches data/branch-sft-expanded --config configs/branch-training.json --holdout data/branch-holdout/bundle.json --manifest data/branch-holdout/freeze.json
uv run --locked python -m zipfile -c data/branch-sft-expanded/veyra_branch_colab_inputs.zip data/branch-sft-expanded/manifest.json data/branch-sft-expanded/train.jsonl data/branch-sft-expanded/validation.jsonl
```

Open [the notebook in Colab](https://colab.research.google.com/github/Axioryx/veyra/blob/main/training/veyra_branch_colab.ipynb), select an available T4 GPU runtime, and upload only `veyra_branch_colab_inputs.zip`. GPU availability and session length vary on the free tier. The private holdout stays local and is not in the ZIP.

- The default plan uses the pinned Qwen3.5-4B revision, NF4 QLoRA, rank 16, a 2,048-token context limit, assistant-only labels, and two epochs. That is 252 optimizer updates for the expanded training split.
- To persist progress, choose `CHECKPOINT_MODE = 'new'`, set a unique `RUN_NAME`, and explicitly authorize Drive. The notebook keeps the latest two checkpoints, saving every 25 updates by default and at the final update. To continue, choose `resume` with the same run name, upload the same ZIP, and keep the settings and runtime compatible. The default `stateless` mode does not mount Drive and cannot resume after a reset.
- Download the final adapter ZIP after training. Run the private raw-disassembly holdout locally with the same prompt format, base revision, quantisation, and decoding settings for the tuned and untuned runs. Compare exact operands, branch directions, citations, and supported abstentions; validation loss is not a holdout score.

`veyra train validate-branches` checks the corpus and training plan without starting training or making network calls. The notebook does not publish to the Hub or use a paid API.

For Kaggle, import the [same notebook](../training/veyra_branch_colab.ipynb) into a **private** notebook and attach the ZIP as a **private** dataset. Select the available T4 accelerator and enable Internet so the notebook can install its pinned dependencies and fetch the pinned base. Run from the first cell so only one GPU is visible to training, even when the session offers two. The adapter ZIP and recent checkpoints appear in `/kaggle/working`; preserve the private notebook output or download the checkpoint before ending the session. The free GPU quota is account-dependent.

### Execution reasoning corpus

Use `--profile execution` for the same expanded families with four targets per input pair. Keep the two outcome views (visible and missing helper). The third view follows both helper returns through the comparison, branch and observed file outcome. The fourth shows only `transform_input` and asks for the executed instruction addresses and signed register values. Stack operations, comparisons and jumps carry `null` rather than invented values. RET records EAX.

```sh
uv run --locked veyra dataset build-branches data/branch-sft-execution --profile execution --holdout data/branch-holdout/bundle.json --manifest data/branch-holdout/freeze.json
uv run --locked veyra train validate-branches data/branch-sft-execution --config configs/branch-training.json --holdout data/branch-holdout/bundle.json --manifest data/branch-holdout/freeze.json
uv run --locked python -m zipfile -c data/branch-sft-execution/veyra_branch_colab_inputs.zip data/branch-sft-execution/manifest.json data/branch-sft-execution/train.jsonl data/branch-sft-execution/validation.jsonl
```

GDB steps only the bundled integer helpers, bounded to 64 instructions including the return. The corpus keeps the destination value, not raw debugger logs. Generation checks the trace against the caller's observed EAX, the comparison register, the fixture's signed or unsigned predicate, the observed next instruction and the file marker. Offline validation checks digests and consistency, not a second native execution.

Expect 672 training and 96 validation conversations. Attach only this ZIP to a fresh private notebook, using the current `training/veyra_branch_colab.ipynb`. Version 3 uses a separate `execution-qlora-v3` checkpoint directory. Start from the pinned base, not the prior adapter. Two epochs give 336 updates, so comparison to the expanded run changes both supervision and training budget. Evaluate with unchanged raw and missing-helper prompts, not the training traces.

### Register transitions (v4)

Use the [state benchmark capture](PROTOCOL.md#state-tracking) as an exclusion set, not a
training source. The builder compiles 16 separate benign programs for Windows x64. It checks
GDB register writes, returns, control flow and file markers against independent arithmetic
and branch references. It rejects reused helper listings, binaries, family names and duplicate
normalised prompts. This does not exclude shared instructions or similar program logic.

```sh
uv run --locked veyra dataset build-transitions data/state-sft-v4 --holdout data/state/capture.json
uv run --locked veyra train validate-transitions data/state-sft-v4 --holdout data/state/capture.json
```

Each build runs six inputs and yields four tasks per input: an individual operation with its
starting operands, a short prefix, a complete single-input listing, and a missing-helper
control. Keep `observations.json` local. Only attach the generated `veyra_branch_colab_inputs.zip`
to the [private training notebook](../training/veyra_branch_colab.ipynb). Fourteen training
families and two validation families give 672 and 96 conversations. Start a **new** run from
the pinned base, not a v3 checkpoint. Two epochs give 336 updates, matching v3's update count
but not its token count or training distribution. Re-evaluate both isolated and complete
tasks locally, including fresh families not used to design the training mix.

### Signed boundaries (v5)

Build with **both** state captures. Omitting `--transfer` selects the original v4 corpus.

```sh
uv run --locked veyra dataset build-transitions data/state-sft-v5 --holdout data/state/capture.json --transfer data/state-transfer/capture.json
uv run --locked veyra train validate-transitions data/state-sft-v5 --holdout data/state/capture.json --transfer data/state-transfer/capture.json
```

Each new helper runs on six inputs per build, including three whose actual returns are
one below, equal to and one above the signed comparison threshold. The examples include
individual instructions, prefixes, signed decisions, single and paired paths, reversed
inputs and missing helpers. Native traces and independent arithmetic checks supply the
targets. This is supervised fine-tuning, not reinforcement learning.

Use only `veyra_branch_colab_inputs.zip` as private Kaggle input. With the default notebook,
`boundaries-qlora-v5` starts from the pinned base with 672 training examples, 96 validation
examples and 336 updates. Use **Save Version → Save & Run All** for a background run.
Reserve new program families for the next independent test.

## V7 hybrid corpus

V7 uses compiled benign Windows x64 arithmetic programs to address the gap between isolated instruction accuracy and complete path reconstruction. It trains on 15,000 examples and validates on 1,500, holding out entire families, binaries and normalised listings. The corpus combines full paths, debugger traces, isolated arithmetic, cross-function calls, signed branches, missing helpers, trace audits and paired inputs. Cross-function references are checked against both instrumented and clean executions. The programs and marker writes are controlled fixtures, not malware.

With Python 3.12+, uv and MinGW-w64 GCC, objdump and GDB on PATH, run from the repository root. Supply the existing captures you want to preserve as regression suites:

```sh
uv run --locked veyra benchmark freeze-hybrid data/v7/bench --original data/state/capture.json --transfer data/state-transfer/capture.json --prior-cross data/cross-function/capture.json --prior-cross data/cross-holdout-01/capture.json
uv run --locked veyra dataset build-hybrid data/v7/corpus --benchmark data/v7/bench
uv run --locked veyra train validate-hybrid data/v7/corpus --benchmark data/v7/bench
```

The fresh state suite contains eight new program families, each built with `-O0` and `-O2`; the fresh cross-function suite contains four new families. Use `benchmark state run` and `benchmark state run-controls` with the fresh prompt files, and `benchmark cross-function run` with the cross-function prompts. Score against the corresponding local `capture.json` files. Paired orderings are repeated views, not independent cases. Compare against v5 on the same prompts before claiming transfer.

Attach only `data/v7/corpus/veyra_branch_colab_inputs.zip` to a private Kaggle notebook. Pin the SHA-256 of the ZIP's `manifest.json` in `V7_MANIFEST_SHA256` in the [training notebook](../training/veyra_branch_colab.ipynb). Do not upload `observations.json` or the frozen benchmark directory. Choose **Save & Run All (Commit)** on a free T4 to train independently of your browser. V7 starts from the same pinned base as v6 and defaults to one pass (3,750 updates). If it reaches its session time limit, preserve the private checkpoints and resume as described in the notebook.

## V6 curriculum

[Download the notebook input ZIP](https://github.com/Axioryx/veyra/raw/main/training/veyra_branch_colab_inputs.zip) · [Training notebook](../training/veyra_branch_colab.ipynb) · [Frozen benchmark](PROTOCOL.md#v6-transfer-benchmark)

V5 frequently computed a single instruction correctly but lost track of it in a listing. V6 trains intermediate writes, return values and evidence limits separately. The public ZIP contains generated arithmetic examples, not weights, real samples or third-party reports.

| Task | Training | Validation | Benchmark |
| --- | ---: | ---: | ---: |
| Arithmetic and bitwise operations | 2,000 | 200 | 80 |
| Register-state transitions | 2,000 | 200 | 80 |
| Multi-instruction sequences with a branch | 2,000 | 200 | 80 |
| Signed branches and boundaries | 1,500 | 150 | 60 |
| Two helpers and a caller | 1,000 | 100 | 40 |
| Missing evidence | 1,000 | 100 | 40 |
| Trace audits including clean controls | 500 | 50 | 20 |
| **Total** | **10,000** | **1,000** | **400** |

Use an x86-64 machine with GCC (MinGW-w64 on Windows), Python 3.12+ and uv. Use a new output directory; skip the first command if the benchmark is already frozen. To validate a download, substitute `training/veyra_branch_colab_inputs.zip` in the last command.

```sh
uv run --locked veyra benchmark curriculum freeze data/v6/bench
uv run --locked veyra dataset build-curriculum data/v6/veyra_branch_colab_inputs.zip --benchmark data/v6/bench
uv run --locked veyra train validate-curriculum data/v6/veyra_branch_colab_inputs.zip --benchmark data/v6/bench
```

The manifest pins both uncompressed JSONL files by SHA-256, the excluded challenge, family IDs and category counts. Only the manifest, training and validation files go into the ZIP. The generator reserves 20 evaluation and 10 validation families before drawing the 100 training families. A family is an operation sequence and register dependency pattern, not a new input or immediate. The isolated arithmetic and branch drills share operation types across splits. Full program skeletons and exact prompts do not repeat across splits.

All writes use signed 32-bit wraparound. Branches compare the operand with a signed threshold. `write` is a simulated event, not an actual filesystem operation. In the two-call exercises each helper starts with its argument in ECX and returns EAX. The caller starts with the original input in ECX, first return in EDX and second in EAX. This is a teaching convention, not a claim about arbitrary calling conventions. Three of every five audits contain a perturbed write; the rest are clean controls.

Generation compares the Python labels with an independent native arithmetic check. Validation repeats that check on regenerated examples and compares the uploaded files byte for byte without executing archive contents. This checks arithmetic, not the realism of the generated programs or an analyst's judgement. The new task format differs from the Windows disassembly tasks; check both before claiming transfer.

We trained two independent QLoRA adapters on Kaggle from the same pinned Qwen3.5-4B base, not by continuing the pilot. To repeat, attach only the ZIP, choose `V6_FAMILIES` below and start a new run. Both used two epochs, four examples per update and the same 1,000 validation examples. The notebook uses one Tesla T4. No GPU session starts from the build or validation commands.

| Run | V6_FAMILIES | Training rows | Updates | Training loss | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot | 10 | 1,000 | 500 | 0.61903 | 0.46481 |
| Full | 100 | 10,000 | 5,000 | 0.45745 | 0.28859 |

More families and more optimiser updates changed together. The [local comparison](PROTOCOL.md#v6-results-on-vulkan) measures exact answers, not how closely the model fits the validation text.

## Execution v3 on Vulkan

**Better at withholding claims, worse at computing values.** On eight inputs with the required helper removed, v3 abstained with exact citations and no unsupported intermediate values every time. On the complete listings, it computed only one of twenty comparison values correctly. We would not replace the static verifier with this adapter.

The table pools the 12 main inputs and the eight **visible** inputs of the second holdout. These are five benign families, ten builds and ten distinct family/input combinations compiled at both `-O0` and `-O2`. The eight missing-helper cases are additional views, not eight more programs. “Supported” requires the correct file outcome, computed operand, jump direction and exact instruction citations together.

| Check | Qwen3.5-4B | Expanded v2 | Execution v3 | Static only | Static help → v3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct file outcomes | 1/20 | 10/20 | 6/20 | 20/20 | 18/20 |
| Correct comparison operands | 2/20 | 3/20 | 1/20 | 20/20 | 20/20 |
| Correct jump directions | 11/20 | 10/20 | 8/20 | 20/20 | 20/20 |
| Exact citations per build | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| Fully supported, main | 0/12 | 2/12 | 1/12 | 12/12 | 10/12 |
| Fully supported, second visible | 0/8 | 1/8 | 0/8 | 8/8 | 8/8 |
| Outcome correct under both optimisations | 0/10 | 0/10 | 0/10 | 10/10 | 8/10 |
| Grounded abstention, helper missing | 0/8 | 6/8 | 8/8 | 8/8 | 8/8 |
| Both visible and missing views fully correct | 0/8 | 1/8 | 0/8 | 8/8 | 8/8 |

A rule predicting a write for the larger input gets 12/20. Qwen abstained on 18 complete cases; both adapters attempted all 20. V3 got 0/10 file outcomes right at `-O0` and 6/10 at `-O2`. Input order also varies across builds, so these numbers do not isolate a compiler effect.

**Method.** V3 started from the original base, not v2. It trained on the [execution corpus](#execution-reasoning-corpus) for 336 updates. Its validation loss of 0.08993 is not directly comparable to v2's: the targets and update count changed. We ran v3 locally with the [same Vulkan settings and freezes](#expanded-adapter-on-vulkan) and re-scored saved Vulkan answers for Qwen and v2 after verifying input, model and adapter hashes. No native labels or runtimes were supplied to the models. The v3 F32 adapter GGUF SHA-256 is `f54766786769a6f7cba9dbf5bd324e80fd810bc23ba7ecdc883a097b94b1a47a`.

**What the controls know.** Static only uses `verify_paths` for the operand, direction and caller edge, with the unique adjacent CMP and conditional jump in `should_report` as citations even when the helper is missing. An unresolved path produces an abstention. Static help uses `--successor-assist`: it gives v3 the computed operand, direction and callee return where available, but not the caller outcome or citations. Thus its 20/20 operand score measures use of supplied values, not learned arithmetic. It lost two correct outcomes versus following the caller deterministically. These fixtures are within the verifier's supported subset; a perfect baseline leaves no room for a gain.

**Exploratory fallback check.** On the separate [cross-function holdout](PROTOCOL.md#frozen-cross-function-holdout), we kept static predictions except where the verifier stopped on an unsupported instruction. We sent only those two original listings (four paths from one family) to v3 in direct mode. It recovered no complete paths, gave three incorrect answerable final values and guessed on the one blocked path. The combined result stayed at 36/40. This is a diagnostic of a known limitation, not a fresh independent test.

**Next control.** Vary input order independently of optimisation and include same-outcome pairs. Score the first incorrect register update against native observations on new families. Separate unavailable evidence from unsupported instructions, and count both recovered paths and new unsupported claims. The private labels and adapters prevent independent reproduction of these exact numbers.

## Expanded adapter on Vulkan

We trained a rank-16 QLoRA adapter on Kaggle for two epochs (504 training examples, 72 validation examples, 252 optimiser updates). Mean training loss was 0.06595; validation loss was 0.10593. Neither is a measure of held-out program understanding.

We reran both conditions locally on Radeon Vulkan with the same frozen raw disassembly prompts. The only change was adapter scale (0 or 1). No static assistance, native observations, tool calls or previous answers were provided. The first holdout has three benign families, two builds per family and two inputs per build.

| Main holdout | Qwen3.5-4B | With expanded adapter |
| --- | ---: | ---: |
| Correct file outcomes | 1/12 | 6/12 |
| Correct comparison operands | 2/12 | 2/12 |
| Correct jump directions | 7/12 | 6/12 |
| Correct citations | 5/6 builds | 6/6 builds |
| Fully supported predictions | 0/12 | 2/12 |
| Outcome abstentions | 10/12 | 0/12 |
| Wall time, one pass | 273 s | 229 s |

The adapter answered more often but still fell below the larger-input rule (8/12 outcomes). It did not improve operand accuracy. Two fully supported predictions are too few to establish generalisation.

### Missing evidence

A separate two-family holdout paired eight inputs with and without the required helper. Withholding the helper changes what can be known, not the correct instruction addresses.

| Paired holdout | Qwen3.5-4B | With expanded adapter |
| --- | ---: | ---: |
| Correct outcomes with helper | 0/8 | 4/8 |
| Fully supported with helper | 0/8 | 1/8 |
| Abstained on outcome without helper | 8/8 | 6/8 |
| Grounded abstentions without helper | 0/8 | 6/8 |
| Both views fully correct | 0/8 | 1/8 |

The baseline abstained on the outcome but invented intermediate values on all eight missing-helper inputs. The adapter left those values unknown and cited the branch on six, but made definite unsupported predictions on two. The next experiment targets intermediate register values and the caller's use of the return.

**Reproduction settings:** Qwen/Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, Q4_K_M inference base, F32 LoRA conversion, llama.cpp b12977, 33/33 layers offloaded, context 4096, output limit 384, temperature 0, seed 42, reasoning off. Use the private and paired commands above without assistance flags. The private prompts, answer keys and weights are not published. The baseline below used CPU and is not the control for this comparison.

- Base GGUF SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`
- Adapter GGUF SHA-256: `b286e3266532177b43aeedb3bc32f87e1b84cc4ac48590f7aea651e97efeecab`
- Main bundle SHA-256: `4f40c05fe93537750d788a111906b29b4c104a33bed1ab8ad74200ceaabbb0c5`
- Paired bundle SHA-256: `92f283baf148de9e8b8310f66c43af44bc10047ac48ef6636803cf1ad8257ee7`

## Adapter pilots

Two one-epoch QLoRA runs started from the same Qwen3.5-4B checkpoint. The `branch` run used 32 training conversations and 8 optimizer steps. The `grounded` run used 96 training conversations and 24 steps. Both used the same families, with separate validation families. We compared both adapters to untuned Qwen3.5-4B on byte-identical frozen disassembly prompts, using the same Q4_K_M base and decoding settings. These are aggregate results for 12 inputs from three benign, locally held-out program families.

| Metric | Untuned | Branch-only adapter | Grounded adapter |
| --- | ---: | ---: | ---: |
| Correct file outcomes | 1/12 | 8/12 | 6/12 |
| Correct comparison operands | 2/12 | 0/12 | 0/12 |
| Correct jump directions | 7/12 | 4/12 | 6/12 |
| Correct instruction citations | 5/6 builds | 6/6 builds | 6/6 builds |
| Fully supported predictions | 1/12 | 0/12 | 0/12 |
| Abstentions | 11/12 | 0/12 | 0/12 |

A rule that always predicts a write for the larger input scores 8/12. Neither adapter beat it or improved fully supported predictions. The grounded run got more jump directions right than the branch-only run, but correctly predicted both compiler variants for none of the six input pairs. Computed values remain the failure point. The unchanged holdout shows full disassembly, so it does not measure whether the model abstains when the helper is actually missing. The run also changed the number of examples and optimizer steps, so it cannot isolate the effect of individual corpus changes. This is a small program-understanding pilot, not evidence of improved malware analysis.
