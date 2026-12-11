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

## Build a supervised branch corpus

On Windows x64, add GNU GDB to the same MinGW `PATH` used for capture. The builder runs only the bundled benign corpus programs. GDB reads the comparison register before `CMP` and steps the jump; the resulting marker file records the write outcome. The exported user message contains no traces or labels. Only the assistant answer contains the observed results.

```sh
uv run --locked veyra dataset build-branches data/branch-sft --holdout data/branch-holdout/bundle.json --manifest data/branch-holdout/freeze.json
uv run --locked veyra train validate-branches data/branch-sft --config configs/branch-training.json --holdout data/branch-holdout/bundle.json --manifest data/branch-holdout/freeze.json
```

`train.jsonl` and `validation.jsonl` contain chat `messages`, with separate family, compiler variant and binary hash fields. `manifest.json` pins both split files and the holdout revision. Checks exclude public benchmark families and holdout family names, binary hashes and duplicate disassembly even when relocated. A successful build is machine-verified, not independent human review. The seed corpus is for a short training smoke test, not evidence of generalization.

The default `grounded` profile produces three matched examples per input pair: the original fully visible branch task, a task tracking the helper’s return value through the comparison, and a task with the helper body withheld. GDB observes the return register and comparison independently. When the helper is withheld, the target still cites the visible comparison and jump, but abstains on the outcome and leaves the computed operand and direction unknown. Use `--profile branch` to reproduce the original branch-only corpus.

The sample plan is a one-epoch Qwen3.5-4B LoRA configuration for a GPU backend. Validation does not train a model or make network calls. Qwen3.5-4B is not the Qwen3-4B used in the original pilot: record an untuned Qwen3.5-4B baseline under the same inference conditions before evaluating the adapter. Keep the private holdout local and use only the training split for optimization.

For a free-GPU smoke test, import [the Colab notebook](../training/veyra_branch_colab.ipynb), select an available T4 runtime, and upload a ZIP containing only `train.jsonl`, `validation.jsonl` and `manifest.json`. The notebook uses a 2,048-token limit, computes loss only on assistant answers, and exports a LoRA adapter plus run metadata. It does not require Drive mounting or a paid API. Leave the frozen holdout on your machine. When evaluating the adapter, use the same base revision, prompt format, context and quantisation settings for untuned and tuned inference; validation loss is not a holdout score.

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
