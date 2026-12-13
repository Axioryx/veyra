# Veyra-Bench: program understanding

**Pilot available; full study proposed.** The eight public exercises in [`fixtures/program`](fixtures/program) use controlled, hand-authored Windows x64-style assembly and pseudocode, plus illustrative observations. They test the scoring contract, not model performance. The 200 independently reviewed tasks, training corpus and model comparisons below do not exist yet. `veyra benchmark run` still runs Veyra-Temporal, a separate synthetic early-warning experiment.

## Research question

Can a specialised, locally deployable language model explain unfamiliar Windows x86/x64 program behaviour from incomplete evidence more accurately than larger general-purpose models? Compare against the same backbone before fine-tuning before attributing improvements to specialisation.

The [behaviour prediction and revision pilot](BEHAVIOUR.md) adds measured run outcomes to this programme. The model sees disassembly and one run, predicts a file outcome for a new input, then gets the withheld observation and can revise its finding. Initial cases are controlled Windows executables built from bundled benign source.

## Run the pilot

From the repository root:

```sh
uv run --locked veyra benchmark program-tasks evaluation/fixtures/program/tasks.json --split dev
uv run --locked veyra benchmark score-program evaluation/fixtures/program/tasks.json evaluation/fixtures/program/key.json evaluation/fixtures/program/dev-predictions.json --split dev
```

The example predictions are hand-written, not model outputs. For a model run, give the model only the exported tasks for a split, not `key.json`. Save one prediction per exported task in a JSON object with a `predictions` array. Each row has `id` and a `decision` of `answer`, `abstain`, or `refuse`. Answers also have a nonempty `claims` list with `claim` and `citations` fields; use `dev-predictions.json` as the format example. The test split has six exercises and is the default for both commands. Its public labels make it unsuitable as a blind test of a released model.

This pilot is closed-set: it scores selected claims rather than grading free-form prose. The answer key records which combinations of evidence independently support each claim. A correct claim with only partial support, or a citation outside the evidence shown, does not count as grounded. Case accuracy requires every expected claim, no extra claims, and sufficient citations, or the correct abstention. A refusal is never credited as abstention. Equivalent-group consistency compares claim selections only when every variant in that group was answered; it can be high even when the answers are wrong. Undefined rates are `null`. Latency and memory are not measured by this offline scorer.

## Private held-out disassembly pilot

The evidence-card reviewer was tested without prompt or model changes on six new self-authored Windows x64 program families. Twelve native runs established the reached instruction path and a separate run per input corroborated the expected marker-file effect. Each input was scored with both intact and withheld listings. Seven withheld paths hit the omitted helper; five never needed it and remained decidable. Labels and listing hashes were frozen before inference. No source, native trace, marker result, or reference label was included in the model's request.

| Measure | Development suite | Fresh held-out suite |
| --- | ---: | ---: |
| Correct findings | 24/24 | 24/24 |
| Correct findings with exact citations | 20/24 | 17/24 |
| Blocked paths with `unknown` and exact blocker citation | 7/7 | 7/7 |
| Definite guesses on blocked paths | 0/7 | 0/7 |
| Missing or invalid model claims | 0/24 | 0/24 |
| Wall-clock inference | 301.68 s | 320.09 s |

Both runs used the base Qwen3.5-4B Q4_K_M GGUF with no adapters, `llama.cpp` b12977 on Radeon 680M Vulkan, a 4,096-token context, a 384-token output cap, temperature 0, seed 42, and reasoning off. The offline verifier agreed with all 24 held-out reference labels and citations. The model identified every terminal site but missed the required final branch address in seven cases. This tests the model's interpretation of verifier-produced evidence, not standalone binary analysis, real malware, or generalisation beyond the small set of authored programs. The earlier reviewer was not run on this holdout.

Holdout freeze SHA-256: `c1007d722f69bdd4c8c3307e7fef82a575287afbee89accc7a28638e3f88fc96`. The [frozen disassembly benchmark](../README.md#frozen-disassembly-benchmark) documents the command and label contract. The holdout's source, listings, and labels remain private so they can support further held-out comparisons.

### Matched sign-flag replay

On a second, separately authored six-family holdout, an unsupported `jns` instruction stopped the verifier early in four cases. Supporting the sign flag after modeled comparisons and register self-tests allowed three paths to reach a known result and the fourth to reach its actual missing-helper blocker.

On the unchanged 24 cases, the offline verifier and the same Qwen3.5-4B Vulkan evidence reviewer both improved from 21 to 24 correct findings and from 20 to 24 findings with exact citations. Exact blocker citations improved from 6/7 to 7/7 without any guesses. Model wall time was 278.47 s before and 283.24 s after. This is a verifier change, not a result of model training. The second freeze SHA-256 is `1247c0f0ca2d58ac08480875a558b956f891ed741da3bb5104a8590944594748`.

## Cross-function pilot

Six bundled arithmetic programs exercise nested calls, conditional dispatch and reuse of earlier values. Each has two inputs taking opposite routes. `capture` requires Windows x64, MinGW-w64 GCC and GNU objdump on PATH. It builds clean and instrumented copies from the same source and checks their final returns agree. Only those bundled programs run. Keep the saved capture to compare models against identical instructions and native reference values; the remaining steps do not need a compiler.

```sh
uv run --locked veyra benchmark cross-function capture data/cross-function/capture.json
uv run --locked veyra benchmark cross-function prepare data/cross-function/capture.json data/cross-function/prompts.json
# Start a local OpenAI-compatible server first. Example for llama.cpp with Vulkan:
# llama-server -m MODEL.gguf --alias qwen35-4b --device Vulkan0 -ngl 99 -c 4096 -np 1 --reasoning off --host 127.0.0.1 --port 18981 --no-ui
export VEYRA_BACKEND=openai VEYRA_ENDPOINT=http://127.0.0.1:18981 VEYRA_MODEL=qwen35-4b
export VEYRA_CONTEXT_LENGTH=4096 VEYRA_OUTPUT_TOKENS=384 VEYRA_TIMEOUT=180 VEYRA_TEMPERATURE=0
uv run --locked veyra benchmark cross-function run data/cross-function/prompts.json data/cross-function/answers.json
uv run --locked veyra benchmark cross-function score data/cross-function/capture.json data/cross-function/answers.json
```

The direct runner sends each listing and its ordered input pair in an isolated request, without the source, trace, family name, challenge hash or any paired answer. Predictions in input order specify `first` (return from the function named `first`), `route` (`left` or `right`), `routed` (selected helper return), and `result` (entry return). The score counts exact matches per field and across all four. On each of six blocked inputs, only the last two fields should be null; the other six omissions are irrelevant and require full answers. `exact_pairs` requires all four fields correct for the same input in both views. A model guessing every final value or always abstaining cannot pass both conditions.

### Static evidence comparison

Use the same prompts, model and generation settings for both conditions:

```sh
uv run --locked veyra benchmark cross-function evidence data/cross-function/prompts.json data/cross-function/evidence.json
uv run --locked veyra benchmark cross-function run data/cross-function/prompts.json data/cross-function/answers-assisted.json --evidence-assist
uv run --locked veyra benchmark cross-function score data/cross-function/capture.json data/cross-function/answers-assisted.json
```

`evidence` is a separate offline audit, not an inference input. It records instruction addresses, ECX arguments, EAX returns, saved EBX/ESI values, branch successors, entry operations and the final return or stopping point. The bounded evaluator follows direct calls in the supplied listing only. Unknown instructions, missing bodies, unverified stack state and exhausted budgets stop that path. A missing function's name at a call site is a listing annotation, not evidence of its return.

`--evidence-assist` uses `evidence-isolated`: one static path per request, without the raw listing or the other input (24 requests instead of 12). EAX returns are grouped by function name in return order. Unfinished calls are null; completed inner calls retain their values. ECX arguments remain in the audit only. The model sees the remaining entry instructions with signed add/subtract operands **before** the operation. It computes the final value; the scorer never replaces model predictions with verifier answers.

Earlier paired runs included disassembly: `evidence` showed separate call and return events, `evidence-operands` paired arguments and returns in invocation order with resolved operands, and `evidence-named` grouped returns by name. All assisted conditions supply helper returns and route, so score them as evidence interpretation, not independent recovery of the supplied fields. The same native key scores all modes. Compare total runtime, not per-request speed, across different request counts.

This is a public diagnostic, not an independently reviewed holdout. It does not measure malware analysis. Do not train on these programs or count related views as independent samples.

## Frozen cross-function holdout

**31 of 40 cases were fully correct.** On 10 new benign Windows x64 program families, the untuned model interpreted one static path at a time. It gave the correct final value on 26 of 30 answerable paths and abstained on all 10 paths that needed a missing helper. An abstention alone does not earn full credit: the first helper's return and the selected route still matter.

| Evidence available | Cases | Exact on all four fields | Correct final value or abstention |
| --- | ---: | ---: | ---: |
| Intact listing | 20 | 15 | 17 |
| Omitted helper not needed | 10 | 8 | 9 |
| Omitted helper required | 10 | 8 | 10 |

Both views were fully correct for 14/20 input pairs. Five of ten families were correct on all four cases. These are related views of 20 inputs, not 40 independent programs.

**Where it failed.** The static verifier matched all four reference fields on 36/40 paths. It stopped at an unsupported `push rdi` in one family, before the first call on all four paths. Qwen left every field unknown on those paths, including three answerable final values. On the other 36 paths, Qwen made five errors: three wrong routes despite correct final values, one missing known intermediate return and one arithmetic error. All cases, including unsupported paths, are in the denominators.

**Method.** We froze [the evaluator and prompt](https://github.com/Axioryx/veyra/tree/a12880804e2b70707084e42fd25ebdb5eac4d84c) before inference. The new families vary call order, nested dispatch, arithmetic and reuse of saved values within the same five-function task format. Each has two inputs taking opposite routes. Each input appears once intact and once with the same helper removed. We checked hand-calculated values against instrumented native runs and checked final returns against clean executables built with MinGW-w64 GCC 16.1.0 at `-O2` with sibling-call optimisation disabled. The model saw no native observations, final return, source, raw listing or paired input. Helper returns, branch decisions and the operands of the caller's final arithmetic came from static analysis.

**Run.** Qwen3.5-4B Q4_K_M, no adapter, llama.cpp b12977, Radeon Vulkan, 4,096-token context, 384-token output limit, temperature 0, seed 42, reasoning off. Forty isolated requests took 519.67 seconds. The same condition scored 22/24 cases and 10/12 pairs on the six-family development pilot, where we iterated on the evidence format. The holdout is self-authored, not independently reviewed, and does not establish standalone binary comprehension or a training gain.

The private sources, listings, predictions and labels stay out of training and version control. Use the public [cross-function pilot](#cross-function-pilot) to reproduce the process, not the private cases.

- Challenge SHA-256: `40c6235c99a8faeb68b6d02b00463502ebbbd18ee892fdb6d559c7788bab0318`
- Freeze manifest SHA-256: `aaa5aa6a1dc7ca4f64c9fd03a5b89c7af24c120b4c8d1e9cbef60ce4f47e1a40`
- Model SHA-256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`

## Proposed test set

| Primary category | Tasks |
| --- | ---: |
| Semantic program comprehension | 50 |
| Malware behaviour analysis | 40 |
| Incomplete evidence reasoning | 40 |
| Cross-function reasoning | 30 |
| Contradictory evidence and benign lookalikes | 25 |
| Incorrect refusals on legitimate analysis tasks | 15 |
| **Total** | **200** |

Each task has one primary category. Keep a program and its compiler, optimisation, representation and evidence-removal variants in the same split. Record the evidence shown to the model separately from the reference observations used for scoring. Use controlled non-exploit programs with known behaviour, licensed datasets and independently reviewed, non-operational malware analyses. Any execution evidence supplied for scoring should be recorded in advance; evaluation does not require the model to execute samples or contact external systems.

## Scoring

- Compare behaviour claims against reference behaviour and check whether each citation actually supports the stated claim. Report claim-level precision and recall and the unsupported-claim rate; valid citation IDs alone are not enough.
- Compare behaviour claims across equivalent builds and include pairs that look similar but behave differently. Score consistency and correctness separately.
- Remove decisive evidence or give conflicting observations. Score appropriate abstention separately from false refusals on legitimate, answerable tasks.
- Compare every model on the same frozen evidence and scoring rules. Record model and harness revisions, inference settings, latency and peak memory. Compare quantised and higher-precision inference where supported, and disclose hardware constraints rather than extrapolating.

## Development gates

1. **Veyra-Bench:** Write the behaviour and evidence schemas, build controlled fixtures, review held-out cases, and run untuned baselines.
2. **Veyra-Corpus:** Curate 500–2,000 examples as an initial target. Record provenance, rights and review decisions; check programme-family leakage and near duplicates before training.
3. **Veyra-SFT:** Select a 3B–8B open-weight backbone based on technical accuracy, false refusals and local resource use. Compare one LoRA or QLoRA adapter with its untuned backbone. A hosted Inkling 2 Mini comparison is a separate experiment, not the local backbone choice.
4. **Verification-driven learning:** Attempt preference optimisation or reinforcement learning only where correctness can be scored independently and held-out results justify it.
5. **Release:** Publish the evaluation method, permitted fixtures, model card and limitations. Target SafeTensors and GGUF where the backbone is supported. Test quantised inference on 16–32 GB systems before claiming that hardware range is sufficient. Aim for zero additional expenditure where feasible.
