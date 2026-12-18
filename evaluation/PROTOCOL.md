# Veyra-Bench: program understanding

**Pilot available; full study proposed.** The eight public exercises in [`fixtures/program`](fixtures/program) test the scoring contract. The [state experiments](#five-model-state-comparison) and [synthetic v6 benchmark](#v6-transfer-benchmark) are separate from the proposed 200 independently reviewed tasks. `veyra benchmark run` still runs Veyra-Temporal, a synthetic early-warning experiment.

## Research question

Can a specialised, locally deployable language model explain unfamiliar Windows x86/x64 program behaviour from incomplete evidence more accurately than larger general-purpose models? Compare against the same backbone before fine-tuning before attributing improvements to specialisation.

The [behaviour prediction and revision pilot](BEHAVIOUR.md) adds measured run outcomes to this programme. The model sees disassembly and one run, predicts a file outcome for a new input, then gets the withheld observation and can revise its finding. Initial cases are controlled Windows executables built from bundled benign source.

## V6 transfer benchmark

Freeze this public diagnostic **before** generating the [v6 curriculum](BRANCH.md#v6-curriculum). With Python 3.12+, uv and an x86-64 GCC toolchain on PATH (MinGW-w64 on Windows):

```sh
uv run --locked veyra benchmark curriculum freeze data/v6/bench
```

Compare the printed challenge and reference hashes with the [published manifest](fixtures/curriculum/manifest.json). `prompts.json` contains no answer key. The runner sends just the instructions, question and answer schema, not family IDs, trace labels or other submissions. The audit question deliberately includes a proposed trace, not a correctness label. To evaluate each model, use a trusted local llama.cpp server with reasoning off and a new output file:

```sh
export VEYRA_BACKEND=openai VEYRA_ENDPOINT=http://127.0.0.1:18981 VEYRA_MODEL=qwen35-4b
export VEYRA_CONTEXT_LENGTH=4096 VEYRA_OUTPUT_TOKENS=384 VEYRA_TIMEOUT=180 VEYRA_TEMPERATURE=0
uv run --locked veyra benchmark curriculum run data/v6/bench/prompts.json data/v6/base.json
uv run --locked veyra benchmark curriculum score data/v6/bench data/v6/base.json
```

The 400 tasks use 20 reserved program shapes with 20 questions per family. The mix is 80 isolated operations, 80 short traces, 80 complete sequences, 60 signed decisions, 40 two-call chains, 40 missing-helper controls and 20 trace audits. These are synthetic instruction sequences, not 400 distinct executables. Operations and short prefixes can recur; entire sequence shapes and exact questions are disjoint between splits. The generator is public, so this is not a secret or independently authored test.

**Primary outcome:** exact complete sequences (all writes, signed jump direction and simulated write), not overall accuracy or loss. Report all seven category scores separately. In the call tasks, score both callee returns and the caller result. Missing bodies must produce null from that point onwards, without erasing the available first return. Audits require the first wrong write (one-based) and its corrected value, or two nulls on a clean trace. The scorer also counts matched writes, direction errors at equality, unsupported values and unnecessary abstentions. Submissions must match the challenge and have exactly one well-typed answer per ID. Invalid responses fail the run, not the denominator.

**Sequence decoding order.** The runner now requests `values`, `taken`, `write` in training order. Earlier runs requested the branch decision before the trace. The frozen questions, reference answers and scoring rules are unchanged; the challenge alone does not distinguish these two decoding conditions. Keep the original submissions and report the conditions separately. For a matched replay, regenerate all 80 sequences and reuse the other 320 responses only if their complete request hashes match. Report replay time separately from full inference time.

### V6 results on Vulkan

**Full v6 solved 4/80 complete sequences across three program families.** The other three models solved none. The [full run](BRANCH.md#v6-curriculum) used ten times as many training examples and updates as the pilot. It gained 33 exact answers and lost one, improving on 15 of the 20 reserved families and tying on five.

| Measure | Qwen3.5-4B | Boundaries v5 | V6 pilot | V6 full |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic | 12/80 | 14/80 | 22/80 | 36/80 |
| Short register traces | 0/80 | 0/80 | 3/80 | 11/80 |
| Complete sequences | 0/80 | 0/80 | 0/80 | 4/80 |
| Standalone branches | 20/60 | 17/60 | 59/60 | 60/60 |
| Two helpers and caller | 0/40 | 0/40 | 0/40 | 3/40 |
| Missing helper | 0/40 | 7/40 | 20/40 | 22/40 |
| Trace audits | 0/20 | 0/20 | 8/20 | 8/20 |
| **Exact tasks** | **32/400** | **38/400** | **112/400** | **144/400** |
| Individual writes within traces | 24/864 | 28/864 | 153/864 | 319/864 |

The last row counts intermediate values, not extra tasks. Full v6 got the direction and simulated effect right in 65/80 sequences but usually missed at least one register value. Both helper returns were zero in all three correct call chains. Full v6 solved 20/20 first-helper omissions but only 2/20 second-helper omissions, where the visible first return still had to be computed. It accepted all eight clean traces **and all 12 corrupted ones**.

**Matched replay.** We used Qwen3.5-4B Q4_K_M, llama.cpp b12977, Radeon Vulkan, 4,096 context tokens, 384 output tokens, temperature 0, seed 42 and reasoning off. All 400 full-adapter requests were new (3,099.3 s inference). For each earlier model we reran the 80 sequences and reused 320 unchanged requests. We verified all 1,600 request hashes against the runner, matching payloads across models except for the model alias. Prompt caching differed, so we do not compare speeds.

In the earlier decision-first condition, Qwen, v5 and the pilot also solved zero sequences. Their individual write counts were 14, 33 and 149 out of 864 respectively. Changing output order alone did not fix complete sequences. The experimental adapters are private; the public generator and scorer reproduce the tasks and scoring method, not the trained predictions.

Full v6 F32 adapter GGUF SHA-256: `abac424dd1b442bf4bb66f020d4cc88557ac5c51e9db7837b9a2eaaba7db3960`. Compare transfer to [compiled Windows listings](#state-tracking) separately. The two task formats are not interchangeable.

## Five-model state comparison

We ran the Boundaries v5 adapter locally on AMD Vulkan (248 requests) and re-scored the four earlier models' saved answers on the same [state](#state-tracking) and [transfer](#state-transfer-test) tasks. Qwen3.5-4B Q4_K_M, llama.cpp b12977, 4,096 context, 384 output tokens, temperature 0, seed 42, reasoning off. The v5 F32 adapter SHA-256 is `e57f8d522ad9af03719ea1dff1066e0f38e80f5c7e81f3482dd36c6dbfdd3c7f`.

| Measure | Qwen3.5-4B | v2 | v3 | v4 | v5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolated instructions | 80/136 | 91/136 | 103/136 | 113/136 | 112/136 |
| Register writes within a listing | 39/136 | 29/136 | 54/136 | 76/136 | 80/136 |
| Complete single, original | 1/16 | 0/16 | 1/16 | 4/16 | 4/16 |
| Complete single, transfer | 0/16 | 1/16 | 0/16 | 1/16 | 2/16 |
| Complete paired presentations | 0/64 | 1/64 | 0/64 | 8/64 | 13/64 |
| Exact in both orders | 0/32 | 0/32 | 0/32 | 1/32 | 3/32 |
| Missing-helper abstentions, single | 0/32 | 1/32 | 7/32 | 32/32 | 32/32 |

V5 gained five single paths and lost four relative to v4. Both transfer successes were the same equality case at two optimisation levels. V5 missed all eight isolated AND operations on transfer. Paired presentations reuse the same 32 paths. The static verifier left 16 unresolved; v4 and v5 each recovered only three with correct traces. Neither adapter is a reliable fallback. The two suites informed the v5 curriculum, so these results are diagnostic, not blind evidence of generalisation.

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

## State tracking

Four new benign integer programs each have two inputs, compiled at `-O0` and `-O2`.
Two pairs share a file outcome and two have opposite outcomes. GDB records each helper
instruction's destination after it executes. Capture checks the return against hand-calculated
values, the caller's comparison, the observed jump and a local file marker. Only the bundled
sources execute. Capture requires Windows x64, MinGW-w64 GCC, GNU objdump and GDB on PATH.

```sh
uv run --locked veyra benchmark state capture data/state/capture.json
uv run --locked veyra benchmark state prepare data/state/capture.json data/state/prompts.json
# Start one local server per condition, with the matching adapter (omit --lora for Qwen):
# llama-server -m MODEL.gguf --lora ADAPTER.gguf --alias qwen35-4b --device Vulkan0 -ngl 99 -c 4096 -np 1 --reasoning off --host 127.0.0.1 --port 18981 --no-ui
export VEYRA_BACKEND=openai VEYRA_ENDPOINT=http://127.0.0.1:18981 VEYRA_MODEL=qwen35-4b
export VEYRA_CONTEXT_LENGTH=4096 VEYRA_OUTPUT_TOKENS=384 VEYRA_TIMEOUT=180 VEYRA_TEMPERATURE=0
uv run --locked veyra benchmark state run data/state/prompts.json data/state/base.json
uv run --locked veyra benchmark state score data/state/capture.json data/state/base.json
```

Reuse the same prompts and change the predictions filename for each adapter. The challenge binds
the capture, listings, input order, checkpoints and response schema. Each build has three isolated
requests: both orders with the helper, then ascending inputs without its body. The runner derives
register slots from the visible straight-line listing, not from native values. It sends neither
the key nor earlier answers. `values` ends with a separate return prediction, not a register write.

`complete` pools 32 input presentations of 16 native paths, **not** independent trials. `trace_exact`
requires all register updates, `exact` also requires the return, jump and file outcome. The first
wrong or unknown register is reported even if the final answer is right. `order_changed` compares
all fields for the same input; `both_optimisations_exact` holds input order fixed. Per-operation
errors can propagate from earlier steps. On 16 missing-helper inputs all three claims must be null.
The static control scores return, direction and write once per intact path in ascending order.
`recovered` counts correct triples only where the verifier cannot finish, `recovered_with_trace`
also requires every register, and `wrong_fallback` counts paths with any incorrect definite claim.
Keep this diagnostic out of training; it is not an independent malware evaluation.

### State tracking controls

Run the controls against the original capture and each model's paired predictions. Keep the
same model alias, server settings and adapter as the paired run. Prepare once, then repeat the
last two commands with new output names and matching paired files for each model.

```sh
uv run --locked veyra benchmark state prepare-controls data/state/capture.json data/state/controls.json
uv run --locked veyra benchmark state run-controls data/state/controls.json data/state/base-controls.json
uv run --locked veyra benchmark state score-controls data/state/capture.json data/state/base.json data/state/base-controls.json
```

Each build has two individual intact requests and two individual masked requests. The wording
and checkpoint slots are unchanged; only one input and one prediction are allowed per request.
Compare `single` to each paired order separately. Each condition covers the same 16 native paths.
For masked helpers all three fields must be unknown. **The control bundle contains privileged
intermediate data.** The runner never sends these data with the full listings.

For the instruction control, each of the 70 register writes gets a separate request with just
the instruction and its source values. These are reconstructed from the entry input, its spill
and preceding debugger observations, never from the model's guesses. This measures local
instruction evaluation with correct starting values, not independent tracing. `rescued` and
`lost` compare each isolated answer with the same write in the single-input listing.

`conflicts` counts definite RET predictions that disagree with the model's last EAX write;
`unchecked` means either value was unknown. `projected_returned` and `projected_exact` show a
counterfactual: replace only a conflicting return with the predicted signed EAX. Never fill a
missing value, use native answers to choose a correction, or change a branch prediction. Report
both `fixed` and `harmed`: internal agreement is not proof of correctness.

### State tracking results on Vulkan

**Transitions v4 improved register tracking, but still missed most complete paths.** It
solved four single-input paths: one input each from `two-offsets` and `masked-factor`,
at both optimisation levels. A complete answer requires every register write, the
return, branch direction and file outcome. The isolated tasks supply the starting
operands; the full listings do not.

| Measure | Qwen3.5-4B | Expanded v2 | Execution v3 | Transitions v4 |
| --- | ---: | ---: | ---: | ---: |
| Register writes, ascending input pair | 19/70 | 9/70 | 34/70 | 40/70 |
| Register writes, reversed input pair | 15/70 | 7/70 | 20/70 | 41/70 |
| Register writes, one input | 21/70 | 12/70 | 30/70 | 41/70 |
| Register writes, isolated instruction | 42/70 | 52/70 | 55/70 | 64/70 |
| Isolated XOR and AND | 0/16 | 0/16 | 3/16 | 10/16 |
| Complete single-input answers | 1/16 | 0/16 | 1/16 | 4/16 |
| Complete paired answers, both orders pooled | 0/32 | 1/32 | 0/32 | 6/32 |
| Exact in both input orders | 0/16 | 0/16 | 0/16 | 1/16 |
| Correct abstentions, paired | 0/16 | 0/16 | 7/16 | 16/16 |
| Correct abstentions, one input | 0/16 | 1/16 | 3/16 | 16/16 |

All six isolated v4 errors were bitwise operations: four XORs and two ANDs. The
reported return never contradicted its last EAX write, but consistent values can
still be wrong. Reversing the input order changed at least one field on 12/16 paths.
Missing bodies are explicitly marked. Abstention here does not test whether the
model can discover a gap on its own.

The static verifier solved 8/16 paths. On the other eight in ascending order, v4
recovered three complete paths and made incorrect claims on five. Replacing
unresolved results with model answers would therefore introduce errors.

**Method.** [V4 training](BRANCH.md#register-transitions-v4) used a fresh adapter on the
same base, 672 training examples and 336 updates on one Kaggle T4. We ran 24 paired
and 102 control requests for v4 and re-scored the saved Vulkan predictions for the other
three models, checking both prompt hashes. GCC 16.1.0, MinGW x64, GNU GDB 17.1;
Qwen3.5-4B Q4_K_M, llama.cpp b12977, Radeon Vulkan, temperature 0, seed 42, reasoning off,
4,096-token context and 384-token output cap. The v4 F32 adapter GGUF SHA-256 is
`07cb1f219f809a97de5c02bf7152de923d75f3a57a00a1a8a073010075cf8274`.

The four programs were excluded from the training examples, but earlier results
informed the v4 curriculum. Both input orders reuse the same 16 native paths. These
scores are not a blind test of generalisation or a measure of malware comprehension.
The fixtures and scorer are public; the experimental adapters are not.

- State challenge: `d80cd639a5a705b10ffc87a6004ec8fbb9a9fdb5d0ea5f86f5d421167315c2a9`
- Control prompts SHA-256: use the canonical `prompts_sha256` in the saved control answers. The control challenge is `51f4beb364dd3730a0524f58767ed33875d2e21a04c36e0d836b2b30e99d427c`.

### State transfer test

Use `--transfer` to capture four different programs selected after v4 training. Keep this
suite out of training and use new paths so the original diagnostic stays intact.

```sh
uv run --locked veyra benchmark state capture data/state-transfer/capture.json --transfer
uv run --locked veyra benchmark state prepare data/state-transfer/capture.json data/state-transfer/prompts.json
uv run --locked veyra benchmark state prepare-controls data/state-transfer/capture.json data/state-transfer/controls.json
```

Run and score both views as above, substituting `data/state-transfer` for `data/state`.
Freeze both prompt files before any predictions. The primary measure is **exact single-input
paths out of 16**. Also report isolated instruction accuracy, paired order sensitivity and
abstentions when the helper is missing. Compare models on this capture, not raw instruction
counts across captures. The programs include equality at a signed branch threshold, a
negative result, and masking before or after a product. They share the original caller
and task format. This tests transfer to new expressions, not unfamiliar architectures.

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
