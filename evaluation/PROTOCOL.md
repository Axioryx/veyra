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
