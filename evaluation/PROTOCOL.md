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
