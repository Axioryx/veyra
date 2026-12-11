# Veyra-Bench: program understanding

**Proposed design.** The 200 reviewed tasks, training corpus and model comparisons below do not exist yet. The current `veyra benchmark run` command runs Veyra-Temporal, a separate synthetic early-warning experiment.

## Research question

Can a specialised, locally deployable language model explain unfamiliar Windows x86/x64 program behaviour from incomplete evidence more accurately than larger general-purpose models? Compare against the same backbone before fine-tuning before attributing improvements to specialisation.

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
