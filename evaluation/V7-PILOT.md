# Veyra v7 compiled pilot

This was an exploratory pilot on **controlled benign Windows x64 programs**. It did not pass its checkpoint gate. The pilot is not a replacement for the [v6 synthetic benchmark](PROTOCOL.md#v6-results-on-vulkan), and the scores are not comparable across the two evaluations.

## Training and checkpoint gate

We trained a Qwen3.5-4B QLoRA adapter on Kaggle with one Tesla T4 and a frozen 4-bit base. The pilot used 164 training and 29 validation rows. It ran 82 optimizer steps in 797.7 worker seconds. We evaluated checkpoints 41 and 82 locally with llama.cpp on Radeon Vulkan. Neither checkpoint passed the separate checkpoint gate, which tests inputs with both answerable and unanswerable claims.

| Gate metric | Step 41 | Step 82 | Required |
| --- | ---: | ---: | ---: |
| Exactly correct known claims | 0 | 0 | ≥12 |
| Exactly correct unknown claims | 60 | 49 | ≥60 |
| Exact mixed paths | 0 | 0 | ≥7 |

The gate also requires exact paths in each missing-helper position and at least 95% citation precision. The failure that matters most: both checkpoints left answerable claims incorrect when the evidence was incomplete, even though step 41 met the abstention threshold.

## Verifier development

Separately, we tested two new compiled benign programs. We compared the verifier's conclusions with 16 native observations from four PE builds. When a missing helper returned an unknown value, preserving known-zero bits through successive masks let the verifier prove two more caller results without guessing the helper's return.

On these eight **development paths**, the verifier-assisted system went from 6/8 to 8/8 exact paths for both checkpoints. Live local request logs confirmed that the newly resolved inputs bypassed the model. Each run went from three requests to two; both checkpoints correctly abstained on all four remaining ambiguous results. The improvement came from the verifier, not from changing model weights. This was a development check, not a blind holdout score.

## Status

Neither checkpoint was selected for release. No v7 weights, private prompts, or answer keys are published. The next training dataset targets selective abstention: return what can be supported and cite the specific gap only for claims that remain unknown. This pilot does not establish general Windows program understanding or malware comprehension.
