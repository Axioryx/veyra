# Phase 4 blind holdout — results (base, v7, v8, v9)

_Internal pilot results, 2026-12-28. These are development numbers on the local frozen
holdout. The holdout is still **self-authored and not independently reviewed** (the open gaps
in [HOLDOUT.md](HOLDOUT.md#why-the-existing-freezes-do-not-qualify)), so nothing here is a
passed gate or a release claim. No keys, private prompts, or adapter weights are published.
Scope of "unseen" is the base model Qwen3.5-4B rev `851bf6e8` only._

## Setup

72-task frozen slice (24 program families; 24 intact / 5 recover / 43 abstain views), scored in
`combined` blind mode (disassembly + cards + pseudocode, never the trace), via the bundled
Radeon Vulkan `llama-server`. Reference is the deterministic static verifier, which consumes the
trace and saturates the set. Four models scored once each: untuned base, and the v7, v8, v9
adapters. Artifacts (git-ignored): `reports/phase4-holdout/{qwen35-4b,veyra-v7,veyra-v8,veyra-v9}-combined-blind.json`.

All numbers below are recomputed from those artifacts by `veyra.bridge_runner._calibration`
(committed, `026b756`), so they reproduce exactly from the saved runs.

## Two different questions

Scoring the model on **exact value recovery** (does it output the right integer for each slot)
is a dead end and always was: intact value recovery is **0/565 for base, v8 and v9, and 5/565 for
v7**, and v7's five "hits" are all degenerate input=0 constants read straight off the disassembly
(on v7's committed-but-wrong intact values the error ran a median ~9.5x up to ~3e15x). The 4B
cannot mentally replay multi-step integer arithmetic. That is the **deterministic verifier's
job**, not the model's (NOTES "Goal"). Grading the model on it measures the wrong thing.

The model's actual job is **calibration**: decide what is determined vs undetermined, keep the
determinable facts, cite the real gaps, and do not overclaim. The calibration metric scores only
that.

## Calibration results (the model's job)

| metric | base | v7 | v8 | v9 |
| --- | ---: | ---: | ---: | ---: |
| abstention precision | 0.464 | **0.806** | 0.441 | 0.453 |
| over-abstention rate | 0.715 | **0.150** | 0.856 | 0.856 |
| unnecessary abstentions (count) | 429 | **99** | 565 | 565 |
| known-value preservation | 0.007 | **0.021** | 0.011 | 0.011 |
| abstention recall | 0.916 | 0.874 | 0.949 | 0.994 |
| overclaims (count) | 43 | 125 | 77 | 26 |

**v7 is the single best checkpoint and the production pick.** It is the only adapter that moved
commitment and grounding together — abstention precision 0.46→0.81, over-abstention rate
0.72→0.15 — while keeping format discipline (output-format failures eliminated, 48→0). Its one
regression is overclaiming (43→125).

**v8 and v9 are a regression and a dead end in their current form.** Both collapsed into
near-universal abstention: over-abstention rate 0.856 and 565 unnecessary abstentions, *worse than
the untuned base*. Their only apparent wins — overclaims down to 77 and 26, abstention recall up
to 0.95 and 0.99 — are illusory. They come from the model refusing to answer, not from better
judgment.

## Why the collapse happened (evidence)

The over-abstention is **100% concentrated in intact views** — tasks with no withholding, where
every slot is fully determined and the model should commit every one:

| view kind | tasks | v7 unnec. abst. | v8 | v9 |
| --- | ---: | ---: | ---: | ---: |
| intact | 24 | 99 | 565 | 565 |
| recover | 5 | 0 | 0 | 0 |
| abstain | 43 | 0 | 0 | 0 |

v8/v9 abstained on essentially *every* intact slot. v8 (CoT head) and v9 (routing head) produced
the **same** collapse to three decimals, so the cause is shared across heads, not architectural.

What the model actually emits (v9, intact tasks): valid version-1 bridge JSON, status `ok`, no
parse failure — every slot marked `"value":null, "mode":"unknown"` with plausible citations
attached and `gap:null`. So the over-abstention is **behavioural, not a format artifact**: the
model learned to default to `mode:unknown` on fully-determined slots.

An earlier theory — that v8's CoT `work` trace handed the model `null` as an escape from
arithmetic it cannot do — is insufficient on its own. **v9 removed the numeric work trace entirely
and already defers the value to the verifier** ([`curriculum_route.py`](../src/veyra/curriculum_route.py):
"Do not compute return values... emit only the route"), yet it collapsed identically. Deferring
the value is therefore *not* the missing piece; v9 already does it.

The measured cause is the **training-target balance**. In v9's `train` split the symbolic route
slots are **41.7% `null` (abstain) vs 58.3% routed (commit)**: `calls` tasks are 0% null, but
`missing` tasks are 83% null because hiding one body nulls it *and* null propagates to every
downstream body (~2.5 null slots per missing task), and `missing` is half the chained-call
training. HOLDOUT.md's own composition target is only **~20% genuine-gap unknowns**. So v9's
training is roughly twice over-weighted toward abstention — enough to teach `mode:unknown` as the
default, which then fires on every intact slot. v7, trained on a different (hybrid) curriculum,
did not carry this abstain prior, so it confabulated instead (overclaim, low over-abstention).

## Retrain spec (next curriculum, v10)

Keep v9's design — symbolic routing, value deferred to the verifier, `null` only for genuine,
cited gaps. Change only the **target balance**:

1. **Rebalance the model-trained mix so committed targets dominate ~4:1.** Down-weight the
   `missing` category (keep ~30% of its rows) while keeping all `calls` rows, bringing the route
   null share from 41.7% to **~18%** (measured), matching HOLDOUT.md's ~20% genuine-gap
   composition. This is a
   row-subsampling change, not a question change: the frozen V6/V8/V9 question stream and every
   target's exact V6 reconstruction are preserved (no fabrication, no new tasks).
2. **Keep enough abstain signal for precision.** ~20% cited-gap unknowns is still enough to teach
   abstention on real gaps; the goal is to stop `null` leaking onto determinable slots, not to
   remove abstention.
3. **Re-check on this same holdout after retrain.** Any candidate is scored once against this
   frozen slice on the calibration metric; it must beat v7's abstention precision (0.806) and
   over-abstention rate (0.150) without reintroducing v7's overclaiming.

This is off-machine work (Kaggle QLoRA; no training runs locally). The v10 data generator, its
tests, and the archive/CLI packaging are implemented
([`curriculum_v10.py`](../src/veyra/curriculum_v10.py),
[`curriculum_v10_archive.py`](../src/veyra/curriculum_v10_archive.py)); the frozen upload archive
is built (see hand-off below). The behavioural claim (lower null share → less over-abstention)
stays a **hypothesis until that retrain scores against this holdout**. The intact arithmetic wall
(≤5/565 every adapter) is expected and unchanged — it stays the verifier's job.

## Retrain hand-off (v10 archive)

The frozen upload artifact is `data/v10/veyra_curriculum_v10_inputs.zip` (git-ignored, 135,483
bytes). It holds only the two model-trained splits (`train.jsonl`, `validation.jsonl`). It is
byte-reproducible — the same bytes come from the CLI and from a direct `build_archive()` call — and
every row is checked against the pure-Python x86 interpreter at build time.

Archive manifest SHA-256 (the two splits that ship in the ZIP):

| split | rows | categories | SHA-256 |
| --- | ---: | --- | --- |
| train | 1800 | calls 1000 / audit 500 / **missing 300** | `acc5b68eb5a0bf01…` |
| validation | 180 | calls 100 / audit 50 / **missing 30** | `dbb3a9c0f28a293c…` |

The benchmark is **not** in the ZIP; it is the external frozen v9 slice
(`data/v9/curriculum-route`, manifest `reference_sha256 d6a736aa…`), reused byte-identically so v10
is evaluated on the **same** 72-task holdout. The archive manifest records
`excluded_challenge 62224c90…`, the digest of that benchmark's families, held out of training as
the contamination control.

`missing` is 300/1800 of train here vs 500/2500 in v9, which is the whole of the rebalance; it
lands the route null share at ~18% (vs v9's 41.7%). Train/validation families are disjoint (100 /
10).

Reproduce the archive and score a retrained adapter:

1. **Build** (local, deterministic — reuses the existing frozen v9 benchmark as the anchor):
   `veyra dataset build-curriculum-v10 data/v10/veyra_curriculum_v10_inputs.zip --benchmark data/v9/curriculum-route`
2. **Validate** the archive round-trips (recomputes and compares the SHAs above):
   `veyra train validate-curriculum-v10 data/v10/veyra_curriculum_v10_inputs.zip --benchmark data/v9/curriculum-route`
3. **Retrain off-machine**: upload the ZIP to the Kaggle QLoRA job, train the v10 adapter from the
   same Qwen3.5-4B base (rev `851bf6e8`), export the adapter GGUF.
4. **Score once** on this frozen holdout in `combined` blind mode via the bundled Radeon Vulkan
   `llama-server`, writing `reports/phase4-holdout/veyra-v10-combined-blind.json`, then recompute
   the calibration table with `veyra.bridge_runner._calibration`. The gate is unchanged: beat v7's
   abstention precision (0.806) and over-abstention rate (0.150) without reintroducing v7's
   overclaiming. The intact arithmetic wall (≤5/565) is expected and not scored as a failure.

## Status

v7 selected as the current best checkpoint on calibration; v8/v9 rejected. No weights, keys, or
private prompts published. The independent-review and contamination-control gaps in
[HOLDOUT.md](HOLDOUT.md) remain open, so these are internal pilot numbers, not a cleared gate or a
general program-understanding claim.
