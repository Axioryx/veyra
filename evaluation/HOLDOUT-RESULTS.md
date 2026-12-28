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

Mechanism: v8/v9 come from the process-supervised curriculum
([`curriculum_cot.py`](../src/veyra/curriculum_cot.py)), which adds a `work` trace that spells out
the multi-step arithmetic *before* the answer, with `null` as the legal value for a missing or
null-input body. SFT on that data exposed the model to exactly the arithmetic it cannot perform
and handed it `null` as an always-available escape. It generalized the escape to every slot whose
value needs computation — i.e. every intact slot. v7, trained without the exposed `work` trace,
instead confabulated values (hence v7's overclaiming, and its far lower over-abstention).

So the two post-v7 failure modes are the two halves of the same arithmetic wall: forced to emit a
value it cannot compute, a model either guesses (v7: overclaim) or refuses (v8/v9: over-abstain).
Neither is the model doing its real job.

## Retrain spec (next curriculum)

The fix is not a weight tweak; it is removing the forced choice. The curriculum currently trains
the model to **emit the computed value**, which the 4B cannot do, forcing guess-or-refuse. The
next curriculum should separate the two jobs:

1. **Target determinability, not the integer.** For a determinable slot the assistant target
   should assert "determined by `<cited evidence>`, value deferred to the verifier" rather than the
   literal computed number. The model is scored on recognizing the slot is determinable and citing
   the dependency, not on the arithmetic the verifier owns.
2. **Do not expose uncomputable arithmetic with `null` as the escape.** The CoT `work` trace is
   the direct cause of the v8/v9 collapse. Either drop the numeric `work` trace, or make it a
   dependency/provenance trace (which evidence determines the slot) instead of a value trace.
3. **Keep `null` for genuine gaps only.** `null` must stay tied to a named, cited gap (the
   `missing` category and null-input bodies). The failure to prevent is `null` leaking onto
   determinable slots — the intact over-abstention measured above.
4. **Re-check on this same holdout after retrain.** Any candidate is scored once against this
   frozen slice on the calibration metric; it must beat v7's abstention precision (0.806) and
   over-abstention rate (0.150) without reintroducing v7's overclaiming.

This is off-machine work (Kaggle QLoRA; no training runs locally). The intact arithmetic wall
(0/565 every adapter) is expected and unchanged — it stays the verifier's job.

## Status

v7 selected as the current best checkpoint on calibration; v8/v9 rejected. No weights, keys, or
private prompts published. The independent-review and contamination-control gaps in
[HOLDOUT.md](HOLDOUT.md) remain open, so these are internal pilot numbers, not a cleared gate or a
general program-understanding claim.
