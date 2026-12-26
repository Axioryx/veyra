# OSS-breadth scope (Phase 4 holdout)

Status: scoping only, 2026-12-27. No code written, no corpus pulled. This records what
adding third-party open-source code to the verifier-abstains holdout would actually
require, what it buys, and the decisions that are the user's to make before any build.

## Why consider it at all

The self-written holdout is at its honest stopping point: 24 families / 72 tasks, every
distinct DAG shape the spec path expresses, each high-value shape with >=2 independent
programs (challenge `2f3ba795`). The one objection it cannot answer by itself: *every
fixture was written by us, to one spec, with one harness, one arithmetic idiom and one
naming style; maybe a trained model keys on that style rather than reasoning about the
dependency graph.* OSS code from many authors and toolchains is the external-validity
answer to that objection, and only that objection. It does **not** add topological
breadth (self-written already covers the shapes) and it is not free of its own validity
threat (memorization, below).

## What the current pipeline already gives us for free

The scoring, abstention and guard chain is family-agnostic. Nothing below changes for OSS:

- Body withholding: `_listing_evidence(listing, withheld)` blanks a callee body to
  `[function body withheld]` ([bridge_lab.py:328](src/veyra/bridge_lab.py:328)).
- Slot -> unknown mapping: a slot abstains iff the withheld symbol is in its `supports`
  ([bridge_lab.py:426](src/veyra/bridge_lab.py:426)); gap cited as `body.<symbol>`.
- Scoring: `score_case` (bridge_contract), known/inferred/unknown with citations.
- Guards, all iterating over `HOLDOUT_FIXTURES` / `_VIEWS`:
  `_discrimination` (over-abstention fails every view; overclaim penalised on every
  abstain view; each abstain view keeps >=1 abstained and >=1 preserved slot)
  ([holdout_lab.py:782](src/veyra/holdout_lab.py:782)); `_source_contamination` vs the
  shipped suite ([holdout_lab.py:853](src/veyra/holdout_lab.py:853)); `_intra_holdout`
  near-dup, threshold 0.92 ([holdout_lab.py:823](src/veyra/holdout_lab.py:823));
  `check_split_leakage`; `freeze_holdout` manifest + challenge hash
  ([holdout_lab.py:874](src/veyra/holdout_lab.py:874)).

## What is hand-authored per fixture today — the OSS blockers

Four artifacts are written by hand for each family now, and each is a decision for OSS:

1. **An independent Python oracle** (`fixture.oracle(x)`). It is *not* the source of
   reference labels — native records are — it is a cross-check guard: native output must
   equal the oracle or the freeze raises ([bridge_lab.py:198](src/veyra/bridge_lab.py:198),
   comment [bridge_lab.py:78](src/veyra/bridge_lab.py:78)). For arbitrary OSS there is no
   oracle unless we reimplement the function independently.
2. **`_SlotSpec.supports`** — which callee each slot depends on
   ([bridge_lab.py:40](src/veyra/bridge_lab.py:40)). Hand-wired now; would be derived from
   the OSS call graph.
3. **A harness-conformant C fixture.** The driver takes one `int32` input per line and
   prints `[input, fields..., result]`; helpers are `static __attribute__((noipa))
   int32_t`; everything is deterministic, side-effect-free, bounded, no I/O.
4. **`_VIEWS` entries + layout prose** — which body to withhold per view.

## The shape constraint (the crux)

The harness is a single-`int32`-in / `int32`-fields-out pure-integer pipeline of
`noipa int32_t` helpers. Real OSS functions almost never match that signature. So "OSS
breadth" splits into two very different efforts:

### Option A — harness-conformant OSS (bounded, modest validity)

Mine permissive OSS for pure integer functions that already fit, or trivially wrap into,
the one-int pipeline: integer hash finalizers (e.g. murmur `fmix`, xxh avalanche),
bit-manipulation helpers, CRC/checksum step functions, fixed-point ops, truncated PRNG
step functions (xorshift, splitmix, PCG step). Reuses the *entire* existing chain. We
still author an independent oracle (reimplement from the algorithm, not copy the bytes)
and derive `supports` from the call structure.

- Buys: author/idiom diversity *in the helper bodies* — does abstention/selection survive
  arithmetic we did not write.
- Does not buy: topological breadth; messy real control/data flow (loops, pointers,
  structs). Those are exactly what the harness cannot express.
- New code is small: the license/provenance tooling and the memorization guard (below).
  Oracle + supports are authored per function, same as today.

### Option B — shape-general OSS (large, strong validity, separate project)

Extend the harness to real signatures: multiple args, pointers/buffers, structs, loops
with data-dependent trip counts. This needs new ABI wiring, new fact kinds, automatic
call-graph/support derivation, and it makes the oracle problem hard — you cannot cheaply
reimplement arbitrary functions, and `bridge_verify` checks claims against *recorded*
facts, it is not a symbolic evaluator ([bridge_verify.py:1](src/veyra/bridge_verify.py:1)),
so there is no engine to lean on. This is a new subsystem, not an increment.

## The OSS-specific validity threat: pretraining memorization

This holdout's whole premise is that the withheld body is *unavailable*. OSS is in the
model's pretraining corpus. If the withheld callee is a well-known function (murmur
`fmix`), the model may reconstruct it from memory and answer a slot it should abstain on —
silently converting an honest abstention task into a recall task, and *inflating* the
score in a way that looks like competence. This is the single biggest reason OSS is risky
for *this* holdout specifically. Mitigations, with their costs:

- Prefer obscure / low-popularity repos and post-cutoff commits. Hard to guarantee,
  erodes as cutoffs advance.
- Identifier renaming + light restructuring so the body is not literally recoverable. But
  this weakens the "unmodified real OSS" claim — past a point it is self-written code with
  an OSS seed, which defeats the purpose.
- **Memorization probe as a new freeze guard** (recommended): before accepting a function,
  ask a model to reconstruct the withheld body from the visible context; drop any function
  it reconstructs above a similarity threshold. This is the principled defense and it
  mirrors the suite's own "score where the verifier abstains" philosophy. It is the main
  piece of genuinely new code Option A needs.

## Licensing and provenance (enumerable, not hard)

The freeze copies each `fixture.c` into the frozen suite artifacts
([holdout_lab.py:925](src/veyra/holdout_lab.py:925)), so **OSS source is redistributed in
the build product** — license obligations attach to the artifact, not just the repo.

- Allowlist: MIT, BSD-2/BSD-3, Apache-2.0, ISC, 0BSD, zlib, Unlicense, CC0. Exclude GPL /
  LGPL / MPL / any copyleft, and no-license (default: all rights reserved).
- Per imported snippet, record: SPDX id, repo URL, commit SHA, file path, line range,
  retrieval date. Vendor the upstream LICENSE/NOTICE under `third_party/<project>/`, add an
  SPDX header to each imported `.c`, maintain an attribution manifest. Apache-2.0 requires
  NOTICE propagation into the frozen suite.

## Three distinct "leakage" checks (do not conflate)

1. Cross-split leakage — existing `check_split_leakage`, reuse as-is.
2. Contamination vs shipped + intra-holdout near-dup — existing Jaccard guards
   (threshold 0.92). OSS will sit far from our fixtures, so these pass easily, but run them.
3. Pretraining memorization — **new**, see above. This is the one that actually bites.

## Acceptance criteria (per OSS function)

- License in allowlist; provenance recorded; LICENSE/NOTICE vendored.
- Compiles under the driver harness; native output == independent oracle.
- Reference scores exact; `_discrimination` passes (over-abstention fails every view;
  overclaim penalised on every abstain view; >=1 abstained and >=1 preserved per abstain view).
- Contamination and intra-holdout Jaccard < 0.92.
- Memorization probe below the drop threshold.

## Recommended path

1. **Pilot, Option A, 8-12 functions (~24-36 tasks).** Prove the end-to-end path and the
   memorization guard before any larger corpus. Tag these as a separate `oss-*` family
   namespace so the self-written challenge hash stays independent.
2. Build only two genuinely new pieces: the license/provenance tooling and the
   memorization-probe freeze guard. Everything else is reuse.
3. Be candid in the writeup about what it buys (author/idiom diversity in bodies) and what
   it does not (topology, real control/data flow — that is Option B).

Honest caveat worth weighing before committing effort: within the current harness, Option A
buys mainly a rebuttal to "your fixtures are all self-written," and the memorization risk
partly blunts even that. If the goal is maximal credibility per unit effort, the
independent-reviewer + sealed-key protocol and the score-once report may rank above OSS-A.
Option B is where the large external-validity gain lives, and it is a project of its own.

## Open decisions for the user

- A (harness-conformant now) vs B (shape-general, separate project) vs defer OSS in favour
  of the reviewer/score-once work.
- If A: unmodified OSS (max fidelity, max memorization risk) vs light transformation
  (lower risk, weaker "real code" claim).
- Memorization probe: which model(s) to probe with, and the similarity threshold to drop on.
