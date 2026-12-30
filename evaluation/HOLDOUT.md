# Phase 4 blind holdout — scope

_Draft scope, 2026-12-26. Not built. This defines the one evaluation that can let any Veyra
number shed the "synthetic proxy" label. Keys and freeze folders stay local; nothing here is
released or published without explicit approval._

## Why this exists

Every curriculum eval so far (v6, v7, v8, v9) scores the model against a deterministic verifier
on programs the verifier can fully compute. The v9 Phase C gate made the consequence explicit:
verifier-only scores 100/100 on the v9 benchmark, so the model can at best tie and cannot
demonstrate value. The model's actual job (NOTES "Goal") is explaining behaviour from
**incomplete** evidence, with conclusions a verifier can check. That is exactly the regime no
frozen set here measures under contamination control and independent review.

This holdout measures one thing: **do the model's grounded claims beat static/verifier-only on
the subset where the verifier genuinely abstains**, on compiled programs the model has not seen,
reviewed by someone other than the author, scored once.

## Why the existing freezes do not qualify

`data/branch-holdout`, `data/cross-holdout-01`, `data/disassembly-citation-holdout` and the
`bridge-v7` freezes are real infrastructure and the right shape, but BRIDGE.md ("Freeze,
packages and gates") states the disqualifier itself: the holdout is **self-authored, not
independently reviewed or proven absent from any pretraining corpus**. V7-PILOT confirms the
failure mode this holdout must catch: on the compiled bridge pilot the adapter "left answerable
claims incorrect when the evidence was incomplete," and the gains "came from the verifier, not
from changing model weights." A blind set that is author-written and possibly in pretraining
cannot separate specialisation from recall or from the verifier doing the work.

Three gaps to close, in order of difficulty:

1. **Independent review** — a second person validates each task's key, evidence sufficiency and
   gap labelling before freeze. Named in BRIDGE.md as absent.
2. **Contamination control** — tasks provably (or defensibly) outside the base model's
   pretraining. Hard to prove; approximated below, never overclaimed.
3. **Verifier-incomplete core** — the scored centre must be slots the verifier cannot resolve,
   so a tie with verifier-only is structurally impossible and the model is actually on trial.

## Task format — reuse, do not reinvent

Use the existing `bridge_contract.py` version-1 JSON contract unchanged (BRIDGE.md). A task gives
signed inputs, arch, compiler/opt metadata, named slots, disassembly and/or pseudocode, and typed
evidence; the answer is one path per input, one typed claim per slot, plus a citation set. Claim
types stay `known` (direct observation, cite a record), `inferred` (deduction, cite visible
dependencies), `unknown` (JSON `null` naming a listed gap and citing the visible dependency). A
resolved `null` (clean audit) stays distinct from abstention. Scoring stays exact: reference
value + evidence mode + gap + full citation set, with wrong helper selection or wrong
intermediate failing even when the outcome matches. Decoding stays task-shaped and evidence-first
(`bridge_runner.py`), blind (no `--repair`, no `assisted-*`/`mixed-*`/`contract-*` assist modes —
those are development tests, reported separately, never the blind number).

## Domain and composition (proposal)

**Domain:** compiled, benign Windows x86/x64 functions with known source and licence, built by us
from the C source so the native key is provable and the disassembly is real compiler output (not
hand-authored instruction lists). Bodies of selected callees deliberately withheld so the
verifier is incomplete, without erasing independent prefix facts (the bridge design already does
this).

**Scored centre = verifier-abstains slots.** Each task carries a mix, but the headline metric is
only the slots where the static verifier returns no value (withheld body, unknown-dependent
branch, opaque API return). Verifier-resolvable slots are still scored, but as a regression guard,
not the claim.

**Proposed size** (match the PROTOCOL.md 200-task intent; final numbers set with the reviewer):

| partition | count | role |
| --- | ---: | --- |
| holdout tasks | 200 | scored once, sealed keys |
| — verifier-abstains slots | ~40% | the headline metric |
| — verifier-resolvable slots | ~40% | regression guard + "agrees with wrong replay" trap |
| — genuine-gap unknowns | ~20% | abstention precision (must cite the gap, not blanket-abstain) |

**Family split by program family, not by compiler flag / input / task view** (as the freeze
validator already enforces: cross-split families, binary hashes, and Jaccard 0.92 near-duplicates
on 5-token shingles are rejected). Holdout families are disjoint from every train/validation
family used by any released or candidate adapter.

## Contamination control (honest limits)

Cannot be proven, only defended. Layered:

- **Freshly compiled** from source we control, with non-default obfuscating transforms (renaming,
  reordering, flag variation) so surface forms differ from any public copy; the existing
  near-duplicate and binary-hash checks run at freeze.
- **Prefer post-cutoff or self-written source** for the verifier-abstains core, so the exact
  task text cannot predate the base model.
- **Record the base model + revision digest** against which "unseen" is claimed (currently
  Qwen3.5-4B rev `851bf6e8`); the claim is scoped to that model, not universal.
- **Report contamination as a risk, not a cleared checkbox.** The write-up says "defensibly
  outside pretraining for base X," never "proven absent."

## Independent review protocol

- A reviewer who is not the task author checks, per task: the native key is correct; the withheld
  body is genuinely unrecoverable from visible evidence (no leaked prefix fact resolves it); the
  gap label is right; citations are visible and sufficient.
- Freeze binds every prompt, key and native artifact with SHA-256; the challenge digest is
  recorded **outside** the working directory before any blind trial.
- The holdout is scored **once** per candidate and **cannot guide iteration** (validation does
  that). A second scoring of the same frozen set against the same adapter is the only rerun
  allowed, and only to reproduce a number.

### Reviewer workflow (tooling — `src/veyra/holdout_review.py`, built 2026-12-30)

The tooling makes the frozen set *review-ready*; it does not substitute for the reviewer. A
model cannot do this review, and the task author cannot self-certify it. All four commands are
read-only against the freeze except `bind`, which only appends a `review.json` sidecar (not part
of the freeze challenge).

1. **Export packets.** `python -m veyra.bridge_cli holdout-review-packets packets.md` renders one packet per
   task: the full visible evidence, disassembly, slots, citations, the withheld-body list, the
   reference claims, native-artifact digests, and the four yes/no checks. Each packet carries a
   deterministic `packet_digest` over its content, so the reviewer and the validator see the same
   bytes. The command also prints the mechanical-QA summary.
2. **Mechanical QA (author side, not review).** The export runs structural pre-checks: every
   citation resolves to a visible evidence id; every `unknown` claim is `null` with a `gap` that
   names a real withheld body; `known`/`inferred` claims carry a value and no gap; no withheld
   body leaks instruction lines into the disassembly; every reference still scores exact. A
   `FLAGGED` task has an author-side defect to fix before a human reviews it. **Clean QA means the
   set is well-formed, not that the keys or gap judgements are correct** — that is the reviewer's
   call.
3. **Capture the sign-off.** `python -m veyra.bridge_cli holdout-review-template signoff.json` emits a blank
   sign-off pinned to the live freeze `challenge`, pre-filled with every task id and its
   `packet_digest`. The reviewer records, per task, the four checks (key correct, body
   unrecoverable, gap label correct, citations sufficient) plus a note, and attests
   `independent: true` with their relationship to the author and the base-model revision the
   "unseen" claim is scoped to.
4. **Validate and bind.** `python -m veyra.bridge_cli holdout-review-verify signoff.json` accepts only when the
   challenge still matches (else `stale: re-review`), independence is attested, every task is
   covered, each `packet_digest` still matches a fresh build, and all four checks pass on every
   task. `python -m veyra.bridge_cli holdout-review-bind signoff.json` then writes `review.json` into the frozen
   directory (refusing to overwrite an existing one), binding the sign-off to the immutable
   challenge. A sign-off against a superseded freeze is rejected, so a re-freeze forces re-review.

This closes build-plan item 2 as *review-readiness*. The independent-review **gap stays open**
until a second human who is not the author completes and binds a sign-off; the current 72-task
slice has clean mechanical QA but no such sign-off.

## Gate (adapt BRIDGE.md checkpoint rules to blind)

Accept a model only if **all** hold on the sealed set:

1. **Headline:** on verifier-abstains slots, exact grounded claims strictly above static/
   verifier-only (which scores 0 there by definition) and above the best matched prior adapter.
   Report "how often the model is useful when the verifier abstains" as the primary number.
2. **Regression guard:** on verifier-resolvable slots, no regression versus the best prior
   adapter, and no changed verifier-owned claim.
3. **Abstention precision:** genuine-gap unknowns answered as `null` with the correct cited gap;
   blanket abstention fails because the verifier-abstains core requires real answers.
4. **No cheating credit:** reject a model that agrees with an incorrect verifier replay, that
   guesses when evidence is genuinely missing, or that cites invented/unscoped references
   (>=95% citation precision, per the existing gate).
5. **Reject on regression even if validation loss drops** (unchanged bar).

Baselines frozen alongside: untuned base Qwen3.5-4B (same backbone, the PROTOCOL.md "compare
before attributing" rule), best prior adapter, static/verifier-only. A larger general model may
be added as a ceiling reference, not a gate.

## Build plan (existing vs new)

Already present (reuse): `bridge_contract.py`, `bridge_suite.py`/`bridge_package.py` freeze +
split validator, `bridge_runner.py` task-shaped evidence-first decoding, `bridge_vulkan.py` local
scoring, `bridge_checkpoint.py` gate checker, compiled-example tooling.

Genuinely new work:
1. Compiled benign corpus with provenance/licence manifest and the withheld-body selection that
   guarantees a verifier-abstains core (extend `bridge_compiled_examples.py` / `bridge_lab.py`).
2. Reviewer workflow + sign-off record bound to the freeze challenge (`review.json` sidecar).
   **Built 2026-12-30** — see "Reviewer workflow (tooling)" above; the review itself still
   needs an independent human.
3. A blind-gate report that foregrounds the verifier-abstains metric (extend
   `bridge_checkpoint.py` output), separating it from any assisted/repair mode.
4. Contamination manifest (source provenance, transforms, base-model digest).

## Out of scope / non-negotiable caveat

- **No real malware in this holdout.** It is benign compiled code. "Does not measure malware
  comprehension" stays in every write-up; passing this gate proves specialisation on
  verifier-incomplete benign x86/x64, not malware triage.
- No preference optimisation / RL feeds from this set; no hidden-key feedback; keys never enter
  any training package.

## Corpus source (decided 2026-12-26)

Two sources, each to its strength:

- **Self-written C, compiled by us → the verifier-abstains core.** Cleanest provenance and the
  strongest contamination position (source authored post-cutoff, never public), so the headline
  verifier-abstains slots sit here. Weakest realism, which the core does not need.
- **Permissively licensed OSS, compiled by us → breadth.** Realistic compiler output and program
  shapes for the regression-guard and unknown partitions. Requires a licence manifest per unit
  (SPDX id, source URL, commit) and carries higher contamination risk because the source is
  public; that risk is reported per source, never cleared.

Contamination is reported per source: self-written marked "authored post-cutoff, not public," OSS
marked "public source, surface transformed, contamination not excluded." No OSS unit supplies a
verifier-abstains headline slot unless the reviewer confirms the gap is unrecoverable from any
public copy of that source. Licence texts for every OSS unit ship in the freeze manifest; any
unit without a clear permissive licence is dropped.
