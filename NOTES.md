# Veyra — state, diagnosis and v8/v9 plan

_Working notes. Status as of 2026-12-26. Keep updated before compaction/breaks._

## Goal (honest restatement)

A specialised, local-first, open-weight model that explains unfamiliar Windows x86/x64
behaviour from **incomplete** evidence, with conclusions a verifier can check. Everything
shipped so far is a **proxy**: synthetic/self-authored benign arithmetic programs. No real
malware, no independently reviewed holdout, no released weights. Repeated caveat in every
eval doc — "these scores do not measure malware comprehension" — is accurate and must stay.

## What exists today

- Workbench CLI (import → SQLite case lifecycle → static disassembly verifier → loopback LLM
  draft → reviewed dataset export). Deterministic verifier is the strongest component.
- Benchmarks: Veyra-Bench pilot, Veyra-Temporal, state tracking, cross-function, branch,
  behaviour, v6 synthetic curriculum (400 tasks), v7 hybrid/compiled "bridge" pipeline.
- Adapters v2–v7 (QLoRA on Qwen3.5-4B, Kaggle T4). None released. v7 failed its gate.
- Site (Eleventy → GitHub Pages) deployed and current. CI (Pages) works.

## Evidence of the core problem

- v6 full: complete sequences **4/80**; individual writes **319/864**; direction+write right
  on **65/80** sequences but "usually missed at least one register value."
- v7 gate: exactly-correct **known** claims **0** (needs ≥12); unknowns fine (60/49).
  → The model over-abstains / drops recoverable facts under incomplete evidence.
- Second-helper omission **2/20** vs first-helper **20/20** (must *compute* a visible return).
- Trace audits: accepted **all 12 corrupted** traces (0 detection) and all 8 clean.
- Static-only solves **20/20** operands where the best adapter gets ~1/20. The verifier beats
  the model on arithmetic everywhere it is defined.
- Untuned Qwen on the **evidence-interpretation** task: **31/40** holdout, 14/20 pairs — i.e.
  the model is already decent at the job we are *not* training it for.

## What we are doing wrong (ranked by leverage)

1. **No reasoning / process supervision — the biggest error.**
   Training targets are bare final JSON (e.g. `{"returns":[...],"result":-294552940}`) with
   `enable_thinking=False`. A 4B model is asked to perform ~30 chained signed-32-bit ops and
   track multiple registers in a single forward pass with no scratchpad. The measured failure
   (direction right, one register value wrong) is the textbook no-CoT arithmetic failure, not a
   program-understanding failure. See `training/veyra_branch_colab.ipynb` cell
   `settings-and-encoding` (`encode_example`, supervises only `messages[-1]`).

2. **Wrong division of labour.** We train the model to compete with the verifier at arithmetic
   (its strength) instead of at selection/abstention/explanation (the model's strength, where
   untuned Qwen already scores 31/40). The verifier already computes every intermediate value;
   the model should consume that, not reproduce it.

3. **Selective abstention not trained.** The named v7 failure. Corpus does not systematically
   pair recoverable + unrecoverable claims *within one path* and reward "support what you can,
   abstain only on the specific gap, cite it." The `bridge *-missing` / `mixed-remainder` modes
   model this but are not the training target.

4. **Corruption detection untrained.** 3/5 audits perturbed, but near-miss hard negatives and a
   supervised "recompute to find first_error" trace are missing → rubber-stamping.

5. **Optimising a proxy with no real test.** No Veyra-Bench 200-task set, no frozen blind
   holdout, no corpus provenance. v8..vN could hit 100% synthetic and prove nothing.

6. **Slow, blind iteration loop.** `eval_strategy='no'`; checkpoint selection is offline
   (download → GGUF → llama.cpp Vulkan → score). No early-kill. No `warmup`. Primary metric is
   all-or-nothing exact sequence, which compounds (1) by punishing a single slip.

7. **Repo hygiene / reproducibility.** 18 of 57 `src/veyra/*.py` (all `bridge_*`, all
   `hybrid_*`) + `BRIDGE.md` + 9 bridge/hybrid tests + `preflight_bridge.py` are **uncommitted**.
   Verified: `origin/main` is self-consistent — the committed `cli.py` does not import these, so
   the CLI and the **v6** curriculum reproduce from a fresh clone. But the public **v7** numbers
   (V7-PILOT.md is public) are produced by this unpublished code, so v7 is not reproducible from
   the repo. No dataset release/tag. **Commit-ordering constraint:** the *locally modified*
   `cli.py` now imports `hybrid_bench`/`hybrid_corpus`, so committing `cli.py` without the
   `hybrid_*` modules would break `import veyra.cli` — they must land together.
   (Corrected: there are **no** tracked docs linking `BRIDGE.md`/`bridge_*`, so the earlier
   "broken links / 404 on GitHub" concern was unfounded.)

## Verified checks (2026-12-25)

- `ruff check .` clean. `pytest`: **399 passed, 3 skipped, 1 failed**.
- The 1 failure — `test_recovery_distinct_from_unsupported_guess`
  (`tests/test_state_bench.py:83`) — is in the uncommitted state-lab work. It asserts
  `fallback.unsupported == recovered == 4` but gets 0: the improved verifier (the `push rdi` /
  caller fix) now *computes* a path the fixture assumed was unsupported, so `view=='forward'`
  no longer counts it as a fallback. Stale test vs improved verifier, or a real regression —
  **author's intent call; left for decision, not silently rewritten.**

## Phase 1 built (2026-12-25)

- `src/veyra/curriculum_cot.py` — v8 generator. Same questions as v6 (identical rng stream,
  byte-for-byte), adds an ordered numeric `work` trace **only** to the hidden-computation
  categories (`calls`, `missing`, `audit`); `arithmetic`/`registers`/`sequence`/`branch` keep
  the v6 target (already stepwise or trivial). `work` is derived from the verifier's own
  `_trace` and asserted to reconstruct the exact v6 answer (no fabricated reasoning).
- Validated: 400/400 rows parse; stripping `work` reproduces the v6 answer **byte-identically**
  (0 mismatches) so every existing scorer is unaffected; worst row 1460 chars (was 2220 before
  compacting) — safe inside the 2048-token cap, pending the real Kaggle preflight token count.
  ruff clean.
- NOT yet done: pydantic answer-schema + `score_curriculum` change to carry/ignore `work` under
  constrained-decoding eval (free-decode eval is the cleaner path for CoT — Phase 3); the v8
  train/val ZIP + manifest; any training run (Phase 5, Kaggle, gated).

## The fix — v8 design

**Thesis:** stop training the model to be a calculator. Train it to (a) emit a *checkable
reasoning trace* and (b) do *selective abstention + claim selection + citation* on
verifier-produced evidence. Let the verifier own arithmetic.

- **Process-supervised targets.** Regenerate every corpus answer as: step-by-step register
  updates (op → operands → wrapped result), then the final JSON. The verifier already produces
  this trace — reuse it as the supervised CoT. Train with reasoning *on*.
- **Evidence-assist as the primary format.** Make `evidence-isolated` / `mixed-remainder` the
  main training distribution: model receives static facts + remaining slots, selects values,
  cites visible IDs, abstains per-gap. Keep a minority of raw-listing tasks only as a control.
- **Abstention curriculum.** Every hard path carries both recoverable and unrecoverable slots;
  score partial support and gap-only abstention separately; penalise both over- and
  under-abstention.
- **Hard-negative audits.** Perturbations that differ by one op/one bit; supervise first_error
  localisation with the recompute trace.
- **Training knobs.** add `warmup_ratio≈0.03`; try `rank 32`; 2 epochs with the CoT corpus;
  in-notebook periodic exact-match eval on a tiny frozen gate each `save_steps`, log
  exact-sequence accuracy (not just loss) so bad runs die early. Consider Qwen3-8B QLoRA on T4
  (config `configs/training.json` already targets 8B) once the CoT corpus is stable.
- **Acceptance gate (unchanged bar, see `evaluation/BRIDGE.md` checkpoint rules).** Select on
  exact cited paths on held-out dev families; reject on regression even if val loss drops;
  require gains over both the best prior adapter AND static/verifier-only on the intersection.

## To-do (phased)

### Phase 0 — hygiene & reproducibility (fast, do first)
- [x] `ruff check` clean; `pytest` 399 passed / 3 skipped / 1 failed (recorded above).
- [ ] Decide what of the bridge + hybrid layer (18 files + `BRIDGE.md` + 9 tests +
      `preflight_bridge.py`) is public; commit `hybrid_*` **with** `cli.py` (import constraint).
      — gated: needs explicit commit approval.
- [ ] Decide the failing state-bench test: update the stale expectation, or treat as a real
      verifier regression. — author intent.
- [ ] Tag the v6/v7 input ZIPs as a dataset release with manifest SHA-256s. — gated (push).
- [x] (No README/site link fixes needed — no tracked doc links the unpublished files.)

### Phase 1 — process supervision (biggest lever)
- [x] Verifier-trace CoT emitter + v8 generator (`curriculum_cot.py`); validated vs v6.
- [x] v8 train/val/manifest package builder (`curriculum_cot_archive.py`) — native-checked
      (work stripped for the x86 check), byte-reproducible ZIP, per-split SHA-256, disjoint
      families. Built: 10000 train + 1000 val rows, 680 KB, worst assistant target 400 chars.
      CLI: `veyra dataset build-curriculum-cot`, `veyra train validate-curriculum-cot`.
- [x] v8 eval path (`curriculum_cot_bench.py`) — CoT-aware constrained-decoding schemas
      (`work` the first field so the trace precedes the answer), work-tolerant scoring reusing
      every v6 metric, plus a `self_consistent` diagnostic (does the stated answer follow from
      the model's own work?). Frozen v6 scorer left untouched. CLI: `veyra benchmark
      curriculum-cot freeze|run|score`. 5 tests in `tests/test_curriculum_cot.py`.
- [x] Wire v8 into the Kaggle notebook (train on `train.jsonl` with reasoning-on targets;
      bump eval `max_output_tokens` for the work trace) and run the preflight token count.
      Trained on Kaggle T4 x2, Save & Run All, ~3h55m, clean exit. 10000 ex / 2 epochs /
      5000 steps, batch 1 x grad-accum 4; LoRA 0.71% params; max_tokens train 714 / val 666.
- [x] Train; re-score locally (Vulkan, 680M, temp 0, 400 tasks, ~67 min). Converted PEFT
      adapter -> `data/v8/kaggle/veyra_curriculum_cot_v8-f32.gguf` with the vendored
      `convert_lora_to_gguf.py --base .../convert/base --outtype f32`. Result below.

#### v8 result (2026-12-25) — frozen 400-task benchmark `e11b4c7c…`, work stripped

| category (exact/tasks) | base 4B | v6-full | v8 | v8−v6 |
| --- | ---: | ---: | ---: | ---: |
| arithmetic | 12/80 | 36/80 | 39/80 | +3 |
| registers | 0/80 | 11/80 | 9/80 | −2 |
| sequence | 0/80 | 4/80 | 7/80 | +3 |
| branch | 20/60 | 60/60 | 60/60 | 0 |
| calls | 0/40 | 3/40 | 4/40 | +1 |
| missing | 0/40 | 22/40 | 21/40 | −1 |
| audit | 0/20 | 8/20 | **18/20** | **+10** |
| overall | 32/400 | 144/400 | 158/400 | +14 |

Baseline = v6-full adapter on the matching 400-task "values-first" benchmark
(`data/v6/values-first/veyra-v6-full/score.json`), same category split — the nearest
same-structure documented baseline. No v7 curriculum score exists (v7 is the separate
bridge/hybrid suite). Predictions `data/v8/curriculum-cot-pred-v8.json`, score
`scratchpad/v8_score.json`.

Process-supervision diagnostics (100 hidden-computation tasks): `self_consistent` 99/100,
`unsupported_returns` 0, `unnecessary_abstentions` 0, `wrong_at_equality` 3/28,
`correct_writes` 358/864.

**Read (confirmed):** the gain over v6-full is concentrated almost entirely in `audit`
(8→18, +125%); every other category is flat within ±3 (noise at n=40–80). Near-perfect
self-consistency.
**Read (inference):** the work trace made the model good at checking a claimed trace and
locating its first error, and at answering faithfully from its own reasoning — i.e. faithful
audit/selection/abstention. It did **not** move `calls` (10%) or the long-chain
`registers`/`sequence`, which is exactly the many-op signed arithmetic the verifier is meant
to own, not the model.
**Not tested:** single run, temp 0, no seed-variance bars; v6-full baseline predates the
`self_consistent` diagnostic (v8-standalone there); no v7 head-to-head; synthetic authored
programs only — these scores do not measure malware comprehension.

### v9 direction — route the arithmetic to the verifier (not more CoT)

The v8 shape says the remaining lever is **not** longer/better CoT. Audit jumped and
self-consistency is ~1.0, but `calls`/`registers`/`sequence` stayed flat: when the model
shows work it is self-consistent, so its errors live in the *arithmetic inside the trace*
(`correct_writes` 358/864), not in the work→answer link. More CoT would make it narrate the
same wrong sums more faithfully. So v9 should stop asking the 4B to be the calculator:

- [x] **Symbolic-route target (verifier resolves).** For `calls`/`missing` the model emits a
      per-body route (`{"regs":{reg:source}}` with source in `input`/`@first`/`@second`, or
      `null` to abstain) instead of a number; the verifier (`_trace`) resolves every value.
      Exact-match = `resolve(route) == v6 answer`. (Design correction vs the original bullet:
      no live step-oracle at inference — the model emits the whole symbolic binding in one
      pass and the scorer resolves it, which is simpler and keeps decoding constrained.)
- [x] **Abstain-or-route, not guess.** A body whose source resolves to `null` makes the whole
      body `null` (nulls propagate), so an unsupported guess is **structurally impossible**:
      the only failure modes are over-abstention and mis-binding. Demonstrated by the
      routed-over-gap test (`routed_over_gap=1`, `unsupported=0`, exact unchanged).
- [x] **Keep audit as the comprehension signal.** `audit` can't truly route (locating
      `first_error` needs the correct trace), so it **keeps the v8 process-supervised target**;
      `audit` + `self_consistent` stay the v9 acceptance signal for "understands the trace",
      separate from arithmetic exactness (verifier-owned once routed).
      `arithmetic`/`registers`/`sequence`/`branch` carry no model decision → verifier-
      dispatched, not emitted as training rows (so v9 benchmark is 100, not 400).
- [ ] Only after a v9 result: decide Qwen3-8B backbone (open gate 3). v8 evidence says
      backbone size is not the current bottleneck; the arithmetic-ownership split is.

#### v9 corpus built (2026-12-25) — committed `fdccaf7`, pushed to origin/main

- `src/veyra/curriculum_route.py` — generator/resolver. Iterates every v6 category preserving
  the exact rng stream + `seen` set (questions byte-identical to v6); emits only `MODEL =
  (calls, missing, audit)` rows; `ROUTED = (calls, missing)` get symbolic routes, `audit` gets
  the v8 `work`+answer target. Asserts each route rebuilds the v6 answer.
- `src/veyra/curriculum_route_bench.py` — `freeze`/`run`/`score`, local 100-row pydantic
  schemas (`_SIZE=100`), constrained-decoding source literals, route-resolving scorer with
  `bodies/abstained/over_abstention/routed_over_gap/unsupported/mis_bound` + `self_consistent`.
- `src/veyra/curriculum_route_archive.py` — native-checked (routes resolved before the x86
  check), byte-reproducible train/val ZIP, per-split SHA-256, disjoint families.
- CLI: `veyra dataset build-curriculum-route`, `veyra train validate-curriculum-route`,
  `veyra benchmark curriculum-route freeze|run|score`. 5 tests in
  `tests/test_curriculum_route.py`.
- Verified: benchmark 100 / validation 250 / train 2500 all reduce byte-for-byte to v6
  answers; worst target 153 chars; two archive builds byte-identical; native x86 check passes;
  `ruff` clean; `pytest -q` 410 passed / 3 skipped. **NOT yet done:** notebook wiring,
  preflight token count, training, local score.

#### v9 trained + scored (2026-12-26) — frozen 100-task benchmark `62224c90…`

Kaggle T4 x2 run, ~1h08m, clean exit. 2500 train (audit500/calls1000/missing1000, sha
`08d4e07b`) / 250 val (sha `96b79cb3`), excluded challenge `62224c90`, r16/α32, train_loss
0.0167 / val_loss 0.0090 (teacher-forced CE, not accuracy). Adapter converted PEFT→GGUF f32
(`data/v9/kaggle/veyra_curriculum_route_v9-f32.gguf`, 496 tensors), served under llama.cpp
b12977 Vulkan (680M) as `--lora` over base Qwen3.5-4B Q4_K_M, temp 0, seed 42, strict
json_schema. Predictions `scratchpad/v9_pred.json`, score `scratchpad/v9_score.json`.

| category (exact/tasks) | v9 |
| --- | ---: |
| calls (routed) | **40/40** |
| missing (routed) | **40/40** |
| audit (process-sup.) | 10/20 |
| overall | **90/100** |

Routing diagnostics: `bodies` 140, `abstained` 100, `over_abstention` 0, `mis_bound` 0,
`routed_over_gap` 0, **`unsupported` 0**, `self_consistent` 20/20.

**Read (confirmed):** the routing thesis holds. Every routed arithmetic task (calls+missing,
80/80) is exact, with `unsupported`/`over_abstention`/`mis_bound`/`routed_over_gap` all 0 —
the model emits only the symbolic binding and the verifier resolves every number, so an
unsupported guess is structurally impossible and none occurred. This is the many-op signed
arithmetic that v8 could not do (v8 calls 4/40, missing 21/40 on its 400-task set); moving it
off the model closes that gap to 100%.
**Read (confirmed):** the residual is audit, the one category still doing in-model numeric
reasoning (locating `first_error` needs the correct trace, so it can't route). 10/20 exact.
Breakdown over the 20: 8 clean traces, 12 with a planted error. Clean passed 8/8 (perfect
specificity, zero false alarms); planted errors caught only 2/12 (both of those exact on
`first_error`+`correct_value`). All 10 misses are buggy traces the model declared clean
(`first_error=None`) — conservative under-detection, not fabrication. Self-consistency 20/20.
**Read (inference):** v9 audit recall on planted bugs (2/12 ≈ 17%) is the bottleneck; the
model's own arithmetic inside the audit trace is still the weak link, consistent with the v8
`correct_writes` 358/864 read. The fix lever is the same one v9 applied to calls/missing
(route the arithmetic), which audit's current target does not do.
**Not tested:** single run, temp 0, no seed-variance bars; Q4_K_M base + f32 LoRA (not fp16);
`enable_thinking=false` required at inference to match training (thinking-on left content
empty at the 768-token cap — see below); synthetic authored programs only, so these scores do
not measure malware comprehension. **Decision gate (Phase C) not yet run — needs sign-off.**

Inference note: the adapter trains with `thinking=false`; Qwen3.5 defaults thinking on under
llama-server, which spent the whole token budget in the reasoning channel and returned empty
`content` (finish_reason=length, 768 tok, 0 chars). Launch with `--chat-template-kwargs
'{"enable_thinking":false}'` (or `--reasoning off`). With it, v9-000 returns the correct route
in 21 tokens, finish_reason=stop.

#### v9 Phase C decision gate (2026-12-26) — NOT ACCEPTED

Gate (L122-124, L335-337): gains over **both** the best prior adapter **and**
static/verifier-only on the intersection; reject on regression even if val loss drops.

Intersection = the three v9 categories, same per-category sizes as v8's 400-task set
(calls 40 / missing 40 / audit 20). Verifier-only ceiling computed by feeding the
deterministic ground-truth routes/answers through the scorer (`scratchpad/v9_oracle_pred.json`).

| category | v8 (prior) | v9 | verifier-only | v9 vs v8 | v9 vs verifier |
| --- | ---: | ---: | ---: | ---: | ---: |
| calls | 4/40 | 40/40 | 40/40 | +36 | tie |
| missing | 21/40 | 40/40 | 40/40 | +19 | tie |
| audit | 18/20 | 10/20 | 20/20 | **−8** | **−10** |
| overall | 43/100 | 90/100 | 100/100 | +47 | −10 |

(v8 numbers from the recorded v8 table above, challenge `e11b4c7c`; v9 `62224c90`. Same
generator families and category sizes, different frozen draw.)

**Verdict: v9 fails the strict gate on two independent counts.**
1. **Regression vs prior adapter.** audit 18→10 (−8). The v9 train mix diluted audit to ~20%
   (calls/missing/audit = 10/10/5) to buy calls/missing, and audit recall paid for it (planted
   errors caught 2/12). The gate rejects on regression even though overall rose and val loss fell.
2. **No gain over static/verifier-only.** The verifier-only ceiling is 100/100: every task is
   inside the verifier's exactly-computable domain by construction, so the model ties on the two
   routed categories (both at the 40/40 ceiling) and loses on audit. No category where the model
   beats the verifier — the benchmark cannot show model value over the verifier, by design
   (confirms L30-31: "the verifier beats the model on arithmetic everywhere it is defined").

**What v9 did establish (separate from the gate):** the routing architecture is sound and safe.
80/80 routed exact, `unsupported`/`over_abstention`/`mis_bound`/`routed_over_gap` all 0 — "model
emits the symbolic binding, verifier resolves every number" works and is structurally incapable
of an unsupported guess. That validates the v9 *mechanism*, not model value over the verifier.

**Decision (honest):** HOLD v9. Do not release, do not promote to default, do not escalate to
Qwen3-8B (gate 3 stays closed — 4B is not shown to be the ceiling; the eval can't test it). Model
value is only demonstrable on tasks *outside* the verifier's exact domain (stripped/obfuscated/
novel real code) — the Phase 4 non-synthetic blind holdout, which does not exist yet. Until that
holdout exists, every curriculum score (v6/v7/v8/v9) measures the model against a verifier that
already wins on this domain. If audit stays a kept signal, a v10 would need to rebalance the mix
or route the audit arithmetic too (audit currently can't route — locating `first_error` needs the
correct trace). Pattern matches v7 (also failed its gate). Nothing released; adapter stays local.

### Phase 2 — division of labour
- [ ] Make evidence-assist/mixed-remainder the primary training format.
- [ ] Add abstention curriculum (recoverable+unrecoverable within one path) + hard-negative audits.

### Phase 3 — eval-in-loop + knobs
- [ ] In-notebook periodic exact-match gate; log sequence accuracy each save.
- [ ] `warmup_ratio`, rank 32, 2 epochs sweep; optional Qwen3-8B QLoRA trial.

### Phase 4 — real evaluation (the actual gate for any claim)
- [~] Scoped → `evaluation/HOLDOUT.md` (2026-12-26). Blind holdout reuses the `bridge_contract`
      v1 format; headline metric = exact grounded claims where the verifier abstains; closes the
      two BRIDGE.md gaps (independent review, contamination control). Source decided: self-written
      C for the verifier-abstains core + permissively licensed OSS for breadth. NOT built.
- [x] Vertical slice proven (2026-12-26). Two self-written C stage fixtures
      (`holdout-slice-fold`, `holdout-slice-sieve`) through the full bridge path →
      `src/veyra/holdout_lab.py` + `bridge_cli freeze-holdout`. Freeze lives under `data/`
      (git-ignored, so keys stay out of tree; regenerates from fixtures + module, challenge
      `415cf1c6…`). 6 cases (intact / missing-final / inversion) all score exact; overclaim on
      the withheld `stage_final` body is rejected; missing-final abstains 10/10; inversion
      recovers `final`/`result` from a recorded-result card (the verifier-abstains headline).
      Source contamination vs every shipped fixture max 0.45 Jaccard (threshold 0.92).
- [x] Scaling prerequisites done (2026-12-26), three commits on main:
      (1) `1c25094` generalized `bridge_lab._case` fact-builders — declarative `_SlotSpec` +
      optional `_Fixture.facts`; inversion role moved onto data-driven `_Fact.inversion`. New
      families now ship an oracle + C fixture + one spec tuple, no bespoke builder code. Proven
      equivalent: fold/sieve task+key bytes identical to the `415cf1c6` freeze; shipped bridge
      freeze challenge `5b1bfa4d` unchanged. Added off-template `holdout-slice-branch` (two
      independent limb helpers → per-slot abstention the cumulative chain cannot express).
      (2) `b1805ae` baked the discrimination invariant into the freeze: scored with the real
      verifier, over-abstention is 0/9 exact and overclaiming 0/5 on withheld views while the
      reference is 9/9. `_discrimination` classifies each view (intact/recover/abstain) and
      refuses any abstain view without both an abstained and a preserved slot, or where
      overclaiming is not penalised. Per-view stats in the manifest.
      (3) `718ddda` added `_intra_holdout` — family-vs-family source + task-shape near-dup guard
      (check_split_leakage only compares across splits; the holdout is one split). Observed max
      0.40 source / 0.38 shape, threshold 0.92. Negative tests confirm both new guards fire.
      Suite now 9 cases / 3 families, challenge `830e506a` (metadata-only fields do not move it).
- [~] Scale-up started (2026-12-27, `1ba838b`, local main, NOT pushed). Two new topologies the
      existing shapes cannot express, both via the spec path (oracle + C fixture + spec tuple,
      no builder code): `holdout-slice-diamond` (reconvergent — one root feeds two arms that
      reconverge into the return; withhold one arm → that arm + return abstain, root + other arm
      answerable) and `holdout-slice-sector` (subset-dependent — three independent sectors but
      the return uses sec_a/sec_b only; `missing-sector-c` preserves 15/20 slots incl. the
      return, the sharpest anti-over-abstention case). Holdout now 15 tasks / 5 families, view
      kinds abstain 8 / intact 5 / recover 2, challenge `35189f32`. Verified: oracles match
      native (freeze cross-check), 15/15 references exact, over-abstention fails every view and
      overclaiming every abstain view, contamination-vs-shipped max 0.45, intra-holdout max 0.40.
      Remaining to ~60–100: more distinct programs per topology (fold/sieve precedent) + a few
      more DAG shapes; then OSS breadth (separate push, needs license/provenance vetting).
- [~] Scale-up second increment (2026-12-27, local main, NOT pushed). Four more families, all via
      the spec path, each a distinct dependency fingerprint (not reskins): `holdout-slice-cascade`
      (depth-4 linear chain, deeper than the 3-stage fold/sieve; `missing-cap` taints only the
      deepest stage + return, and an `inversion` view recovers both from a recorded-result card —
      the 3rd recover view); `holdout-slice-merge` (fan-in through a dedicated `combine` helper
      that takes both producer returns — withhold combine → merged+result abstain, both producers
      answerable; an intermediate-combiner topology the others lack); `holdout-slice-triad` (three
      independent limbs the return uses in full — withhold any limb → that limb+return abstain,
      other two answerable); `holdout-slice-panel` (four independent panels, return uses p0/p3
      only — `missing-p1` abstains 1/5 slots and preserves 4/5 incl. the return, the sharpest
      anti-over-abstention case yet). Holdout now **27 tasks / 9 families**, view kinds abstain 15
      / intact 9 / recover 3, challenge `c7d0a311`. Verified: ruff clean, oracles match native
      (freeze cross-check), 27/27 references exact, over-abstention fails every view and
      overclaiming every abstain view, contamination-vs-shipped max 0.28, intra-holdout max
      0.41 source / 0.38 shape (threshold 0.92). bridge_lab.py untouched → shipped bridge freeze
      unchanged. Remaining to ~60–100: same levers; then OSS breadth (separate push).
- [~] Scale-up third increment (2026-12-27, local main, NOT pushed). Five more families via the
      spec path: two new topologies + three second-programs. New topologies: `confluence` (shared
      root feeds two arms that reconverge in a dedicated `fuse` helper — diamond's shared root +
      merge's helper combiner, distinct from both; withhold fuse → fused+result abstain, root+arms
      answerable; withhold an arm → that arm+fused+result abstain) and `trellis` (two-level
      combiner tree, 6 slots — `knit_1(a,b)` then `knit_2(knit_1,c)`; withhold knit_1 → both
      combiners+result abstain, 3 generators answerable; withhold knit_2 → knit_2+result abstain,
      knit_1 answerable). Second-programs (distinct arithmetic, near-dup guarded): `cascade2`
      (2nd depth-4 chain, 4th recover view), `diamond2` (2nd reconvergent), `merge2` (fan-in with
      a 3-input `blend` combiner — distinct from merge's 2-input and triad's inline combine).
      Holdout now **42 tasks / 14 families**, view kinds abstain 24 / intact 14 / recover 4,
      challenge `db38b7f0`. Verified: ruff clean, oracles match native (freeze cross-check),
      42/42 references exact, over-abstention fails every view and overclaiming every abstain
      view, contamination-vs-shipped max 0.45, intra-holdout max 0.47 source / 0.38 shape
      (threshold 0.92). bridge_lab.py untouched.
- [~] Scale-up fourth increment (2026-12-27, local main, NOT pushed). Five more families via the
      spec path, each a dependency fingerprint not yet present (covers the distinct DAG shapes the
      spec path cleanly expresses; further self-written growth is mostly more programs per shape):
      `trident` (shared root, three arms the return consumes in full — distinct from diamond's two
      arms and triad's no-root; withhold a fork → fork+result abstain, stem+other two forks
      answerable, 10/15); `prong` (shared root, two arms, but the return uses root + live arm only
      — the idle arm is recorded yet never reaches the return; withhold idle → only idle abstains
      5/15, strongest anti-over-abstention case; withhold live → live+result abstain 10/10);
      `joist` (mixed chain+fan-in — a 2-stage chain `intake->refine` welded to an independent flat
      producer `offshoot`; withhold refine → refine+weld+result abstain 15/10; withhold offshoot →
      offshoot+weld+result abstain 15/10; the untouched arm holds either way); `braid` (two
      independent 2-stage chains converging in a `clasp` helper — distinct from trellis's
      flat-generator combiners; withhold a chain's 2nd stage → that stage+clasp+result abstain
      15/15; withhold clasp → clasp+result abstain 10/20, both chains answerable); `spire` (depth-5
      linear chain, deeper than the depth-4 cascades; `missing-crown` taints crown+result 10/20, an
      `inversion` view recovers both from a recorded-result card — 5th recover view). Holdout now
      **57 tasks / 19 families**, view kinds abstain 33 / intact 19 / recover 5, challenge
      `9099fde6`. Verified: ruff clean, oracles match native (freeze cross-check), 57/57 references
      exact, over-abstention fails every view and overclaiming every abstain view,
      contamination-vs-shipped max 0.45 (unchanged; new families all <=0.21), intra-holdout max
      0.47 source / 0.38 shape (threshold 0.92). bridge_lab.py untouched.
- [~] Scale-up fifth increment (2026-12-27, local main, NOT pushed). Five second-programs for the
      highest-value singleton shapes, so every high-value shape now has >=2 independent programs
      (defends against a model memorising one byte-pattern per structure). Distinct arithmetic and
      helper names, near-dup guarded: `prong2` (shared-root partial — anchor+spur+dormant, return
      uses anchor+spur only; missing-dormant 5/15, missing-spur 10/10), `confluence2` (helper
      reconvergence — wellspring + branch_p/branch_q into merge_pt; missing-merge 10/15,
      missing-branch-p 15/10), `trellis2` (combiner tree — mesh_1(a,b) then mesh_2(mesh_1,c);
      missing-mesh-1 15/15, missing-mesh-2 10/20), `trimerge` (3-input fan-in — three lanes into
      fold_in; missing-fold-in 10/15, missing-lane-x 15/10), `joist2` (chain+fan-in — feeder->hone
      welded to sidecar in rivet; missing-hone 15/10, missing-sidecar 15/10). Each matches its
      first-program sibling's signal exactly. Holdout now **72 tasks / 24 families**, view kinds
      abstain 43 / intact 24 / recover 5, challenge `2f3ba795`. Verified: ruff clean, oracles match
      native (freeze cross-check), 72/72 references exact, over-abstention fails every view and
      overclaiming every abstain view, contamination-vs-shipped max 0.45 (unchanged; new families
      all <=0.22), intra-holdout max 0.47 source / 0.58 shape (rose as expected since second
      programs share their shape; threshold 0.92). bridge_lab.py untouched. Self-written scaling
      stops here: distinct shapes are covered and each high-value shape has >=2 programs; further
      marginal value is OSS-breadth (separate scope) not more self-written families.
- [ ] Build Veyra-Bench 200-task set + a frozen, independently reviewed blind holdout.
- [ ] Curate Veyra-Corpus 500–2,000 with provenance/rights + family-leakage checks.

### Phase 5 — move forward (needs explicit go-ahead)
- [x] Push v8 dataset ZIP to Kaggle (logged in via Helium), pin manifest SHA in the notebook,
      Save & Run All on a free T4, preserve checkpoints, score locally. (v8 trained + scored;
      result table above.)

## Forward roadmap (as of v9 corpus built)

**A — v9 training readiness (local, no GPU, unblocked). DONE 2026-12-25.**
- Benchmark frozen → `data/v9/curriculum-route/` (gitignored): challenge
  `62224c907c04…`, prompts.json sha `251763e9…`, reference_sha256 `d6a736aa…`, 100 rows
  (calls 40 / missing 40 / audit 20).
- ZIP built + validated → `data/v9/curriculum-route-v9.zip` (170260 bytes, zip sha
  `7db1df56…`): train 2500 sha `08d4e07b…`, validation 250 sha `96b79cb3…`, deterministic
  1980 timestamps, families disjoint, native x86 check passed.
- Notebook wired (`training/veyra_branch_colab.ipynb`, +26/−7): `parse_corpus` now accepts
  version 9 (verification `x86-checked-v6-resolved`, `V9_CHALLENGE`, `V9_MIX`
  calls/missing/audit = 10/10/5, split SHAs pinned), `RUN_NAME=curriculum-route-qlora-v9`,
  `excluded_challenge` carried into the run spec, overview note added. 2 epochs →
  `total_updates=1250` (vs v8's 5000). Offline harness (notebook `read_corpus` exec'd with
  stdlib only, no torch): accepts the real v9 ZIP (2500/250) and rejects all four tamper
  cases (wrong challenge, flipped train byte, wrong verification, injected category).
- Preflight token count (no tokenizer download): v9 max full-row = **1430 chars (train) /
  1404 (val)**; worst assistant target 144. v9 excludes the long arith/registers/sequence
  rows (not emitted), so it sits below v8's measured 714/666-token max on the same tokenizer
  and byte-identical user prompts; even at a pessimistic 2 chars/token that is ≤~715 tokens,
  far under the 2048 cap. `encode_example` **rejects** (never truncates) any row >2048, so
  training cannot silently clip a target. Exact counts will print from the notebook's own
  load-model cell on Kaggle (as v8's 714/666 did).
- Scoring loop: always local + deterministic (Kaggle only trains). `run` uses the openai
  loopback with constrained decoding (`schema_name='veyra_curriculum_route'`); `score`
  resolves every route through `resolve_calls` — single source of truth, transport-
  independent. 5 route tests green in-session.
- Not committed: notebook edit + NOTES are working-tree only, awaiting approval.

**B — v9 train + score (gated: Kaggle run).** Upload pinned ZIP, pin manifest SHA, Save & Run
All on T4 x2, preserve checkpoints; convert PEFT→GGUF f32; score the frozen 100-task
benchmark locally (Vulkan, 680M, temp 0); report `calls`/`missing` exact + routing
diagnostics (`unsupported` must stay 0) + `audit`/`self_consistent`.

**C — v9 decision gate.** Accept only on gains over both the best prior adapter and
static/verifier-only on the intersection; reject on regression even if val loss drops. Decide
Qwen3-8B only if 4B is shown to be the ceiling.

**D — division of labour + abstention (= old Phase 2 below).**
**E — eval-in-loop + knobs (= old Phase 3 below).**
**F — real evaluation (= old Phase 4 below): the only phase that lets any number shed the
synthetic-proxy label. This is the real finish line, not v9.**
**G — hygiene/reproducibility (= old Phase 0 leftovers): failing state-bench test decision,
bridge/hybrid publish decision, dataset release tags. Gated on commit/push.**
**H — v9 write-up + site, same honesty bar as v8. Gated on publish.**

Gating: A is unblocked now; B, G, H need per-action approval. Caveat
("synthetic authored programs; does not measure malware comprehension") is non-negotiable and
must survive into any write-up.

## Open questions
- Is a 4B calculator ever the goal, or is the real product "verifier + a small model that
  selects/abstains/explains"? v8 assumes the latter.
- Qwen3.5-4B vs Qwen3-8B as backbone (gate 3 still open).
- Where does the real (non-synthetic) evaluation data come from, and under what licence?
