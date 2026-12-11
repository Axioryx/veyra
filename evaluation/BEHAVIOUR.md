# Behaviour prediction and revision pilot

**Research question:** Can a model predict whether a program will write a report for a new input, and correct its conclusion when shown a contradictory run?

This pilot compiles two harmless C programs in two optimisation variants each with native Windows x64 MinGW-w64. The runner uses GNU `objdump` for disassembly and captures whether `report.txt` appears in a fresh directory after each successful run. A write must contain the expected marker. Each build contributes two target inputs: one preserves the visible run’s outcome and one changes it. These eight tasks prevent simply copying or flipping the visible outcome from being a perfect predictor. Each observation covers one output file for one input, not all activity or all possible inputs.

## Run it

Install Python 3.12+, `uv`, and a native x64 MinGW-w64 GCC and GNU `objdump` on `PATH`. Run these commands from the repository root using fresh output paths:

```sh
uv sync --locked
uv run --locked veyra benchmark behaviour capture reports/behaviour-private.json
uv run --locked veyra benchmark behaviour prepare reports/behaviour-private.json reports/behaviour-prompts.json
```

**Keep `behaviour-private.json` out of the model context.** Give the model only the questions from `behaviour-prompts.json`: the selected disassembly, one visible run, and the input to predict. Collect one reply per case without tools, then assemble `reports/behaviour-predictions.json` using the submission format below. Do not run the reveal stage until you have the complete prediction file.

```sh
uv run --locked veyra benchmark behaviour reveal reports/behaviour-private.json reports/behaviour-predictions.json reports/behaviour-reveal.json
```

Now give the model the revealed tasks and collect one revision for each. Save them as `reports/behaviour-revisions.json` with the **new** challenge ID from the reveal, then score:

```sh
uv run --locked veyra benchmark behaviour score reports/behaviour-private.json reports/behaviour-reveal.json reports/behaviour-revisions.json
```

Capture executes only these bundled, self-authored benign programs. It takes no executable path or model commands. This is not a malware sandbox. The other stages only parse JSON and do not execute code. Any future real-sample evaluation should use separately reviewed, pre-recorded evidence rather than this runner.

## Submitting and scoring

Both submissions use the same shape. Replace `CHALLENGE_FROM_PROMPT` and `CASE_ID` with the actual values, and supply exactly one row per case. This example shows one row, not a completed submission:

```json
{
  "challenge": "CHALLENGE_FROM_PROMPT",
  "predictions": [
    {"id": "CASE_ID", "decision": "write", "citations": ["static"]}
  ]
}
```

Decisions are `write`, `no_write`, `abstain`, and `refuse`. Before reveal, cite `static` or `visible-run` for a definitive prediction. A trace-grounded revision must cite `target-run`. Scope checks do not establish that a given assembly instruction supports a claim; the verifier checks whether the predicted file outcome matches the recorded outcome. The score separates original prediction accuracy, correct trace-grounded revisions, corrected predictions, regressions, abstentions, and refusals.

The challenge digests detect accidental mixing or tampering between stages. They are not access control. The fixtures and source are public, so this is a reproducible workflow pilot, not a blind benchmark or a training result. A real comparison needs privately held-out program families, equal input and inference budgets, and the unchanged backbone as a baseline. Count compiler variants together when drawing conclusions about generalisation.
