# Architecture

The workbench separates evidence import, SQLite state, static artifact parsing, loopback model inference, reporting and evaluation. It runs independently of the Axioryx Labs website and does not require a trained Veyra checkpoint.

The [program-understanding protocol](evaluation/PROTOCOL.md) defines the proposed next research phase. Its planned benchmark and verification method are independent of the current workbench and temporal scorer.

## Persistence and chronology

`indicators` normalizes values; `evidence` stores immutable records indexed by source identity and case time. SQLite runs in WAL mode with foreign keys enabled. A case starts in `scoped`, holding a frozen list of records whose event **and** availability timestamps precede or equal its cutoff. It moves to `draft` and then `reviewed`; each committed transition is appended to the audit log. A model error leaves the case scoped so an operator can retry. A failed archive transaction imports nothing. Backups use the SQLite backup API rather than copying a WAL database file directly.

## Trust boundaries

Input archive bodies are not forwarded to the model. The context is a bounded projection of known signal types, anonymized source labels, timestamps and internal citation IDs. The model cannot request or execute tools. Validating citations checks membership in the frozen snapshot, not whether the model reasoned correctly. Structured human review is the gate for dataset export and hash-based detection candidates. The CLI approval switch for static analysis confirms the operator's authority to supply the local file; it does not sandbox the parser.

## Evaluation and training

The temporal scorer is independent of the model and database. An evaluation record has a fixed cutoff and an independently labelled outcome, with incomplete coverage explicitly tracked. A future experiment should freeze case-disjoint splits, compare against the baseline at equal alert budgets, and publish dataset provenance and prospective results. Reviewed archive exports use a separate deterministic group partition and discard duplicate sanitized scenarios. They are not a substitute for a prospective benchmark or licensed training corpus.
