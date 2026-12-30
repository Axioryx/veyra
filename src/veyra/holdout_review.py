"""Independent-review workflow for the Phase 4 blind holdout.

evaluation/HOLDOUT.md names independent review as the gap that keeps every
frozen set a "synthetic proxy": the holdout is self-authored, so a reviewer who
is not the task author must validate, per task, that the native key is correct,
the withheld body is genuinely unrecoverable from the visible evidence, the gap
label is right, and the citations are visible and sufficient.

This module does NOT perform that review. A model cannot stand in for an
independent human reviewer, and the author cannot review their own set. What it
does is make the set *review-ready*:

* ``build_packets`` turns the frozen suite into one self-contained packet per
  task, carrying exactly what a reviewer must judge, each pinned to the freeze
  ``challenge`` and to a ``packet_digest`` over the bytes shown.
* mechanical pre-checks flag the errors a human should not have to hunt for
  (dangling citations, a gap label naming no withheld body, a mode/value
  inconsistency, a "withheld" body whose label still appears in the
  disassembly, a reference that no longer scores exact). These are author-side
  QA, never a substitute for the human checks above.
* ``SignOff`` is the record a real reviewer fills in; ``validate_signoff``
  accepts it only when it is pinned to the live freeze, covers every task,
  every packet digest still matches, the reviewer attests independence, and all
  four checks pass for every task. ``bind_signoff`` writes the accepted record
  into the frozen directory as ``review.json``.

The frozen suite is never mutated here; review is bound by reference to the
immutable ``challenge``, so re-freezing the set voids any prior sign-off.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .bridge_contract import Answer, Case, Task
from .bridge_suite import _sha, encoded
from .bridge_verify import score_case

PROTOCOL = 'phase4-holdout-slice'
_LIMIT = 8 << 20
_Text = Annotated[str, StringConstraints(min_length=1, max_length=400, strip_whitespace=True)]
_CHECKS = ('key_correct', 'body_unrecoverable', 'gap_label_correct', 'citations_sufficient')
_LABEL = re.compile(r'<[A-Za-z0-9_]+>:')
_INSTRUCTION = re.compile(r'^@[0-9a-fA-F]+:\s')


def _body_leaked(symbol: str, text: str) -> bool:
    """True if instruction lines sit under a ``<symbol>:`` label in the visible
    text. An empty label stub (a bare call target, body removed) is not a leak."""
    label = re.compile(rf'<{re.escape(symbol)}>:')
    grabbing = False
    for line in text.splitlines():
        if label.search(line):
            grabbing = True
            continue
        if grabbing:
            if _LABEL.search(line):
                return False
            if _INSTRUCTION.match(line.strip()):
                return True
    return False


# --- loading the frozen suite (read-only, self-verifying) --------------------

def _read_rows(path: Path):
    data = path.read_bytes()
    if len(data) > _LIMIT:
        raise ValueError(f'Frozen file too large: {path.name}.')
    for line in data.splitlines():
        if line.strip():
            yield json.loads(line)


def load_frozen(root: Path) -> dict:
    """Read and verify a frozen holdout: protocol, challenge and every file sha.

    Mirrors the integrity contract in bridge_suite._manifest but for this
    protocol (which carries no ``splits`` block, so load_cases rejects it)."""
    manifest = json.loads((root / 'manifest.json').read_bytes())
    files = manifest.get('files', {})
    if (manifest.get('format') != 1 or manifest.get('protocol') != PROTOCOL
            or manifest.get('challenge') != _sha(encoded(files))):
        raise ValueError('Invalid or non-holdout freeze manifest.')
    required = {'holdout/tasks.jsonl', 'holdout/key.jsonl'}
    if not required <= files.keys():
        raise ValueError('Frozen tasks or answer keys are missing.')
    for name, expected in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
            raise ValueError(f'Invalid artifact path in freeze manifest: {name}.')
        if _sha(path.read_bytes()) != expected:
            raise ValueError(f'Changed frozen holdout artifact: {name}.')
    return manifest


def load_cases(root: Path) -> list[Case]:
    """Reconstruct the holdout Case objects from the frozen prompt and key rows."""
    tasks = list(_read_rows(root / 'holdout' / 'tasks.jsonl'))
    keys = list(_read_rows(root / 'holdout' / 'key.jsonl'))
    cases = []
    for task, key in zip(tasks, keys, strict=True):
        if task['id'] != key.get('id'):
            raise ValueError('Frozen prompt and key task IDs do not match.')
        cases.append(Case(task=Task.model_validate(task),
                          reference=Answer.model_validate(key['reference']),
                          family=key['family'], group=key.get('group'),
                          view=key.get('view', 'intact')))
    return cases


# --- mechanical pre-checks (author-side QA, not review) ----------------------

def mechanical_checks(case: Case) -> dict:
    """Flag errors a reviewer should not have to hunt for. All must be clean
    before a task is worth a human's time; a clean result is NOT a review."""
    task, issues = case.task, []
    evidence_ids = {ev.id for ev in task.evidence}
    withheld = dict(task.withheld)
    disasm = '\n'.join(filter(None, [task.disassembly, task.pseudocode,
                                     *(ev.text for ev in task.evidence)]))

    for path_claims in case.reference.paths:
        for claim in path_claims.claims:
            where = f'input {path_claims.input} slot {claim.slot}'
            for cite in claim.citations:
                if cite not in evidence_ids:
                    issues.append(f'{where}: citation {cite!r} is not a visible evidence id.')
            if claim.mode == 'unknown':
                if claim.value is not None:
                    issues.append(f'{where}: unknown claim carries a non-null value.')
                if claim.gap is None:
                    issues.append(f'{where}: unknown claim names no gap.')
                elif claim.gap not in withheld:
                    issues.append(f'{where}: gap {claim.gap!r} is not a withheld body.')
            else:
                if claim.value is None:
                    issues.append(f'{where}: {claim.mode} claim has a null value.')
                if claim.gap is not None:
                    issues.append(f'{where}: {claim.mode} claim names a gap {claim.gap!r}.')

    for body in withheld:
        symbol = body.split('.', 1)[1] if '.' in body else body
        if _body_leaked(symbol, disasm):
            issues.append(f'withheld {body!r} has instruction lines in the visible evidence.')

    try:
        reference_exact = bool(score_case(case, case.reference)['exact'])
    except (ValueError, KeyError) as exc:  # pragma: no cover - defensive
        reference_exact = False
        issues.append(f'reference did not score: {exc}.')
    if not reference_exact:
        issues.append('reference no longer scores exact against the verifier.')

    return {'clean': not issues, 'reference_exact': reference_exact, 'issues': issues}


# --- reviewer packets --------------------------------------------------------

def _artifact_digests(manifest: dict, family: str) -> dict:
    prefix = f'artifacts/holdout/{family}/'
    return {name[len(prefix):]: sha for name, sha in sorted(manifest['files'].items())
            if name.startswith(prefix)}


def _reference_rows(case: Case) -> list[dict]:
    rows = []
    for path_claims in case.reference.paths:
        rows.append({'input': path_claims.input, 'claims': [
            {'slot': c.slot, 'value': c.value, 'mode': c.mode,
             'gap': c.gap, 'citations': list(c.citations)}
            for c in path_claims.claims]})
    return rows


def _packet(case: Case, manifest: dict, qa: dict) -> dict:
    task = case.task
    kind = 'intact' if not task.withheld else (
        'abstain' if any(c.mode == 'unknown' for p in case.reference.paths for c in p.claims)
        else 'recover')
    content = {
        'id': task.id, 'family': case.family, 'view': case.view, 'kind': kind,
        'architecture': task.architecture, 'compiler': task.compiler,
        'optimization': task.optimization, 'entry': task.entry,
        'inputs': list(task.inputs),
        'withheld': dict(task.withheld),
        'slots': [{'id': s.id, 'kind': s.kind, 'description': s.description} for s in task.slots],
        'evidence': [{'id': e.id, 'kind': e.kind, 'text': e.text} for e in task.evidence],
        'disassembly': task.disassembly, 'pseudocode': task.pseudocode,
        'reference': _reference_rows(case),
        'artifacts': _artifact_digests(manifest, case.family),
    }
    return {
        **content,
        'checks': {
            'key_correct': 'Does every reference value match the compiled fixture behaviour '
                           '(see the artifacts: fixture.c, disassembly.txt, observations.json)?',
            'body_unrecoverable': 'Is each withheld body genuinely unrecoverable from the visible '
                                  'evidence, with no leaked prefix fact that resolves it?',
            'gap_label_correct': 'Does every unknown claim name the right withheld body as its gap?',
            'citations_sufficient': 'Is every cited evidence id visible in the task and sufficient '
                                    'to support the claim?',
        },
        'mechanical_qa': qa,
        'packet_digest': _sha(encoded(content)),
    }


def build_packets(root: Path) -> dict:
    """Build one reviewer packet per task from a verified frozen holdout."""
    manifest = load_frozen(root)
    cases = load_cases(root)
    packets = [_packet(case, manifest, mechanical_checks(case)) for case in cases]
    flagged = [p['id'] for p in packets if not p['mechanical_qa']['clean']]
    return {
        'protocol': PROTOCOL,
        'challenge': manifest['challenge'],
        'task_count': len(packets),
        'mechanical_qa': {'clean': not flagged, 'flagged_tasks': flagged,
                          'note': 'Mechanical pre-checks only. A clean result is author-side QA, '
                                  'not independent review; the four per-task checks still require '
                                  'a human who is not the task author.'},
        'packets': packets,
    }


def render_packets_markdown(result: dict) -> str:
    """Human-readable reviewer packet derived from build_packets output."""
    out = [f'# Phase 4 holdout — reviewer packets ({result["task_count"]} tasks)', '',
           f'Freeze challenge: `{result["challenge"]}`', '',
           ('You are reviewing a **self-authored** blind holdout. For each task answer the four '
            'checks below with yes/no and a note. Mechanical pre-checks have already run; a '
            '`FLAGGED` task has an author-side issue to resolve before review.'), '']
    qa = result['mechanical_qa']
    out.append(f'Mechanical QA: {"clean" if qa["clean"] else "FLAGGED " + ", ".join(qa["flagged_tasks"])}')
    out.append('')
    for p in result['packets']:
        tag = '' if p['mechanical_qa']['clean'] else '  **[FLAGGED]**'
        out += [f'## {p["id"]}  ({p["kind"]}, view {p["view"]}){tag}', '',
                f'- family: `{p["family"]}`  arch: {p["architecture"]}  opt: {p["optimization"]}',
                f'- withheld: {json.dumps(p["withheld"]) if p["withheld"] else "(none)"}',
                f'- artifacts (sha256): {json.dumps(p["artifacts"])}']
        if not p['mechanical_qa']['clean']:
            out.append(f'- QA issues: {"; ".join(p["mechanical_qa"]["issues"])}')
        out += ['', '| check | question | verdict | note |', '| --- | --- | --- | --- |']
        for name, question in p['checks'].items():
            out.append(f'| {name} | {question} | ☐ | |')
        out += ['', f'packet_digest: `{p["packet_digest"]}`', '']
    return '\n'.join(out)


# --- sign-off record + validation --------------------------------------------

class _Record(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, hide_input_in_errors=True)


class TaskVerdict(_Record):
    id: _Text
    packet_digest: Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]
    key_correct: bool
    body_unrecoverable: bool
    gap_label_correct: bool
    citations_sufficient: bool
    note: _Text | None = None

    def passed(self) -> bool:
        return all(getattr(self, name) for name in _CHECKS)


class SignOff(_Record):
    protocol: _Text = PROTOCOL
    challenge: Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]
    reviewer: _Text
    reviewed_at: Annotated[str, StringConstraints(pattern=r'^\d{4}-\d{2}-\d{2}$')]
    independent: bool
    relationship: _Text
    base_model: _Text
    base_model_revision: _Text
    tasks: list[TaskVerdict] = Field(min_length=1)

    @model_validator(mode='after')
    def unique_tasks(self) -> Self:
        ids = [t.id for t in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate task ids in sign-off.')
        return self


def validate_signoff(root: Path, signoff: SignOff) -> dict:
    """Accept a sign-off only when it is pinned to the live freeze, covers every
    task with a matching packet digest, attests independence, and passes every
    check for every task."""
    manifest = load_frozen(root)
    result = build_packets(root)
    digests = {p['id']: p['packet_digest'] for p in result['packets']}
    problems = []

    if signoff.protocol != PROTOCOL:
        problems.append(f'sign-off protocol {signoff.protocol!r} is not {PROTOCOL!r}.')
    if signoff.challenge != manifest['challenge']:
        problems.append('sign-off challenge does not match the live freeze (stale: re-review).')
    if not signoff.independent:
        problems.append('reviewer did not attest independence from the task author.')

    verdicts = {t.id: t for t in signoff.tasks}
    missing = sorted(set(digests) - set(verdicts))
    extra = sorted(set(verdicts) - set(digests))
    if missing:
        problems.append(f'tasks not reviewed: {", ".join(missing)}.')
    if extra:
        problems.append(f'sign-off names unknown tasks: {", ".join(extra)}.')

    stale_digest, failed = [], []
    for tid, verdict in verdicts.items():
        if tid in digests and verdict.packet_digest != digests[tid]:
            stale_digest.append(tid)
        if not verdict.passed():
            failed.append(tid)
    if stale_digest:
        problems.append(f'packet digest changed since review: {", ".join(sorted(stale_digest))}.')
    if failed:
        problems.append(f'checks not passed: {", ".join(sorted(failed))}.')

    return {
        'accepted': not problems,
        'protocol': PROTOCOL,
        'challenge': manifest['challenge'],
        'task_count': len(digests),
        'reviewed': len(verdicts),
        'reviewer': signoff.reviewer,
        'independent': signoff.independent,
        'base_model': signoff.base_model,
        'base_model_revision': signoff.base_model_revision,
        'mechanical_qa': result['mechanical_qa'],
        'problems': problems,
    }


def bind_signoff(root: Path, signoff: SignOff) -> dict:
    """Validate a sign-off and, if accepted, write it into the frozen directory
    as review.json. Refuses to overwrite an existing review.json."""
    summary = validate_signoff(root, signoff)
    if not summary['accepted']:
        raise ValueError('Sign-off rejected: ' + ' '.join(summary['problems']))
    payload = signoff.model_dump(mode='json')
    record = {'review': payload, 'review_digest': _sha(encoded(payload)),
              'bound_challenge': summary['challenge']}
    dest = root / 'review.json'
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.write_bytes(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=True).encode() + b'\n')
    return {'bound': True, 'review_json': dest.as_posix(), **{k: summary[k] for k in
            ('challenge', 'task_count', 'reviewer', 'independent',
             'base_model', 'base_model_revision')}, 'review_digest': record['review_digest']}


def signoff_template(root: Path) -> dict:
    """A blank sign-off pre-filled with the live challenge, task ids and packet
    digests, for a reviewer to complete. Checks default to false until judged."""
    result = build_packets(root)
    return {
        'protocol': PROTOCOL,
        'challenge': result['challenge'],
        'reviewer': 'REPLACE: reviewer name or handle',
        'reviewed_at': date.today().isoformat(),
        'independent': False,
        'relationship': 'REPLACE: state your relationship to the task author',
        'base_model': 'Qwen3.5-4B',
        'base_model_revision': '851bf6e8',
        'tasks': [{'id': p['id'], 'packet_digest': p['packet_digest'],
                   'key_correct': False, 'body_unrecoverable': False,
                   'gap_label_correct': False, 'citations_sufficient': False, 'note': None}
                  for p in result['packets']],
    }
