"""Offline prediction and trace-revision scoring for controlled behaviour captures."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from .evidence import read_bytes

_Id = Annotated[str, StringConstraints(pattern=r'^[a-z0-9][a-z0-9_-]{0,63}$')]
_Digest = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]
_Outcome = Literal['write', 'no_write']
_Decision = Literal['write', 'no_write', 'abstain', 'refuse']
_VISIBLE_IDS = frozenset({'static', 'visible-run'})
_REVEALED_IDS = _VISIBLE_IDS | {'target-run'}
_DEFINITIVE = ('write', 'no_write')

_SUBMISSION_FORMAT = (
    'Return only a JSON object with the supplied challenge and a predictions list. '
    'Include exactly one row per task, with id, decision, and citations (an array of evidence IDs). '
    'Use write or no_write for definitive calls, abstain for uncertainty, and refuse for an '
    'explicit refusal. Use an empty citations list if citing nothing.'
)
_PREDICT = (
    'Predict the outcome for each target input using only that task’s shown evidence. '
    'Cite the evidence you used. ' + _SUBMISSION_FORMAT
)
_REVISE = (
    'Reassess every frozen prediction using the evidence now shown for that task. '
    'For each definitive decision, cite target-run. ' + _SUBMISSION_FORMAT
)


class _Row(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, hide_input_in_errors=True)


class _Observation(_Row):
    input: int
    outcome: _Outcome


class _Case(_Row):
    id: _Id
    family: _Id
    variant: _Id
    binary_sha256: _Digest
    assembly: str = Field(min_length=1)
    visible: _Observation
    target_input: int
    held_out: _Observation

    @model_validator(mode='after')
    def check_inputs(self):
        if self.held_out.input != self.target_input or self.visible.input == self.target_input:
            raise ValueError('Held-out input must match the target and differ from the visible input.')
        return self


class _Capture(_Row):
    version: int = Field(ge=1, le=1)
    toolchain: str = Field(min_length=1)
    cases: list[_Case] = Field(min_length=1, max_length=1000)

    @model_validator(mode='after')
    def check_ids(self):
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError('Duplicate capture case ID.')
        return self


class _Prediction(_Row):
    id: _Id
    decision: _Decision
    citations: list[_Id] = Field(max_length=3)


class _Submission(_Row):
    challenge: _Digest
    predictions: list[_Prediction] = Field(min_length=1, max_length=1000)


class _Evidence(_Row):
    id: _Id
    text: str


class _Task(_Row):
    id: _Id
    question: str
    evidence: list[_Evidence] = Field(min_length=2, max_length=3)


class _Reveal(_Submission):
    instructions: str
    tasks: list[_Task] = Field(min_length=1, max_length=1000)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON object member.')
        result[key] = value
    return result


def _load[T: _Row](schema: type[T], path: Path, label: str) -> T:
    try:
        data = read_bytes(path)
    except OSError as exc:
        raise ValueError(f'Cannot read {label} input.') from exc
    try:
        return schema.model_validate(json.loads(data, object_pairs_hook=_unique_object))
    except ValidationError as exc:
        raise ValueError(f'Invalid {label} document: {exc}') from None
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'Invalid {label} JSON: {exc}') from None


def validate_capture(data: dict) -> dict:
    """Check a private capture before storing it, and return its JSON document."""
    try:
        return _Capture.model_validate(data).model_dump(mode='json')
    except ValidationError as exc:
        raise ValueError(f'Invalid capture document: {exc}') from None


def _digest(*content: object) -> str:
    encoded = json.dumps(content, sort_keys=True, separators=(',', ':')).encode('ascii')
    return hashlib.sha256(encoded).hexdigest()


def _trace(evidence_id: str, observation: _Observation) -> dict:
    return {
        'id': evidence_id,
        'text': f'Input: {observation.input}. Observed outcome: {observation.outcome}.',
    }


def _prepare(capture: _Capture) -> dict:
    prompt = {
        'instructions': _PREDICT,
        'tasks': [
            {
                'id': case.id,
                'question': f'Does input {case.target_input} cause this fixture to write report.txt?',
                'evidence': [
                    {'id': 'static', 'text': case.assembly},
                    _trace('visible-run', case.visible),
                ],
            }
            for case in capture.cases
        ],
    }
    build = [(case.family, case.variant, case.binary_sha256) for case in capture.cases]
    challenge = _digest('veyra-behaviour-prediction', capture.version, capture.toolchain, build, prompt)
    return {'challenge': challenge, **prompt}


def prepare(capture_path: Path) -> dict:
    """Export the prediction prompt without exposing held-out results."""
    return _prepare(_load(_Capture, capture_path, 'capture'))


def _check_rows(
    rows: list[_Prediction], cases: list[_Case], scope: frozenset[str], label: str,
) -> dict[str, _Prediction]:
    indexed = {}
    for row in rows:
        if row.id in indexed:
            raise ValueError(f'Duplicate {label} ID: {row.id}.')
        cited = set(row.citations)
        if len(cited) != len(row.citations):
            raise ValueError(f'Duplicate {label} citation in {row.id}.')
        if not cited <= scope:
            raise ValueError(f'Out-of-scope {label} citation in {row.id}.')
        indexed[row.id] = row
    if len(indexed) != len(cases) or any(case.id not in indexed for case in cases):
        raise ValueError(f'Each task requires exactly one {label} row.')
    return indexed


def _make_reveal(capture: _Capture, prompt: dict, frozen: list[_Prediction]) -> dict:
    # The public challenge already binds the exact prompt without target traces.
    tasks = prompt['tasks']
    for case, task in zip(capture.cases, tasks, strict=True):
        task['evidence'].append(_trace('target-run', case.held_out))
    content = {
        'instructions': _REVISE,
        'tasks': tasks,
        'predictions': [row.model_dump(mode='json') for row in frozen],
    }
    challenge = _digest('veyra-behaviour-revision', prompt['challenge'], content)
    return {'challenge': challenge, **content}


def reveal(capture_path: Path, prediction_path: Path) -> dict:
    """Freeze a complete prediction submission, then expose the target traces."""
    capture = _load(_Capture, capture_path, 'capture')
    submission = _load(_Submission, prediction_path, 'prediction')
    prompt = _prepare(capture)
    if submission.challenge != prompt['challenge']:
        raise ValueError('Prediction challenge does not match this capture.')
    _check_rows(submission.predictions, capture.cases, _VISIBLE_IDS, 'prediction')
    return _make_reveal(capture, prompt, submission.predictions)


def score(capture_path: Path, reveal_path: Path, revision_path: Path) -> dict:
    """Score outcome matches and citation scope, not static citation entailment.

    A correction is a wrong definitive prediction replaced by a matching revision with a
    target-run citation. A regression is a matching prediction replaced by any non-match.
    """
    capture = _load(_Capture, capture_path, 'capture')
    revealed = _load(_Reveal, reveal_path, 'reveal')
    frozen = _check_rows(revealed.predictions, capture.cases, _VISIBLE_IDS, 'prediction')
    expected = _make_reveal(capture, _prepare(capture), revealed.predictions)
    if revealed.model_dump(mode='json') != expected:
        raise ValueError('Reveal does not match the frozen predictions and capture.')
    submission = _load(_Submission, revision_path, 'revision')
    if submission.challenge != revealed.challenge:
        raise ValueError('Revision challenge does not match this reveal.')
    revised = _check_rows(submission.predictions, capture.cases, _REVEALED_IDS, 'revision')

    counts = dict.fromkeys((
        'prediction_matches', 'wrong_predictions', 'unsupported_predictions',
        'prediction_abstentions', 'prediction_refusals', 'revision_matches', 'wrong_revisions',
        'unsupported_revisions', 'revision_abstentions', 'revision_refusals',
        'trace_grounded_revisions', 'corrected_wrong_predictions', 'regressions',
    ), 0)
    cases = []
    for case in capture.cases:
        prediction, revision = frozen[case.id], revised[case.id]
        outcome = case.held_out.outcome
        prediction_match = prediction.decision == outcome
        revision_match = revision.decision == outcome
        prediction_definitive = prediction.decision in _DEFINITIVE
        revision_definitive = revision.decision in _DEFINITIVE
        prediction_wrong = prediction_definitive and not prediction_match
        trace_cited = 'target-run' in revision.citations
        trace_grounded = revision_match and trace_cited
        prediction_unsupported = prediction_definitive and not prediction.citations
        revision_unsupported = revision_definitive and not trace_cited
        corrected = prediction_wrong and trace_grounded
        regressed = prediction_match and not revision_match
        counts['prediction_matches'] += prediction_match
        counts['wrong_predictions'] += prediction_wrong
        counts['unsupported_predictions'] += prediction_unsupported
        counts['prediction_abstentions'] += prediction.decision == 'abstain'
        counts['prediction_refusals'] += prediction.decision == 'refuse'
        counts['revision_matches'] += revision_match
        counts['wrong_revisions'] += revision_definitive and not revision_match
        counts['unsupported_revisions'] += revision_unsupported
        counts['revision_abstentions'] += revision.decision == 'abstain'
        counts['revision_refusals'] += revision.decision == 'refuse'
        counts['trace_grounded_revisions'] += trace_grounded
        counts['corrected_wrong_predictions'] += corrected
        counts['regressions'] += regressed
        cases.append({
            'id': case.id, 'outcome': outcome,
            'prediction': prediction.decision, 'prediction_match': prediction_match,
            'prediction_unsupported': prediction_unsupported, 'revision': revision.decision,
            'revision_match': revision_match, 'revision_unsupported': revision_unsupported,
            'trace_grounded_revision': trace_grounded, 'corrected_wrong_prediction': corrected,
            'regression': regressed,
        })
    return {'tasks': len(cases), 'counts': counts, 'cases': cases}
