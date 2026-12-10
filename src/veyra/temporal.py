"""Replay independent endpoint corroboration labels against evidence available at a cutoff."""

from datetime import timedelta
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from .evidence import MAX_RECORDS, read_bytes

_HORIZON = timedelta(hours=24)
_HOUR = timedelta(hours=1)
_Id = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1)]


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class _Event(_Row):
    id: _Id
    source_id: _Id
    origin_id: _Id
    event_at: AwareDatetime
    available_at: AwareDatetime

    @model_validator(mode="after")
    def validate_availability(self) -> Self:
        if self.available_at < self.event_at:
            raise ValueError("available_at cannot precede event_at")
        return self


class _Observation(_Event):
    kind: Literal["signal", "context"]


class _Coverage(_Row):
    source_id: _Id
    start_at: AwareDatetime
    end_at: AwareDatetime

    @model_validator(mode="after")
    def validate_interval(self) -> Self:
        if self.end_at <= self.start_at:
            raise ValueError("coverage end_at must follow start_at")
        return self


class _Positive(_Row):
    status: Literal["positive"]
    endpoint: _Event


class _Unconfirmed(_Row):
    status: Literal["negative", "unknown"]
    coverage: _Coverage | None = None


class _Case(_Row):
    id: _Id
    cutoff: AwareDatetime
    observations: list[_Observation]
    outcome: Annotated[_Positive | _Unconfirmed, Field(discriminator="status")]

    @model_validator(mode="after")
    def validate_provenance_and_label(self) -> Self:
        by_id: dict[str, _Observation] = {}
        by_origin: dict[str, _Observation] = {}
        sources: set[str] = set()
        for row in self.observations:
            previous = by_id.setdefault(row.id, row)
            if previous is not row and previous != row:
                raise ValueError("conflicting observations reuse an id")
            original = by_origin.setdefault(row.origin_id, row)
            if original is not row and (
                original.source_id != row.source_id
                or original.event_at != row.event_at
                or original.kind != row.kind
            ):
                raise ValueError("copies must preserve the origin source, event_at and kind")
            sources.add(row.source_id)

        if isinstance(self.outcome, _Positive):
            endpoint = self.outcome.endpoint
            if (
                endpoint.id in by_id
                or endpoint.origin_id in by_origin
                or endpoint.source_id in sources
            ):
                raise ValueError("positive endpoint provenance must be independent of observations")
            if not timedelta(0) < endpoint.event_at - self.cutoff <= _HORIZON:
                raise ValueError("positive endpoint event_at must be after cutoff and within 24h")
        else:
            coverage = self.outcome.coverage
            if coverage is not None and coverage.source_id in sources:
                raise ValueError("endpoint coverage source must be independent of observations")
            fully_covered = (
                coverage is not None
                and coverage.start_at <= self.cutoff
                and coverage.end_at - self.cutoff >= _HORIZON
            )
            if (self.outcome.status == "negative") != fully_covered:
                raise ValueError("use negative for full endpoint coverage, unknown for gaps")
        return self


def _warning(observations: list[_Observation], cutoff: AwareDatetime) -> bool | None:
    signal_source = None
    context_seen = False
    for observation in observations:
        # Availability is validated to be no earlier than the event itself.
        if observation.available_at > cutoff:
            continue
        if observation.kind == "context":
            context_seen = True
        elif signal_source is None:
            signal_source = observation.source_id
        elif observation.source_id != signal_source:
            return True
    if signal_source is None and context_seen:
        return False
    return None


def benchmark_file(path: Path) -> dict[str, int | float | list[float]]:
    """Score case-unique JSONL rows, using only records available at or before cutoff.

    ``source_id`` identifies the original producer, not a relay; every copy must retain
    its canonical ``origin_id`` and original source. Two distinct signal producers warn;
    context alone is a no-warning decision and insufficient evidence causes abstention.
    Unknown outcomes never enter the confusion matrix. Abstentions count as non-warnings
    for known outcomes. True-positive lead times use endpoint event time, in input order.
    """
    tp = fp = fn = tn = abstentions = unknown_outcomes = 0
    warning_lead_times_hours: list[float] = []
    seen: set[str] = set()
    for line_number, line in enumerate(read_bytes(path).splitlines(), 1):
        if not line.strip():
            continue
        if len(seen) == MAX_RECORDS:
            raise ValueError("Too many temporal benchmark cases.")
        try:
            case = _Case.model_validate_json(line)
        except ValidationError as exc:
            raise ValueError(f"{path}:{line_number}: invalid temporal case: {exc}") from exc
        if case.id in seen:
            raise ValueError(f"{path}:{line_number}: duplicate case id")
        seen.add(case.id)

        warning = _warning(case.observations, case.cutoff)
        if warning is None:
            abstentions += 1
        if isinstance(case.outcome, _Positive):
            if warning:
                tp += 1
                warning_lead_times_hours.append(
                    (case.outcome.endpoint.event_at - case.cutoff) / _HOUR
                )
            else:
                fn += 1
        elif case.outcome.status == "unknown":
            unknown_outcomes += 1
        elif warning:
            fp += 1
        else:
            tn += 1

    if not seen:
        raise ValueError(f"{path}: no temporal benchmark cases")
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "abstentions": abstentions,
        "unknown_outcomes": unknown_outcomes,
        "warning_lead_times_hours": warning_lead_times_hours,
    }
