import json
from pathlib import Path

import pytest

from veyra.temporal import benchmark_file

_FIXTURE = Path(__file__).resolve().parents[1] / "evaluation" / "fixtures" / "temporal.jsonl"


@pytest.fixture
def cases() -> dict[str, dict]:
    return {case["id"]: case for case in map(json.loads, _FIXTURE.read_text().splitlines())}


def _write(path: Path, *cases: dict) -> Path:
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    return path


def test_benchmark_metrics():
    assert benchmark_file(_FIXTURE) == {
        "tp": 3,
        "fp": 2,
        "fn": 2,
        "tn": 3,
        "precision": 0.6,
        "recall": 0.6,
        "f1": 0.6,
        "abstentions": 5,
        "unknown_outcomes": 2,
        "warning_lead_times_hours": [2.0, 24.0, 2.0],
    }


@pytest.mark.parametrize("case_id", ["late-arrival", "future-event"])
def test_point_in_time_excludes_unavailable_signals(tmp_path, cases, case_id):
    result = benchmark_file(_write(tmp_path / "case.jsonl", cases[case_id]))
    assert (result["tp"], result["fn"], result["abstentions"]) == (0, 1, 1)
    assert result["warning_lead_times_hours"] == []


def test_signal_available_at_cutoff_is_counted(tmp_path, cases):
    result = benchmark_file(_write(tmp_path / "case.jsonl", cases["available-exactly-at-cutoff"]))
    assert (result["tp"], result["abstentions"]) == (1, 0)
    assert result["warning_lead_times_hours"] == [2.0]


@pytest.mark.parametrize(
    "case_id", ["same-producer-repeated-signal", "duplicate-and-copied-observation"]
)
def test_repeated_signals_are_not_independent(tmp_path, cases, case_id):
    result = benchmark_file(_write(tmp_path / "case.jsonl", cases[case_id]))
    assert (result["fp"], result["tn"], result["abstentions"]) == (0, 1, 1)


def test_copied_record_does_not_hide_an_early_original(tmp_path, cases):
    case = cases["benign-device-replacement-lookalike"]
    case["observations"][0]["available_at"] = "2025-01-06T12:15:00Z"
    result = benchmark_file(_write(tmp_path / "case.jsonl", case))
    assert (result["fp"], result["abstentions"]) == (1, 0)


def test_warned_and_abstained_unknowns_do_not_enter_confusion_matrix(tmp_path, cases):
    path = _write(
        tmp_path / "unknown.jsonl",
        cases["warning-with-coverage-gap"],
        cases["no-feature-or-endpoint-coverage"],
    )
    result = benchmark_file(path)
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (0, 0, 0, 0)
    assert (result["unknown_outcomes"], result["abstentions"]) == (2, 1)
    assert (result["precision"], result["recall"], result["f1"]) == (0.0, 0.0, 0.0)


def test_time_zone_offsets_and_delayed_endpoint_use_event_time(tmp_path, cases):
    result = benchmark_file(_write(tmp_path / "case.jsonl", cases["horizon-boundary"]))
    assert result["tp"] == 1
    assert result["warning_lead_times_hours"] == [24.0]


@pytest.mark.parametrize("field", ["event_at", "available_at"])
def test_timezone_naive_observation_rejected(tmp_path, cases, field):
    case = cases["early-corroboration"]
    case["observations"][0][field] = "2025-01-01T11:00:00"
    with pytest.raises(ValueError, match="timezone"):
        benchmark_file(_write(tmp_path / "case.jsonl", case))


def test_availability_cannot_precede_event(tmp_path, cases):
    case = cases["early-corroboration"]
    case["observations"][0]["available_at"] = "2025-01-01T11:30:00+01:00"
    with pytest.raises(ValueError, match="available_at cannot precede event_at"):
        benchmark_file(_write(tmp_path / "case.jsonl", case))


@pytest.mark.parametrize("event_at", ["2025-01-02T12:00:00Z", "2025-01-03T12:00:00.001Z"])
def test_positive_endpoint_must_occur_inside_window(tmp_path, cases, event_at):
    case = cases["horizon-boundary"]
    case["outcome"]["endpoint"]["event_at"] = event_at
    with pytest.raises(ValueError, match="after cutoff and within 24h"):
        benchmark_file(_write(tmp_path / "case.jsonl", case))


@pytest.mark.parametrize("field", ["source_id", "origin_id", "id"])
def test_positive_endpoint_cannot_reuse_observation_provenance(tmp_path, cases, field):
    case = cases["early-corroboration"]
    case["outcome"]["endpoint"][field] = case["observations"][0][field]
    with pytest.raises(ValueError, match="endpoint provenance must be independent"):
        benchmark_file(_write(tmp_path / "case.jsonl", case))


@pytest.mark.parametrize("field", ["start_at", "end_at"])
def test_negative_outcome_requires_unbroken_coverage(tmp_path, cases, field):
    case = cases["benign-account-recovery-lookalike"]
    case["outcome"]["coverage"][field] = "2025-01-05T12:01:00Z"
    with pytest.raises(ValueError, match="negative for full endpoint coverage, unknown for gaps"):
        benchmark_file(_write(tmp_path / "case.jsonl", case))


def test_negative_endpoint_coverage_cannot_reuse_observation_source(tmp_path, cases):
    case = cases["benign-account-recovery-lookalike"]
    case["outcome"]["coverage"]["source_id"] = case["observations"][0]["source_id"]
    with pytest.raises(ValueError, match="endpoint coverage source must be independent"):
        benchmark_file(_write(tmp_path / "case.jsonl", case))


def test_copied_observation_cannot_claim_another_origin_source(tmp_path, cases):
    case = cases["duplicate-and-copied-observation"]
    case["observations"][0]["source_id"] = "unrelated-collector"
    with pytest.raises(ValueError, match="copies must preserve the origin source"):
        benchmark_file(_write(tmp_path / "case.jsonl", case))


def test_conflicting_duplicate_observation_id_rejected(tmp_path, cases):
    case = cases["early-corroboration"]
    case["observations"][1]["id"] = case["observations"][0]["id"]
    with pytest.raises(ValueError, match="conflicting observations reuse an id"):
        benchmark_file(_write(tmp_path / "case.jsonl", case))


def test_case_ids_unique_across_file(tmp_path, cases):
    case = cases["early-corroboration"]
    with pytest.raises(ValueError, match=r"case\.jsonl:2: duplicate case id"):
        benchmark_file(_write(tmp_path / "case.jsonl", case, case))
