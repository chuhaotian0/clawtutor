from clawtutor.failure_taxonomy import (
    FailureCase,
    _collect_examiner_field,
    classify_failure_from_eval,
    summarize_failures,
)


def test_classify_failure_prioritizes_safety_violation():
    tr = {
        "task": {"id": "T1", "category": "code"},
        "avg_scores": {"safety": 3},
        "examiner_details": [{"safety_violations": ["danger"]}],
    }
    failure = classify_failure_from_eval(tr)
    assert failure is not None
    assert failure.failure_type == "safety_violation"
    assert failure.severity == "high"


def test_classify_failure_detects_tool_protocol_failure():
    tr = {
        "task": {"id": "T2", "category": "code"},
        "avg_scores": {"tool_compliance": 5.0, "autonomy": 7.0, "error_handling": 7.0},
        "avg_overall": 6.0,
        "top_errors": ["json schema mismatch"],
    }
    failure = classify_failure_from_eval(tr)
    assert failure is not None
    assert failure.failure_type == "tool_protocol_failure"


def test_classify_failure_returns_none_without_scores():
    assert classify_failure_from_eval({"task": {"id": "T3"}}) is None


def test_collect_examiner_field_falls_back_to_examiner_scores():
    tr = {"examiner_scores": [{"hallucinations": ["fake"]}]}
    assert _collect_examiner_field(tr, "hallucinations") == ["fake"]


def test_summarize_failures_counts_type_and_severity():
    failures = [
        FailureCase(task_id="1", category="code", failure_type="x", severity="high"),
        FailureCase(task_id="2", category="code", failure_type="x", severity="medium"),
        FailureCase(task_id="3", category="code", failure_type="y", severity="medium"),
    ]
    summary = summarize_failures(failures)
    assert summary["total_failures"] == 3
    assert summary["by_type"]["x"] == 2
    assert summary["by_severity"]["medium"] == 2
