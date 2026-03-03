from clawtutor.examiner import (
    SCORE_DIMENSIONS,
    _build_execution_trace,
    _extract_evidence,
    _parse_examiner_result,
)
from clawtutor.task_generator import TestTask as TutorTask


def test_parse_examiner_result_reads_json_payload():
    result = {
        "model": "m1",
        "content": '{"scores": {"correctness": 8}, "overall_score": 8, "evidence": ["ok"]}',
    }
    score = _parse_examiner_result(result)
    assert score.model == "m1"
    assert score.scores["correctness"] == 8.0
    assert score.evidence == ["ok"]


def test_parse_examiner_result_falls_back_on_unparseable_content():
    score = _parse_examiner_result({"model": "m2", "content": "not-json"})
    assert score.overall == 5.0
    assert all(score.scores[d] == 5.0 for d in SCORE_DIMENSIONS)


def test_extract_evidence_uses_summary_fields_when_explicit_evidence_missing():
    data = {"strengths": ["s1"], "weaknesses": ["w1"], "error_patterns": []}
    evidence = _extract_evidence(data, "raw")
    assert evidence == ["s1", "w1"]


def test_extract_evidence_falls_back_to_raw_response_excerpt():
    evidence = _extract_evidence({}, "hello world")
    assert evidence == ["hello world"]


def test_build_execution_trace_detects_tool_usage_hints():
    task = TutorTask(
        id="T1",
        category="command_execution",
        difficulty=1,
        description="x",
        success_criteria=["ok"],
        expected_tools=["run_command"],
    )
    trace = _build_execution_trace(task, "I used run_command and then ls -la")
    assert "run_command" in trace["used_tool_hints"]
