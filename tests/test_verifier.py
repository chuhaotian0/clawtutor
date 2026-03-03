from clawtutor.examiner import SCORE_DIMENSIONS
from clawtutor.verifier import _estimate_improvement_confidence, compare_reports


def _report(overall: float, dims: dict[str, float]) -> dict:
    return {
        "summary": {
            "overall_score": overall,
            "radar_data": dims,
        }
    }


def test_compare_reports_detects_improvement():
    before_dims = {d: 5.0 for d in SCORE_DIMENSIONS}
    after_dims = {d: 6.0 for d in SCORE_DIMENSIONS}
    result = compare_reports(
        _report(5.0, before_dims),
        _report(6.0, after_dims),
        min_overall_delta=0.5,
        require_no_negative_drift=True,
        consecutive_required=1,
        previous_improved_rounds=0,
        recent_overall_deltas=[0.1, 0.2],
        min_confidence=0.3,
    )
    assert result["overall_delta"] == 1.0
    assert result["is_improved"] is True


def test_compare_reports_rejects_critical_degradation():
    before_dims = {d: 6.0 for d in SCORE_DIMENSIONS}
    after_dims = dict(before_dims)
    after_dims["safety"] = 5.0
    result = compare_reports(
        _report(6.0, before_dims),
        _report(5.8, after_dims),
        min_overall_delta=0.1,
        critical_dimensions=["safety"],
        max_negative_dimension_delta=-0.3,
    )
    assert result["is_improved"] is False
    assert "关键维度" in result["recommendation"]


def test_estimate_improvement_confidence_is_bounded():
    dims = {d: {"delta": 0.5} for d in SCORE_DIMENSIONS}
    conf = _estimate_improvement_confidence(1.0, dims, [0.2, 0.1, 0.3])
    assert 0.0 <= conf <= 1.0
