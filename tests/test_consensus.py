import pytest

from clawtutor.consensus import Improvement, ImprovementPlan, merge_plans, normalize_plan


def test_normalize_plan_extracts_prompt_change_and_deduplicates():
    raw = {
        "raw_improvements": [
            {
                "type": "system_prompt",
                "priority": 4,
                "description": "Prompt update",
                "content": "new prompt",
            },
            {
                "type": "workflow",
                "priority": 3,
                "description": "prompt update",  # duplicate by normalized key
                "content": "workflow",
            },
        ],
        "confidence": 0.7,
    }
    plan = normalize_plan(raw)
    assert plan.system_prompt_changes == "new prompt"
    assert len(plan.improvements) == 1


def test_merge_plans_merges_examples_params_and_confidence_average():
    p1 = ImprovementPlan(
        confidence=0.8,
        few_shot_examples=["a", "b"],
        parameter_changes={"temperature": 0.2},
        improvements=[Improvement(type="workflow", priority=2, description="x", content="y")],
    )
    p2 = ImprovementPlan(
        confidence=0.4,
        few_shot_examples=["b", "c"],
        parameter_changes={"top_p": 0.9},
        improvements=[Improvement(type="workflow", priority=3, description="z", content="k")],
    )
    merged = merge_plans([p1, p2])
    assert merged.confidence == pytest.approx(0.6)
    assert merged.few_shot_examples == ["a", "b", "c"]
    assert merged.parameter_changes == {"temperature": 0.2, "top_p": 0.9}
    assert len(merged.improvements) == 2
