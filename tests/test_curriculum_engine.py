from clawtutor.curriculum_engine import (
    CurriculumMix,
    adapt_mix_by_weak_dimensions,
    allocate_task_kinds,
    coverage_metrics,
    difficulty_from_recent_passrate,
    ensure_skill_coverage,
)
from clawtutor.skill_graph import CapabilityUnit, SkillGraph, TaskBlueprint


def _sample_graph() -> SkillGraph:
    return SkillGraph(
        goal="goal",
        nodes=[
            CapabilityUnit(id="s1", name="A", category="code"),
            CapabilityUnit(id="s2", name="B", category="planning"),
        ],
    )


def test_adapt_mix_returns_normalized_ratios():
    mix = adapt_mix_by_weak_dimensions({"error_handling": 4.0, "autonomy": 5.0})
    total = mix.base_ratio + mix.transfer_ratio + mix.adversarial_ratio
    assert round(total, 4) == 1.0
    assert mix.transfer_ratio > 0.3


def test_difficulty_from_recent_passrate_thresholds():
    assert difficulty_from_recent_passrate([]) == 2
    assert difficulty_from_recent_passrate([0.9, 0.95]) == 5
    assert difficulty_from_recent_passrate([0.6, 0.7]) == 3
    assert difficulty_from_recent_passrate([0.2]) == 1


def test_allocate_task_kinds_preserves_total_and_minimums():
    alloc = allocate_task_kinds(6, CurriculumMix(0.5, 0.3, 0.2))
    assert sum(alloc.values()) == 6
    assert alloc["base"] >= 1
    assert alloc["transfer"] >= 1
    assert alloc["adversarial"] >= 1


def test_ensure_skill_coverage_adds_missing_nodes():
    graph = _sample_graph()
    bps = [
        TaskBlueprint(
            task_id="BP1",
            category="code",
            skills_required=["s1"],
            prerequisites=[],
            difficulty=2,
            expected_artifacts=["out"],
            safety_contract=[],
            tool_contract=[],
            eval_rubric=["ok"],
            prompt_template="do",
        )
    ]
    out = ensure_skill_coverage(graph, bps)
    covered = {sid for bp in out for sid in bp.skills_required}
    assert {"s1", "s2"}.issubset(covered)


def test_coverage_metrics_counts_skill_and_category_coverage():
    graph = _sample_graph()
    bps = [
        TaskBlueprint(
            task_id="BP1",
            category="code",
            skills_required=["s1"],
            prerequisites=[],
            difficulty=1,
            expected_artifacts=["out"],
            safety_contract=[],
            tool_contract=[],
            eval_rubric=["ok"],
            prompt_template="do",
        )
    ]
    metrics = coverage_metrics(graph, bps)
    assert metrics["skills_total"] == 2
    assert metrics["skills_tested"] == 1
    assert metrics["categories_total"] == 2
    assert metrics["categories_tested"] == 1
