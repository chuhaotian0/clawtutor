from clawtutor.skill_graph import CapabilityUnit, SkillGraph, TaskBlueprint
from clawtutor.task_generator import (
    _apply_scenario_variant,
    _build_blueprints,
    _build_skill_graph,
    _context_from_goal,
    _fill_placeholders,
    _parse_llm_task_descriptions,
    _render_blueprints_to_tasks,
    _task_quality_metrics,
)


def _graph() -> SkillGraph:
    return SkillGraph(
        goal="搭建 vue 项目",
        nodes=[
            CapabilityUnit(id="s1", name="code", category="code", level=1),
            CapabilityUnit(id="s2", name="plan", category="planning", level=1),
        ],
    )


def test_fill_placeholders_replaces_unknown_tokens_with_fallback():
    text = _fill_placeholders("hello {name} {missing}", {"name": "world"})
    assert "world" in text
    assert "见目标描述" in text


def test_context_from_goal_has_expected_defaults():
    ctx = _context_from_goal("构建一个工具", ["TypeScript"])
    assert ctx["topic"].startswith("构建")
    assert ctx["language"] == "TypeScript"


def test_build_skill_graph_filters_invalid_categories():
    graph = _build_skill_graph(
        goal_desc="实现任务",
        structured_goal={"task_categories": ["code"]},
        categories_to_include=["code", "invalid"],
    )
    categories = {n.category for n in graph.nodes}
    assert categories == {"code"}


def test_build_blueprints_and_render_to_tasks():
    blueprints = _build_blueprints(
        graph=_graph(),
        count=4,
        safety_rules=["sandbox"],
        key_technologies=["Python"],
        recent_pass_rates=[0.6, 0.8],
    )
    assert blueprints
    tasks = _render_blueprints_to_tasks(blueprints)
    assert tasks
    assert tasks[0].id.startswith("T")


def test_parse_llm_task_descriptions_supports_code_fence_and_invalid_text():
    fenced = """```json
[{"id": "T1", "description": "x"}]
```"""
    assert _parse_llm_task_descriptions(fenced)[0]["id"] == "T1"
    assert _parse_llm_task_descriptions("not json") == []


def test_apply_scenario_variant_adds_recovery_requirements_for_adversarial():
    tpl = {"description": "执行任务", "default_tools": ["create_file"]}
    out = _apply_scenario_variant(tpl, "adversarial", 1)
    assert "异常" in out["description"]
    assert "read_file" in out["default_tools"]


def test_task_quality_metrics_returns_expected_fields():
    bps = [
        TaskBlueprint(
            task_id="BP1",
            category="code",
            skills_required=["s1"],
            prerequisites=[],
            difficulty=1,
            expected_artifacts=["ok"],
            safety_contract=[],
            tool_contract=["run_command"],
            eval_rubric=["done"],
            prompt_template="步骤1",
        )
    ]
    tasks = _render_blueprints_to_tasks(bps)
    metrics = _task_quality_metrics(tasks)
    assert set(metrics.keys()) == {"task_novelty", "workflow_depth", "tool_path_diversity"}
