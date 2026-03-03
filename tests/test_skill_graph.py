from clawtutor.skill_graph import SkillGraph, TaskBlueprint, build_skill_graph_from_goal


def test_build_skill_graph_from_goal_creates_nodes_and_edges():
    graph = build_skill_graph_from_goal(
        {
            "task_categories": ["code", "planning"],
            "sub_goals": ["完成初始化"],
            "safety_rules": ["sandbox"],
        },
        "搭建项目",
    )
    assert graph.goal == "搭建项目"
    assert len(graph.nodes) == 3
    assert len(graph.edges) >= 2


def test_task_blueprint_render_description_replaces_context():
    bp = TaskBlueprint(
        task_id="BP1",
        category="code",
        skills_required=["s1"],
        prerequisites=[],
        difficulty=1,
        expected_artifacts=["ok"],
        safety_contract=[],
        tool_contract=[],
        eval_rubric=["done"],
        prompt_template="hello {name}",
        template_context={"name": "world"},
    )
    assert bp.render_description() == "hello world"


def test_skill_graph_from_dict_roundtrip_metadata():
    data = {
        "goal": "g",
        "nodes": [{"id": "a", "category": "code"}],
        "edges": [{"source": "a", "target": "b"}],
        "metadata": {"domain": "general"},
    }
    graph = SkillGraph.from_dict(data)
    assert graph.to_dict()["metadata"]["domain"] == "general"
