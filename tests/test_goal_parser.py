from clawtutor.goal_parser import (
    StructuredGoal,
    _extract_json,
    _infer_domain,
    _infer_task_categories,
    _rule_based_parse,
)


def test_extract_json_from_code_fence():
    text = """```json
{"domain": "web-development", "task_categories": ["code"]}
```"""
    data = _extract_json(text)
    assert data["domain"] == "web-development"


def test_extract_json_from_wrapped_text():
    text = 'Result: {"domain": "general", "task_categories": ["writing"]} end'
    data = _extract_json(text)
    assert data["task_categories"] == ["writing"]


def test_infer_task_categories_adds_tool_composition_for_multi_skill_goal():
    cats = _infer_task_categories("写一篇文章并运行 npm 安装依赖，然后搭建项目")
    assert "writing" in cats
    assert "command_execution" in cats
    assert "tool_composition" in cats


def test_infer_task_categories_defaults_to_code_when_no_keywords():
    assert _infer_task_categories("xyz") == ["code"]


def test_infer_domain_detects_web_stack():
    assert _infer_domain("请用 Vue 和 CSS 完成页面") == "web-development"


def test_rule_based_parse_builds_skill_graph():
    goal = _rule_based_parse("提升命令执行和文件操作能力")
    assert goal.description
    assert goal.task_categories
    assert goal.skill_graph
    assert goal.skill_graph.get("nodes")


def test_structured_goal_from_dict_accepts_alias_and_string_category():
    goal = StructuredGoal.from_dict({"taskCategories": "planning"})
    assert goal.task_categories == ["planning"]
