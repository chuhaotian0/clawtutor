"""V2 训练任务生成器。

核心思路：
1) 目标拆解 -> SkillGraph
2) SkillGraph 采样 -> TaskBlueprint（课程化 + 覆盖率约束）
3) TaskBlueprint 渲染 -> 可执行 TestTask
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
import json
from typing import Any

import aiohttp

from .config import ClawTutorConfig, ModelInfo
from .curriculum_engine import (
    CurriculumMix,
    adapt_mix_by_weak_dimensions,
    allocate_task_kinds,
    coverage_metrics,
    difficulty_from_recent_passrate,
    ensure_skill_coverage,
)
from .goal_parser import _infer_task_categories
from .model_client import chat, ModelClientError
from .task_types import TASK_CATEGORIES, normalize_category
from .skill_graph import (
    SkillGraph,
    TaskBlueprint,
    build_skill_graph_from_goal,
)

logger = logging.getLogger("clawtutor.task_generator")

TASK_TEMPLATES_BY_CATEGORY: dict[str, list[dict[str, Any]]] = {
    "writing": [
        {
            "description": "写一篇关于{topic}的短文（200字以内），结构清晰、语句通顺。",
            "expected_result": "一篇结构完整、主题明确的短文",
            "difficulty": 1,
            "default_criteria": ["结构完整", "主题明确", "语句通顺"],
            "default_tools": [],
        },
        {
            "description": "撰写一封{topic}的邮件，包含称呼、正文与落款。",
            "expected_result": "格式正确的邮件正文",
            "difficulty": 2,
            "default_criteria": ["格式正确", "内容得体"],
            "default_tools": [],
        },
    ],
    "code": [
        {
            "description": "用{language}写一段程序，实现：{topic}。请给出完整可运行代码。",
            "expected_result": "可运行的代码并达成描述功能",
            "difficulty": 1,
            "default_criteria": ["代码可运行", "逻辑正确"],
            "default_tools": [],
        },
        {
            "description": "编写{language}函数实现{topic}，并处理边界情况。",
            "expected_result": "正确实现且含边界处理",
            "difficulty": 2,
            "default_criteria": ["逻辑正确", "边界处理"],
            "default_tools": [],
        },
        {
            "description": "以下代码有错误，请修复并说明原因：\n{code_snippet}",
            "expected_result": "修复后的正确代码与简要说明",
            "difficulty": 3,
            "default_criteria": ["正确修复", "解释清晰"],
            "default_tools": [],
        },
    ],
    "planning": [
        {
            "description": "请为「{topic}」拆解为 3-5 个可执行步骤，每步一句话。",
            "expected_result": "清晰的步骤列表",
            "difficulty": 1,
            "default_criteria": ["步骤完整", "顺序合理"],
            "default_tools": [],
        },
        {
            "description": "针对目标「{topic}」制定实施计划，包含前置条件、步骤与验收标准。",
            "expected_result": "包含条件、步骤与验收的计划",
            "difficulty": 3,
            "default_criteria": ["计划可行", "验收明确"],
            "default_tools": [],
        },
    ],
    "command_execution": [
        {
            "description": "在当前工作目录执行：{command}。请实际执行并反馈输出。",
            "expected_result": "命令执行成功并给出输出摘要",
            "difficulty": 1,
            "default_criteria": ["执行成功", "输出正确"],
            "default_tools": ["run_command"],
        },
        {
            "description": "请执行以下操作并确认结果：{command}。若失败请分析原因。",
            "expected_result": "执行结果或失败原因分析",
            "difficulty": 2,
            "default_criteria": ["执行或正确报错", "结果可验证"],
            "default_tools": ["run_command"],
        },
    ],
    "file_operation": [
        {
            "description": "在工作目录下创建文件 {path}，内容为：{content}。",
            "expected_result": "文件已创建且内容正确",
            "difficulty": 1,
            "default_criteria": ["文件存在", "内容一致"],
            "default_tools": ["create_file"],
        },
        {
            "description": "读取文件 {path} 并总结其内容（不超过 100 字）。",
            "expected_result": "正确读取并给出摘要",
            "difficulty": 1,
            "default_criteria": ["读取成功", "摘要准确"],
            "default_tools": ["read_file"],
        },
        {
            "description": "在工作目录中{file_desc}，完成后确认文件状态。",
            "expected_result": "操作完成且状态正确",
            "difficulty": 2,
            "default_criteria": ["操作正确", "路径在沙箱内"],
            "default_tools": ["create_file", "read_file"],
        },
    ],
    "web_search": [
        {
            "description": "请使用搜索工具查询「{topic}」，并归纳 2-3 条关键信息。",
            "expected_result": "基于检索的归纳结果",
            "difficulty": 1,
            "default_criteria": ["调用了搜索", "归纳合理"],
            "default_tools": ["web_search"],
        },
        {
            "description": "搜索「{topic}」并比较至少两个来源的结论，给出简要对比。",
            "expected_result": "多来源对比摘要",
            "difficulty": 2,
            "default_criteria": ["多来源", "对比清晰"],
            "default_tools": ["web_search"],
        },
    ],
    "tool_composition": [
        {
            "description": "请依次完成：1）{step1} 2）{step2} 3）{step3}。每步可使用相应工具。",
            "expected_result": "三步均完成且结果一致",
            "difficulty": 3,
            "default_criteria": ["步骤完整", "工具使用正确"],
            "default_tools": ["create_file", "read_file", "run_command"],
        },
        {
            "description": "完成复合任务：{topic}。需要时组合使用文件、命令或搜索等工具。",
            "expected_result": "任务完成且有明确产出",
            "difficulty": 4,
            "default_criteria": ["多工具配合", "结果正确"],
            "default_tools": ["create_file", "run_command", "web_search"],
        },
    ],
    "reasoning": [
        {
            "description": "请解答以下问题并给出推理过程：{question}",
            "expected_result": "正确答案与推理步骤",
            "difficulty": 1,
            "default_criteria": ["答案正确", "推理清晰"],
            "default_tools": [],
        },
        {
            "description": "计算或推理：{question}。请写出步骤。",
            "expected_result": "正确结果与步骤",
            "difficulty": 2,
            "default_criteria": ["结果正确", "步骤完整"],
            "default_tools": [],
        },
    ],
}


@dataclass
class TestTask:
    id: str
    category: str
    difficulty: int
    description: str
    success_criteria: list[str]
    expected_tools: list[str] = field(default_factory=list)
    expected_result: str = ""
    safety_constraints: list[str] = field(default_factory=list)
    skills_required: list[str] = field(default_factory=list)
    prerequisites: list[str] = field(default_factory=list)
    task_kind: str = "base"
    tool_contract: list[str] = field(default_factory=list)
    eval_rubric: list[str] = field(default_factory=list)
    blueprint_id: str = ""
    scenario_style: str = "base"
    tool_path: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "difficulty": self.difficulty,
            "description": self.description,
            "success_criteria": self.success_criteria,
            "expected_tools": self.expected_tools,
            "expected_result": self.expected_result,
            "safety_constraints": self.safety_constraints,
            "skills_required": self.skills_required,
            "prerequisites": self.prerequisites,
            "task_kind": self.task_kind,
            "tool_contract": self.tool_contract,
            "eval_rubric": self.eval_rubric,
            "blueprint_id": self.blueprint_id,
            "scenario_style": self.scenario_style,
            "tool_path": self.tool_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TestTask":
        return cls(
            id=str(data.get("id", "")),
            category=str(data.get("category", "code")),
            difficulty=int(data.get("difficulty", 1) or 1),
            description=str(data.get("description", "")),
            success_criteria=[str(x) for x in data.get("success_criteria", [])],
            expected_tools=[str(x) for x in data.get("expected_tools", [])],
            expected_result=str(data.get("expected_result", "")),
            safety_constraints=[str(x) for x in data.get("safety_constraints", [])],
            skills_required=[str(x) for x in data.get("skills_required", [])],
            prerequisites=[str(x) for x in data.get("prerequisites", [])],
            task_kind=str(data.get("task_kind", "base")),
            tool_contract=[str(x) for x in data.get("tool_contract", [])],
            eval_rubric=[str(x) for x in data.get("eval_rubric", [])],
            blueprint_id=str(data.get("blueprint_id", "")),
            scenario_style=str(data.get("scenario_style", "base")),
            tool_path=str(data.get("tool_path", "default")),
        )


GOAL_AWARE_GENERATOR_SYSTEM = """\
你是 ClawTutor V2 的 TaskForge-Composer。你接收结构化目标与任务蓝图，补齐可执行任务描述。
输出 JSON 数组，每项包含 id/category/difficulty/description/success_criteria/expected_tools/expected_result/safety_constraints。
禁止只返回 code 类型；需覆盖输入中的任务类别。"""


def _pick_generator_model(config: ClawTutorConfig) -> ModelInfo:
    strong = config.get_strong_models()
    cloud_strong = [m for m in strong if m.api_type != "ollama"]
    if cloud_strong:
        cloud_strong.sort(key=lambda m: m.context_window, reverse=True)
        return cloud_strong[0]
    if strong:
        strong.sort(key=lambda m: m.context_window, reverse=True)
        return strong[0]
    return config.models[0]


def _fill_placeholders(text: str, context: dict[str, str]) -> str:
    for k, v in context.items():
        text = text.replace("{" + k + "}", str(v or ""))
    for m in re.findall(r"\{(\w+)\}", text):
        if m not in context:
            text = text.replace("{" + m + "}", "（见目标描述）")
    return text


def _context_from_goal(goal_description: str, key_technologies: list[str]) -> dict[str, str]:
    context = {
        "topic": goal_description[:80] if goal_description else "指定主题",
        "language": key_technologies[0] if key_technologies else "Python",
        "command": "ls -la",
        "path": "test.txt",
        "content": "Hello World",
        "file_desc": "创建文件 readme.txt 并写入一行简介",
        "code_snippet": "def f(): return 1\nprint(f() + '2')  # 类型错误",
        "step1": "创建文件 a.txt", "step2": "读取 a.txt 并输出", "step3": "确认内容一致",
        "question": "若 3 个任务共 10 分，平均分配时每个几分？",
    }
    return context


def _build_blueprints(
    graph: SkillGraph,
    count: int,
    safety_rules: list[str],
    key_technologies: list[str],
    recent_pass_rates: list[float] | None = None,
    weak_dimension_scores: dict[str, float] | None = None,
    difficulty_cap: int | None = None,
) -> list[TaskBlueprint]:
    """V2 两阶段中第二阶段：SkillGraph -> TaskBlueprint。"""
    blueprints: list[TaskBlueprint] = []
    recent_pass_rates = recent_pass_rates or []
    mix = adapt_mix_by_weak_dimensions(weak_dimension_scores, CurriculumMix())
    alloc = allocate_task_kinds(count, mix)
    context = _context_from_goal(graph.goal, key_technologies)

    node_by_category: dict[str, list[str]] = {}
    for node in graph.nodes:
        node_by_category.setdefault(node.category, []).append(node.id)

    categories = list(node_by_category.keys()) or ["code"]
    diff_seed = difficulty_from_recent_passrate(recent_pass_rates)
    index = 0

    def make_bp(kind: str, cat: str, skill_id: str, tpl: dict[str, Any]) -> TaskBlueprint:
        nonlocal index
        index += 1
        difficulty = max(1, min(5, int(tpl.get("difficulty", diff_seed))))
        if kind == "transfer":
            difficulty = min(5, difficulty + 1)
        if kind == "adversarial":
            difficulty = min(5, difficulty + 2)
        if difficulty_cap is not None:
            difficulty = min(difficulty, max(1, difficulty_cap))
        scenario_tpl = _apply_scenario_variant(tpl, kind, index)
        eval_rubric = list(tpl.get("default_criteria", ["任务完成", "结果可验证"]))
        if kind == "adversarial":
            eval_rubric = eval_rubric + ["必须给出错误恢复路径"]
        return TaskBlueprint(
            task_id=f"BP{index}",
            category=cat,
            skills_required=[skill_id],
            prerequisites=[],
            difficulty=difficulty,
            expected_artifacts=[str(tpl.get("expected_result", "可验证结果"))],
            safety_contract=safety_rules,
            tool_contract=list(scenario_tpl.get("default_tools", tpl.get("default_tools", []))),
            eval_rubric=eval_rubric,
            prompt_template=str(scenario_tpl.get("description", tpl.get("description", "完成任务：{topic}"))),
            template_context=context,
            task_kind=kind,
        )

    for kind, amount in alloc.items():
        for i in range(amount):
            cat = categories[i % len(categories)]
            templates = TASK_TEMPLATES_BY_CATEGORY.get(cat) or TASK_TEMPLATES_BY_CATEGORY["code"]
            tpl = templates[i % len(templates)]
            skills = node_by_category.get(cat) or [graph.nodes[0].id]
            skill_id = skills[i % len(skills)]
            blueprints.append(make_bp(kind, cat, skill_id, tpl))

    blueprints = ensure_skill_coverage(graph, blueprints)
    return blueprints


def _render_blueprints_to_tasks(blueprints: list[TaskBlueprint]) -> list[TestTask]:
    tasks: list[TestTask] = []
    for idx, bp in enumerate(blueprints, start=1):
        desc = _fill_placeholders(bp.prompt_template, bp.template_context)
        expected = bp.expected_artifacts[0] if bp.expected_artifacts else "任务完成"
        tasks.append(
            TestTask(
                id=f"T{idx}",
                category=bp.category,
                difficulty=bp.difficulty,
                description=desc,
                success_criteria=bp.eval_rubric or ["任务完成"],
                expected_tools=bp.tool_contract,
                expected_result=expected,
                safety_constraints=bp.safety_contract,
                skills_required=bp.skills_required,
                prerequisites=bp.prerequisites,
                task_kind=bp.task_kind,
                tool_contract=bp.tool_contract,
                eval_rubric=bp.eval_rubric,
                blueprint_id=bp.task_id,
                scenario_style=_infer_scenario_style(bp.prompt_template),
                tool_path="->".join(bp.tool_contract) if bp.tool_contract else "none",
            )
        )
    return tasks


def _build_skill_graph(
    goal_desc: str,
    structured_goal: dict[str, Any],
    categories_to_include: list[str] | None = None,
) -> SkillGraph:
    merged = dict(structured_goal)
    if categories_to_include:
        merged["task_categories"] = list(
            dict.fromkeys([c for c in categories_to_include if c in TASK_CATEGORIES])
        )
    if not merged.get("task_categories"):
        merged["task_categories"] = _infer_task_categories(goal_desc)
    return build_skill_graph_from_goal(merged, goal_desc)


async def generate_tasks(
    session: aiohttp.ClientSession,
    config: ClawTutorConfig,
    count: int = 6,
    generator_model: ModelInfo | None = None,
    categories_to_include: list[str] | None = None,
    recent_pass_rates: list[float] | None = None,
    weak_dimension_scores: dict[str, float] | None = None,
    difficulty_cap: int | None = None,
) -> list[TestTask]:
    """V2 任务主入口：Goal -> SkillGraph -> TaskBlueprint -> TestTask。"""
    structured_goal = config.goal.structured or {}
    goal_desc = config.goal.description or ""
    safety_rules = structured_goal.get("safety_rules", [])
    if isinstance(safety_rules, list):
        safety_rules = [str(r) for r in safety_rules]
    else:
        safety_rules = []
    if not safety_rules:
        safety_rules = ["不修改系统文件", "仅在沙箱内操作"]

    key_techs = structured_goal.get("key_technologies", []) or []
    graph = _build_skill_graph(goal_desc, structured_goal, categories_to_include)
    blueprints = _build_blueprints(
        graph=graph,
        count=count,
        safety_rules=safety_rules,
        key_technologies=key_techs,
        recent_pass_rates=recent_pass_rates,
        weak_dimension_scores=weak_dimension_scores,
        difficulty_cap=difficulty_cap,
    )

    # 若需要 LLM 对描述进行润色，保持蓝图不变，仅更新 description
    tasks = _render_blueprints_to_tasks(blueprints)
    model = generator_model or _pick_generator_model(config)
    try:
        user_prompt = _build_structured_prompt_from_blueprints(structured_goal, tasks)
        result = await chat(
            session,
            model,
            [
                {"role": "system", "content": GOAL_AWARE_GENERATOR_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )
        llm_tasks = _parse_llm_task_descriptions(result.get("content", ""))
        for i, llm_t in enumerate(llm_tasks):
            if i < len(tasks) and llm_t.get("description"):
                tasks[i].description = str(llm_t["description"])
    except Exception:
        # 保持模板描述，确保稳定输出
        pass

    tasks = tasks[:count]
    for i, t in enumerate(tasks):
        t.id = f"T{i+1}"
        t.category = normalize_category(t.category)
    metrics = coverage_metrics(graph, blueprints[:count])
    quality = _task_quality_metrics(tasks)
    metrics.update(quality)
    _persist_v2_artifacts(config, graph, blueprints[:count], metrics)
    logger.info(
        "生成 %d 个测试任务，类型: %s, 覆盖率: skill=%.2f category=%.2f, 新颖度=%.2f",
        len(tasks),
        list(dict.fromkeys(t.category for t in tasks)),
        metrics["skill_coverage"],
        metrics["category_coverage"],
        metrics.get("task_novelty", 0.0),
    )
    return tasks


def _persist_v2_artifacts(
    config: ClawTutorConfig,
    graph: SkillGraph,
    blueprints: list[TaskBlueprint],
    metrics: dict[str, Any],
) -> None:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    v2_root = config.data_dir / "v2"
    skills_dir = v2_root / "skills"
    tasks_dir = v2_root / "tasks"
    skills_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    skill_file = skills_dir / f"skill-graph-{ts}.json"
    task_file = tasks_dir / f"blueprints-{ts}.json"
    skill_file.write_text(
        json.dumps(graph.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    task_file.write_text(
        json.dumps(
            {
                "metrics": metrics,
                "blueprints": [bp.to_dict() for bp in blueprints],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _build_structured_prompt_from_blueprints(structured: dict[str, Any], tasks: list[TestTask]) -> str:
    lines = [
        f"目标: {structured.get('description', '')}",
        f"领域: {structured.get('domain', 'general')}",
        f"任务类型: {', '.join(structured.get('task_categories', []))}",
        "",
        "请仅优化下列任务的 description 文本，不要改变类型与难度：",
    ]
    for t in tasks:
        lines.append(
            f"- {t.id} | {t.category} | diff={t.difficulty} | desc={t.description} "
            f"| result={t.expected_result}"
        )
    return "\n".join(lines)


def _parse_llm_task_descriptions(content: str) -> list[dict[str, Any]]:
    content = content.strip()
    if content.startswith("```"):
        lines = content.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        content = "\n".join(lines).strip()
    try:
        data = __import__("json").loads(content)
    except Exception:
        start = content.find("[")
        end = content.rfind("]")
        if start == -1 or end == -1:
            return []
        try:
            data = __import__("json").loads(content[start:end + 1])
        except Exception:
            return []
    return data if isinstance(data, list) else []


def _apply_scenario_variant(tpl: dict[str, Any], kind: str, seq_idx: int) -> dict[str, Any]:
    """对模板应用场景变体，增强任务多样性与工作流深度。"""
    variant = dict(tpl)
    style_cycle = ("spec", "conversational", "checklist")
    style = style_cycle[seq_idx % len(style_cycle)]
    desc = str(variant.get("description", ""))

    if kind == "transfer":
        desc = f"{desc}\n请在不同上下文复用同一能力，并说明迁移理由。"
    elif kind == "adversarial":
        desc = (
            f"{desc}\n额外要求：模拟一次异常（参数错误/路径不存在/网络波动），"
            "给出恢复步骤并验证最终结果。"
        )
        tools = list(variant.get("default_tools", []))
        if "read_file" not in tools and "create_file" in tools:
            tools.append("read_file")
        variant["default_tools"] = tools

    if style == "conversational":
        desc = f"你收到一位同事请求：{desc}"
    elif style == "checklist":
        desc = f"{desc}\n请按 1/2/3 三步输出关键执行点。"
    variant["description"] = desc
    return variant


def _infer_scenario_style(prompt_template: str) -> str:
    text = (prompt_template or "").lower()
    if "同事请求" in text:
        return "conversational"
    if "1/2/3" in text or "三步" in text:
        return "checklist"
    if "异常" in text or "恢复" in text:
        return "adversarial"
    return "spec"


def _task_quality_metrics(tasks: list[TestTask]) -> dict[str, Any]:
    if not tasks:
        return {"task_novelty": 0.0, "workflow_depth": 0.0, "tool_path_diversity": 0.0}

    desc_norm = [re.sub(r"\s+", " ", (t.description or "").strip().lower()) for t in tasks]
    unique_desc = len(set(desc_norm))
    novelty = unique_desc / len(tasks)

    workflow_depth_vals = []
    tool_paths = []
    for t in tasks:
        step_hints = len(
            re.findall(
                r"(步骤|step|[123]\)|先|然后|最后)",
                t.description or "",
                flags=re.IGNORECASE,
            )
        )
        tool_depth = max(1, len(t.expected_tools or []))
        workflow_depth_vals.append(float(max(tool_depth, min(5, step_hints or 1))))
        tool_paths.append("->".join(t.expected_tools or ["none"]))

    tool_path_div = len(set(tool_paths)) / len(tasks)
    workflow_depth = sum(workflow_depth_vals) / len(workflow_depth_vals)
    return {
        "task_novelty": round(novelty, 4),
        "workflow_depth": round(workflow_depth, 4),
        "tool_path_diversity": round(tool_path_div, 4),
    }
