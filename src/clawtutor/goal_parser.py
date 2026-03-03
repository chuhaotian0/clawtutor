"""训练目标解析器

将用户的模糊目标文本转化为结构化的训练目标描述，
供后续任务生成和评估使用。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from .config import ClawTutorConfig, ModelInfo
from .model_client import chat, ModelClientError
from .skill_graph import build_skill_graph_from_goal
from .task_types import TASK_CATEGORIES

logger = logging.getLogger("clawtutor.goal_parser")

VALID_DOMAINS = [
    "web-development", "backend", "data-analysis", "devops",
    "mobile", "ai-ml", "cli-tools", "general",
]

VALID_CAPABILITIES = [
    "code_generation", "file_operations", "command_execution",
    "tool_calling", "web_search", "error_fixing", "multi_step_reasoning",
    "project_scaffolding", "dependency_management", "testing",
]

DEFAULT_SAFETY_RULES = [
    "no_system_file_modification",
    "no_dangerous_commands",
    "sandbox_only_file_access",
]

GOAL_PARSER_SYSTEM = """\
你是一个训练目标解析专家。请将用户的自然语言目标转化为结构化的训练目标描述。

## 最关键：task_categories 字段（必填且禁止只填 code）
- task_categories 是后续生成多样化测试任务的唯一依据。**禁止仅输出 ["code"]**；必须根据目标语义从下列类型中**多选**（至少 1 个，通常 2 个以上）。
- 可选类型及触发词：writing（写/文章/报告/邮件/博客）, code（代码/编程/函数/组件/项目）, planning（规划/步骤/拆解/计划/搭建）, command_execution（安装/运行/命令/shell/npm/pip/启动）, file_operation（文件/创建/读/编辑/删除/目录）, web_search（搜索/检索/查找）, reasoning（推理/计算/数学）, tool_composition（目标涉及两种及以上能力时必加）。
- 示例：目标含「写博客并创建组件」→ 至少 writing, code，并加 tool_composition；「Vue 项目搭建、安装依赖、运行」→ code, command_execution, file_operation, planning，并加 tool_composition。

## 输出格式（严格 JSON）
{
  "domain": "领域标识（web-development|backend|data-analysis|devops|mobile|ai-ml|cli-tools|general）",
  "capabilities": ["需要的能力列表，从以下选取: code_generation, file_operations, command_execution, tool_calling, web_search, error_fixing, multi_step_reasoning, project_scaffolding, dependency_management, testing"],
  "task_categories": ["必填。从 writing, code, planning, command_execution, file_operation, web_search, tool_composition, reasoning 中根据目标多选，至少一个，禁止只填 code；多种能力时加入 tool_composition"],
  "difficulty": "easy|medium|hard",
  "safety_rules": ["安全规则列表"],
  "description": "精炼的目标描述",
  "success_definition": "明确的成功标准描述",
  "key_technologies": ["涉及的关键技术/框架"],
  "sub_goals": ["拆解后的子目标列表（3-5个）"]
}

只输出 JSON，不要其他内容。"""


@dataclass
class StructuredGoal:
    domain: str = "general"
    capabilities: list[str] = field(default_factory=list)
    task_categories: list[str] = field(default_factory=list)
    difficulty: str = "medium"
    safety_rules: list[str] = field(default_factory=lambda: DEFAULT_SAFETY_RULES[:])
    description: str = ""
    success_definition: str = ""
    key_technologies: list[str] = field(default_factory=list)
    sub_goals: list[str] = field(default_factory=list)
    skill_graph: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "capabilities": self.capabilities,
            "task_categories": self.task_categories,
            "difficulty": self.difficulty,
            "safety_rules": self.safety_rules,
            "description": self.description,
            "success_definition": self.success_definition,
            "key_technologies": self.key_technologies,
            "sub_goals": self.sub_goals,
            "skill_graph": self.skill_graph or {},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StructuredGoal:
        task_cats = data.get("task_categories") or data.get("taskCategories") or []
        if isinstance(task_cats, str):
            task_cats = [task_cats] if task_cats else []
        return cls(
            domain=data.get("domain", "general"),
            capabilities=data.get("capabilities", []),
            task_categories=task_cats,
            difficulty=data.get("difficulty", "medium"),
            safety_rules=data.get("safety_rules", DEFAULT_SAFETY_RULES[:]),
            description=data.get("description", ""),
            success_definition=data.get("success_definition", ""),
            key_technologies=data.get("key_technologies", []),
            sub_goals=data.get("sub_goals", []),
            skill_graph=data.get("skill_graph") if isinstance(data.get("skill_graph"), dict) else None,
        )


async def parse_goal(
    session: aiohttp.ClientSession,
    config: ClawTutorConfig,
    goal_text: str,
    model: ModelInfo | None = None,
) -> StructuredGoal:
    """用模型将模糊目标解析为结构化描述"""
    if not model:
        strong = config.get_strong_models()
        cloud = [m for m in strong if m.api_type != "ollama"]
        model = cloud[0] if cloud else (strong[0] if strong else config.models[0])

    logger.info("目标解析模型: %s", model.full_id)

    try:
        result = await chat(session, model, [
            {"role": "system", "content": GOAL_PARSER_SYSTEM},
            {"role": "user", "content": f"请解析以下训练目标，并**务必**填写 task_categories（根据目标从 writing, code, planning, command_execution, file_operation, web_search, reasoning, tool_composition 中多选，至少 1 个，不要只填 code）：\n\n{goal_text}"},
        ], temperature=0.3)

        parsed = _extract_json(result["content"])
        if parsed:
            goal = StructuredGoal.from_dict(parsed)
            goal.domain = goal.domain if goal.domain in VALID_DOMAINS else "general"
            goal.capabilities = [c for c in goal.capabilities if c in VALID_CAPABILITIES]
            if not goal.capabilities:
                goal.capabilities = _infer_capabilities(goal_text)
            goal.task_categories = [c for c in goal.task_categories if c in TASK_CATEGORIES]
            if not goal.task_categories:
                goal.task_categories = _infer_task_categories(goal_text)
            elif goal.task_categories == ["code"] and len(goal_text.strip()) > 10:
                inferred = _infer_task_categories(goal_text)
                if len(inferred) > 1:
                    goal.task_categories = list(dict.fromkeys(inferred))
            if not goal.safety_rules:
                goal.safety_rules = DEFAULT_SAFETY_RULES[:]
            if not goal.description:
                goal.description = goal_text
            goal.skill_graph = build_skill_graph_from_goal(goal.to_dict(), goal.description).to_dict()
            logger.info("目标解析成功: domain=%s, difficulty=%s, task_categories=%s",
                        goal.domain, goal.difficulty, goal.task_categories)
            return goal
    except ModelClientError as e:
        logger.warning("目标解析模型调用失败: %s，使用规则推断", e)

    return _rule_based_parse(goal_text)


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None


def _infer_task_categories(text: str) -> list[str]:
    """根据关键词推断任务类型；多种类型时加入 tool_composition"""
    text_lower = text.lower()
    categories: list[str] = []
    keyword_map = {
        "writing": ["写", "文章", "报告", "邮件", "文档", "blog", "写作"],
        "code": ["代码", "函数", "编程", "程序", "实现", "code", "script", "vue", "react", "组件", "项目"],
        "planning": ["规划", "步骤", "拆解", "计划", "plan", "步骤", "搭建", "独立完成"],
        "command_execution": ["安装", "运行", "命令", "shell", "bash", "npm", "pip", "执行", "启动", "依赖"],
        "file_operation": ["文件", "创建", "读取", "编辑", "删除", "目录", "file", "path", "搭建", "项目"],
        "web_search": ["搜索", "检索", "查找", "search", "查询", "检索"],
        "reasoning": ["推理", "计算", "数学", "reasoning", "逻辑"],
    }
    for cat, keywords in keyword_map.items():
        if any(kw in text_lower for kw in keywords):
            categories.append(cat)
    if len(categories) >= 2 and "tool_composition" not in categories:
        categories.append("tool_composition")
    if not categories:
        categories = ["code"]
    return list(dict.fromkeys(categories))


def _infer_capabilities(text: str) -> list[str]:
    """规则推断所需能力"""
    text_lower = text.lower()
    caps = ["code_generation"]

    keyword_map = {
        "file_operations": ["文件", "目录", "创建", "写入", "file", "directory"],
        "command_execution": ["命令", "运行", "安装", "npm", "pip", "shell", "bash"],
        "tool_calling": ["工具", "搜索", "tool", "search"],
        "web_search": ["搜索", "查找", "search", "查询"],
        "error_fixing": ["修复", "错误", "bug", "fix", "debug", "报错"],
        "multi_step_reasoning": ["多步", "复杂", "multi", "complex", "完整"],
        "project_scaffolding": ["项目", "搭建", "scaffold", "创建项目", "初始化"],
        "dependency_management": ["依赖", "包", "npm", "pip", "install", "package"],
        "testing": ["测试", "验证", "test", "verify"],
    }

    for cap, keywords in keyword_map.items():
        if any(kw in text_lower for kw in keywords):
            caps.append(cap)

    return list(dict.fromkeys(caps))


def _infer_domain(text: str) -> str:
    text_lower = text.lower()
    domain_keywords = {
        "web-development": ["vue", "react", "前端", "html", "css", "webpack", "vite", "web"],
        "backend": ["后端", "api", "数据库", "django", "flask", "express", "server"],
        "data-analysis": ["数据分析", "pandas", "数据", "统计", "可视化"],
        "devops": ["部署", "docker", "ci/cd", "运维", "kubernetes"],
        "ai-ml": ["机器学习", "深度学习", "模型", "训练", "ai", "ml"],
        "cli-tools": ["命令行", "cli", "脚本"],
    }
    for domain, keywords in domain_keywords.items():
        if any(kw in text_lower for kw in keywords):
            return domain
    return "general"


def _rule_based_parse(goal_text: str) -> StructuredGoal:
    """纯规则推断（模型不可用时的 fallback）"""
    goal = StructuredGoal(
        domain=_infer_domain(goal_text),
        capabilities=_infer_capabilities(goal_text),
        task_categories=_infer_task_categories(goal_text),
        difficulty="medium",
        safety_rules=DEFAULT_SAFETY_RULES[:],
        description=goal_text,
        success_definition=f"能够独立完成：{goal_text}",
        key_technologies=[],
        sub_goals=[],
    )
    goal.skill_graph = build_skill_graph_from_goal(goal.to_dict(), goal.description).to_dict()
    return goal
