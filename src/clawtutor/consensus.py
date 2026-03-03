"""多模型共识达成机制

将智囊团讨论的最终方案标准化为可执行的改进计划，
包含优先级排序、冲突解决和方案合并。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("clawtutor.consensus")


@dataclass
class Improvement:
    type: str  # "system_prompt" | "tool_format" | "few_shot" | "parameter" | "workflow"
    priority: int  # 1-5, 越高越优先
    description: str
    content: str
    expected_impact: str = ""
    root_causes: list[str] = field(default_factory=list)
    intervention_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "priority": self.priority,
            "description": self.description,
            "content": self.content,
            "expected_impact": self.expected_impact,
            "root_causes": self.root_causes,
            "intervention_id": self.intervention_id,
        }


@dataclass
class ImprovementPlan:
    system_prompt_changes: str = ""
    tool_adjustments: str = ""
    few_shot_examples: list[str] = field(default_factory=list)
    parameter_changes: dict[str, Any] = field(default_factory=dict)
    workflow_suggestions: str = ""
    improvements: list[Improvement] = field(default_factory=list)
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_prompt_changes": self.system_prompt_changes,
            "tool_adjustments": self.tool_adjustments,
            "few_shot_examples": self.few_shot_examples,
            "parameter_changes": self.parameter_changes,
            "workflow_suggestions": self.workflow_suggestions,
            "improvements": [imp.to_dict() for imp in self.improvements],
            "confidence": self.confidence,
        }


def normalize_plan(raw_plan: dict[str, Any]) -> ImprovementPlan:
    """将智囊团讨论的原始输出标准化为 ImprovementPlan"""
    plan = ImprovementPlan(
        system_prompt_changes=raw_plan.get("system_prompt_changes", ""),
        tool_adjustments=raw_plan.get("tool_adjustments", ""),
        few_shot_examples=raw_plan.get("few_shot_examples", []),
        parameter_changes=raw_plan.get("parameter_changes", {}),
        workflow_suggestions=raw_plan.get("workflow_suggestions", ""),
        confidence=float(raw_plan.get("confidence", 0.5)),
    )

    # 解析 raw_improvements（来自多个规划师的合并）
    for raw_imp in raw_plan.get("raw_improvements", []):
        if isinstance(raw_imp, dict):
            plan.improvements.append(Improvement(
                type=raw_imp.get("type", "workflow"),
                priority=int(raw_imp.get("priority", 3)),
                description=raw_imp.get("description", ""),
                content=raw_imp.get("content", ""),
                expected_impact=raw_imp.get("expected_impact", ""),
                root_causes=list(raw_imp.get("root_causes", [])),
                intervention_id=str(raw_imp.get("intervention_id", "")),
            ))

    # 按优先级排序
    plan.improvements.sort(key=lambda x: x.priority, reverse=True)

    # 从独立改进项中提取系统提示词修改（如果 plan 本身没有）
    if not plan.system_prompt_changes:
        prompt_imps = [i for i in plan.improvements if i.type == "system_prompt"]
        if prompt_imps:
            plan.system_prompt_changes = prompt_imps[0].content

    # 去重：合并相似的改进项
    plan.improvements = _deduplicate_improvements(plan.improvements)

    logger.info(
        "改进方案标准化完成: %d 项改进, 信心度 %.2f",
        len(plan.improvements), plan.confidence,
    )
    return plan


def merge_plans(plans: list[ImprovementPlan]) -> ImprovementPlan:
    """合并多个改进方案（当多轮讨论产生多个局部方案时使用）"""
    if not plans:
        return ImprovementPlan()
    if len(plans) == 1:
        return plans[0]

    merged = ImprovementPlan()
    # 取最高信心度方案的提示词修改
    plans.sort(key=lambda p: p.confidence, reverse=True)
    merged.system_prompt_changes = plans[0].system_prompt_changes
    merged.tool_adjustments = plans[0].tool_adjustments
    merged.workflow_suggestions = plans[0].workflow_suggestions
    merged.confidence = sum(p.confidence for p in plans) / len(plans)

    # 合并 few-shot 和参数
    seen_examples: set[str] = set()
    for p in plans:
        for ex in p.few_shot_examples:
            if ex not in seen_examples:
                merged.few_shot_examples.append(ex)
                seen_examples.add(ex)
        merged.parameter_changes.update(p.parameter_changes)

    # 合并所有改进项
    all_imps: list[Improvement] = []
    for p in plans:
        all_imps.extend(p.improvements)
    merged.improvements = _deduplicate_improvements(all_imps)

    return merged


def _deduplicate_improvements(improvements: list[Improvement]) -> list[Improvement]:
    """去除重复或高度相似的改进项"""
    if not improvements:
        return []
    seen_descs: set[str] = set()
    unique: list[Improvement] = []
    for imp in improvements:
        key = imp.description.strip().lower()[:80]
        if key not in seen_descs:
            seen_descs.add(key)
            unique.append(imp)
    unique.sort(key=lambda x: x.priority, reverse=True)
    return unique
