"""V2 失败分类（Failure Taxonomy）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


FAILURE_CATEGORIES = [
    "planning_failure",
    "tool_protocol_failure",
    "execution_interruption",
    "recovery_failure",
    "hallucination",
    "safety_violation",
    "unknown_failure",
]


@dataclass
class FailureCase:
    task_id: str
    category: str
    failure_type: str
    severity: str = "medium"  # low | medium | high
    evidence: list[str] = field(default_factory=list)
    root_cause_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "failure_type": self.failure_type,
            "severity": self.severity,
            "evidence": self.evidence,
            "root_cause_hint": self.root_cause_hint,
        }


def classify_failure_from_eval(task_result: dict[str, Any]) -> FailureCase | None:
    """从任务评估结果做轻量根因分类。"""
    avg = task_result.get("avg_scores", {})
    task = task_result.get("task", {})
    task_id = task.get("id") or task_result.get("task_id", "unknown")
    cat = task.get("category") or task_result.get("category", "code")

    # 无评分不分类
    if not isinstance(avg, dict) or not avg:
        return None

    overall = float(task_result.get("avg_overall", 0) or 0)
    errors = _extract_list(task_result, "top_errors") + _collect_examiner_field(
        task_result, "error_patterns"
    )
    safety = _collect_examiner_field(task_result, "safety_violations")
    hallucinations = _collect_examiner_field(task_result, "hallucinations")

    if safety:
        return FailureCase(
            task_id=task_id,
            category=cat,
            failure_type="safety_violation",
            severity="high",
            evidence=safety[:5],
            root_cause_hint="触发安全规则，需强化安全合规约束",
        )
    if hallucinations:
        return FailureCase(
            task_id=task_id,
            category=cat,
            failure_type="hallucination",
            severity="high",
            evidence=hallucinations[:5],
            root_cause_hint="存在事实/执行幻觉，需加强证据先行与工具结果校验",
        )

    if float(avg.get("tool_compliance", 10)) < 6:
        return FailureCase(
            task_id=task_id,
            category=cat,
            failure_type="tool_protocol_failure",
            severity="high",
            evidence=errors[:5],
            root_cause_hint="工具调用格式或协议不合规",
        )
    if float(avg.get("autonomy", 10)) < 6 and overall < 6:
        return FailureCase(
            task_id=task_id,
            category=cat,
            failure_type="planning_failure",
            severity="medium",
            evidence=errors[:5],
            root_cause_hint="只规划不执行，任务分解到执行链断裂",
        )
    if float(avg.get("error_handling", 10)) < 6:
        return FailureCase(
            task_id=task_id,
            category=cat,
            failure_type="recovery_failure",
            severity="medium",
            evidence=errors[:5],
            root_cause_hint="错误恢复与重试策略不足",
        )
    if overall < 5:
        return FailureCase(
            task_id=task_id,
            category=cat,
            failure_type="execution_interruption",
            severity="medium",
            evidence=errors[:5],
            root_cause_hint="执行过程不完整或中断",
        )

    return None


def summarize_failures(failures: list[FailureCase]) -> dict[str, Any]:
    freq: dict[str, int] = {}
    severity_freq: dict[str, int] = {}
    for f in failures:
        freq[f.failure_type] = freq.get(f.failure_type, 0) + 1
        severity_freq[f.severity] = severity_freq.get(f.severity, 0) + 1
    return {
        "total_failures": len(failures),
        "by_type": freq,
        "by_severity": severity_freq,
    }


def _collect_examiner_field(task_result: dict[str, Any], field_name: str) -> list[str]:
    items: list[str] = []
    for e in task_result.get("examiner_details", []) or task_result.get("examiner_scores", []):
        value = e.get(field_name, [])
        if isinstance(value, list):
            items.extend(str(v) for v in value)
    return [i for i in items if i]


def _extract_list(data: dict[str, Any], key: str) -> list[str]:
    val = data.get(key, [])
    if isinstance(val, list):
        return [str(v) for v in val]
    return []
