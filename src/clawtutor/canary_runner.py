"""V2 Canary 验证与回滚判定。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import aiohttp

from .config import ClawTutorConfig
from .conversation_store import ConversationStore, ReportStore
from .examiner import run_evaluation
from .reporter import generate_report
from .task_generator import TestTask
from .verifier import compare_reports


@dataclass
class CanaryResult:
    pass_ratio: float
    delta_score: float
    is_healthy: bool
    sample_size: int
    comparison: dict[str, Any]
    baseline_subset_report: dict[str, Any]
    canary_report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_ratio": self.pass_ratio,
            "delta_score": self.delta_score,
            "is_healthy": self.is_healthy,
            "sample_size": self.sample_size,
            "comparison": self.comparison,
            "baseline_subset_report": self.baseline_subset_report,
            "canary_report": self.canary_report,
        }


def pick_canary_tasks(tasks: list[TestTask], ratio: float = 0.2) -> list[TestTask]:
    if not tasks:
        return []
    count = max(1, int(len(tasks) * ratio))
    return tasks[:count]


async def run_canary_validation(
    session: aiohttp.ClientSession,
    config: ClawTutorConfig,
    tasks: list[TestTask],
    baseline_report: dict[str, Any],
    store: ConversationStore | None = None,
    report_store: ReportStore | None = None,
    use_websocket: bool = True,
    threshold_delta: float = -0.2,
) -> CanaryResult:
    """在小样本任务上验证改进是否健康。"""
    if not tasks:
        return CanaryResult(
            pass_ratio=0.0,
            delta_score=0.0,
            is_healthy=False,
            sample_size=0,
            comparison={},
            baseline_subset_report={},
            canary_report={},
        )

    evaluations = await run_evaluation(
        session=session,
        config=config,
        tasks=tasks,
        store=store,
        use_websocket=use_websocket,
    )
    canary_report = generate_report(
        evaluations=evaluations,
        goal=f"{config.goal.description} (canary)",
        iteration=0,
        report_store=report_store,
    )
    baseline_subset_report = _build_baseline_subset_report(baseline_report, tasks)
    comparison = compare_reports(
        baseline_subset_report,
        canary_report,
        mode="same_task_set",
        min_overall_delta=0.0,
        critical_dimensions=["correctness", "tool_compliance", "safety"],
        max_negative_dimension_delta=0.0,
        require_no_negative_drift=True,
    )
    delta_score = float(comparison.get("overall_delta", 0.0))
    healthy = bool(comparison.get("is_improved", False)) and delta_score >= threshold_delta
    passed = 1 if healthy else 0
    return CanaryResult(
        pass_ratio=passed / 1.0,
        delta_score=delta_score,
        is_healthy=healthy,
        sample_size=len(tasks),
        comparison=comparison,
        baseline_subset_report=baseline_subset_report,
        canary_report=canary_report,
    )


def _build_baseline_subset_report(
    baseline_report: dict[str, Any],
    canary_tasks: list[TestTask],
) -> dict[str, Any]:
    """从全量 baseline 报告提取与 canary 相同任务集合，保证可比性。"""
    canary_ids = {t.id for t in canary_tasks}
    task_results = baseline_report.get("task_results", []) or []
    subset = []
    for tr in task_results:
        task = tr.get("task", {}) if isinstance(tr, dict) else {}
        if task.get("id") in canary_ids:
            subset.append(tr)

    if not subset:
        return baseline_report

    before_summary = baseline_report.get("summary", {})
    dims = list((before_summary.get("radar_data") or {}).keys())
    radar: dict[str, float] = {}
    for dim in dims:
        vals = []
        for tr in subset:
            avg_scores = tr.get("avg_scores", {})
            if dim in avg_scores:
                vals.append(float(avg_scores.get(dim, 0)))
        radar[dim] = round(sum(vals) / len(vals), 2) if vals else 0.0

    overall_vals = [float(tr.get("avg_overall", 0.0)) for tr in subset]
    subset_summary = dict(before_summary)
    subset_summary["total_tasks"] = len(subset)
    subset_summary["radar_data"] = radar or before_summary.get("radar_data", {})
    subset_summary["overall_score"] = (
        round(sum(overall_vals) / len(overall_vals), 2)
        if overall_vals
        else float(before_summary.get("overall_score", 0.0))
    )

    subset_report = dict(baseline_report)
    subset_report["summary"] = subset_summary
    subset_report["task_results"] = subset
    subset_report["canary_subset_task_ids"] = sorted(canary_ids)
    return subset_report
