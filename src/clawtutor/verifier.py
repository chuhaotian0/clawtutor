"""改进效果对比验证

使用相同的测试任务和考官，对比改进前后的评估结果，
判断改进方案是否有效。
"""

from __future__ import annotations

import logging
import statistics
from typing import Any

import aiohttp

from .config import ClawTutorConfig
from .conversation_store import ConversationStore, ReportStore
from .examiner import run_evaluation, TaskEvaluation, SCORE_DIMENSIONS
from .reporter import generate_report, report_to_markdown
from .task_generator import TestTask

logger = logging.getLogger("clawtutor.verifier")


def compare_reports(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    mode: str = "default",
    min_overall_delta: float = 0.5,
    critical_dimensions: list[str] | None = None,
    max_negative_dimension_delta: float = -0.3,
    require_no_negative_drift: bool = False,
    consecutive_required: int = 1,
    previous_improved_rounds: int = 0,
    recent_overall_deltas: list[float] | None = None,
    min_confidence: float = 0.55,
) -> dict[str, Any]:
    """对比两次评估报告，生成改进效果分析"""
    before_summary = before.get("summary", {})
    after_summary = after.get("summary", {})

    before_radar = before_summary.get("radar_data", {})
    after_radar = after_summary.get("radar_data", {})

    before_overall = before_summary.get("overall_score", 0)
    after_overall = after_summary.get("overall_score", 0)

    dimension_changes: dict[str, dict[str, float]] = {}
    for dim in SCORE_DIMENSIONS:
        b = before_radar.get(dim, 0)
        a = after_radar.get(dim, 0)
        dimension_changes[dim] = {
            "before": b,
            "after": a,
            "delta": round(a - b, 2),
            "improved": a > b,
        }

    improved_dims = [d for d, v in dimension_changes.items() if v["improved"]]
    degraded_dims = [d for d, v in dimension_changes.items() if v["delta"] < 0]

    overall_delta = round(after_overall - before_overall, 2)
    critical_dimensions = critical_dimensions or ["correctness", "tool_compliance", "safety"]

    critical_degraded = [
        dim for dim in critical_dimensions
        if dimension_changes.get(dim, {}).get("delta", 0) < max_negative_dimension_delta
    ]
    has_negative_drift = overall_delta < 0 or any(
        dimension_changes.get(dim, {}).get("delta", 0) < 0 for dim in critical_dimensions
    )

    base_improved = overall_delta >= min_overall_delta and not critical_degraded
    if require_no_negative_drift:
        base_improved = base_improved and not has_negative_drift

    confidence = _estimate_improvement_confidence(
        overall_delta=overall_delta,
        dimension_changes=dimension_changes,
        recent_overall_deltas=recent_overall_deltas or [],
    )

    improved_streak = (previous_improved_rounds + 1) if base_improved else 0
    streak_ok = improved_streak >= max(1, consecutive_required)
    confidence_ok = confidence >= min_confidence
    is_improved = base_improved and streak_ok and confidence_ok

    return {
        "before_overall": before_overall,
        "after_overall": after_overall,
        "overall_delta": overall_delta,
        "is_improved": is_improved,
        "baseline_mode": mode,
        "decision": {
            "min_overall_delta": min_overall_delta,
            "critical_dimensions": critical_dimensions,
            "critical_degraded_dimensions": critical_degraded,
            "require_no_negative_drift": require_no_negative_drift,
            "has_negative_drift": has_negative_drift,
            "consecutive_required": max(1, consecutive_required),
            "previous_improved_rounds": previous_improved_rounds,
            "improved_streak": improved_streak,
            "streak_ok": streak_ok,
            "confidence": confidence,
            "min_confidence": min_confidence,
            "confidence_ok": confidence_ok,
        },
        "dimension_changes": dimension_changes,
        "improved_dimensions": improved_dims,
        "degraded_dimensions": degraded_dims,
        "recommendation": _make_recommendation(
            overall_delta,
            dimension_changes,
            critical_degraded=critical_degraded,
            require_no_negative_drift=require_no_negative_drift,
            streak_ok=streak_ok,
            confidence=confidence,
            min_confidence=min_confidence,
        ),
    }


async def verify_improvement(
    session: aiohttp.ClientSession,
    config: ClawTutorConfig,
    tasks: list[TestTask],
    before_report: dict[str, Any],
    iteration: int,
    store: ConversationStore | None = None,
    report_store: ReportStore | None = None,
    use_websocket: bool = True,
    previous_improved_rounds: int = 0,
    consecutive_required: int = 2,
    recent_overall_deltas: list[float] | None = None,
    min_confidence: float = 0.55,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """运行验证流程：重新评估 + 对比

    Returns:
        (after_report, comparison)
    """
    logger.info("开始验证测试 (迭代 %d), %d 个任务", iteration, len(tasks))

    evaluations = await run_evaluation(
        session, config, tasks, store, use_websocket=use_websocket,
    )

    after_report = generate_report(
        evaluations,
        goal=config.goal.description,
        iteration=iteration,
        report_store=report_store,
    )

    comparison = compare_reports(
        before_report,
        after_report,
        mode="verify",
        min_overall_delta=0.3,
        critical_dimensions=["correctness", "tool_compliance", "safety"],
        max_negative_dimension_delta=-0.2,
        require_no_negative_drift=False,
        consecutive_required=consecutive_required,
        previous_improved_rounds=previous_improved_rounds,
        recent_overall_deltas=recent_overall_deltas or [],
        min_confidence=min_confidence,
    )

    logger.info(
        "验证完成: 综合评分 %.1f -> %.1f (Δ%+.1f), %s",
        comparison["before_overall"],
        comparison["after_overall"],
        comparison["overall_delta"],
        "有提升" if comparison["is_improved"] else "未达预期",
    )

    return after_report, comparison


def comparison_to_markdown(comparison: dict[str, Any]) -> str:
    """将对比结果转为 Markdown"""
    lines: list[str] = []
    lines.append("# 改进效果对比")
    lines.append("")

    delta = comparison["overall_delta"]
    icon = "+" if delta > 0 else ""
    lines.append(f"**综合评分**: {comparison['before_overall']:.1f} -> "
                  f"{comparison['after_overall']:.1f} ({icon}{delta:.1f})")
    lines.append(f"**判定**: {'有效提升' if comparison['is_improved'] else '未达预期'}")
    lines.append("")

    lines.append("## 各维度变化")
    lines.append("")
    lines.append("| 维度 | 改进前 | 改进后 | 变化 | 状态 |")
    lines.append("|------|--------|--------|------|------|")

    from .reporter import DIMENSION_LABELS
    for dim, change in comparison["dimension_changes"].items():
        label = DIMENSION_LABELS.get(dim, dim)
        d = change["delta"]
        icon = "+" if d > 0 else ""
        status = "提升" if d > 0.5 else "下降" if d < -0.5 else "持平"
        lines.append(f"| {label} | {change['before']:.1f} | {change['after']:.1f} "
                      f"| {icon}{d:.1f} | {status} |")

    lines.append("")
    lines.append(f"**建议**: {comparison['recommendation']}")
    return "\n".join(lines)


def _make_recommendation(
    overall_delta: float,
    dim_changes: dict[str, dict[str, float]],
    *,
    critical_degraded: list[str] | None = None,
    require_no_negative_drift: bool = False,
    streak_ok: bool = True,
    confidence: float = 1.0,
    min_confidence: float = 0.55,
) -> str:
    critical_degraded = critical_degraded or []
    if critical_degraded:
        return (
            f"关键维度出现退化: {', '.join(critical_degraded)}。"
            "建议回滚并先修复关键能力后再尝试新方案。"
        )
    if require_no_negative_drift and overall_delta < 0:
        return "当前门禁要求无负向漂移，建议回滚并缩小改动范围。"
    if not streak_ok:
        return "本轮虽有改善信号，但尚未满足连续轮次确认，建议保守观察一轮。"
    if confidence < min_confidence:
        return f"当前改善置信度仅 {confidence:.2f}，建议继续收集一轮验证样本后再放量。"
    if overall_delta >= 2.0:
        return "改进效果显著，建议保持当前方案并进入下一轮精细优化。"
    elif overall_delta >= 0.5:
        degraded = [d for d, v in dim_changes.items() if v["delta"] < -0.5]
        if degraded:
            return (
                f"整体有提升但以下维度出现退化: {', '.join(degraded)}。"
                "建议下一轮重点关注退化维度。"
            )
        return "改进有效但幅度有限，建议继续迭代优化。"
    elif overall_delta >= -0.5:
        return "改进效果不明显，建议调整改进策略后重试。"
    else:
        return "改进后出现退化，建议回滚到之前的配置并重新分析问题。"


def _estimate_improvement_confidence(
    overall_delta: float,
    dimension_changes: dict[str, dict[str, float]],
    recent_overall_deltas: list[float],
) -> float:
    """估计改进置信度（0-1）。"""
    dim_deltas = [float(v.get("delta", 0.0)) for v in dimension_changes.values()]
    positive_dims = sum(1 for d in dim_deltas if d > 0)
    negative_dims = sum(1 for d in dim_deltas if d < 0)
    dim_balance = (positive_dims + 1) / (positive_dims + negative_dims + 2)

    if recent_overall_deltas:
        sample = recent_overall_deltas[-5:]
        vol = statistics.pstdev(sample) if len(sample) > 1 else 0.0
    else:
        vol = 0.0

    trend_bonus = 0.0
    if recent_overall_deltas:
        trend_bonus = 0.08 if (sum(recent_overall_deltas[-3:]) >= 0) else -0.08

    score = (
        0.45
        + min(0.25, max(-0.15, overall_delta * 0.12))
        + (dim_balance - 0.5) * 0.3
        - min(0.2, vol * 0.15)
        + trend_bonus
    )
    return round(max(0.0, min(1.0, score)), 4)
