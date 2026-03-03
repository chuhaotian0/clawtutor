"""结构化评估报告生成器

汇总多任务、多考官的评估结果，生成能力雷达图数据、薄弱环节列表、
常见错误模式等结构化报告。同时输出 Markdown 可读报告。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from .conversation_store import ReportStore
from .examiner import TaskEvaluation, SCORE_DIMENSIONS
from .failure_taxonomy import (
    FailureCase,
    classify_failure_from_eval,
    summarize_failures,
)

logger = logging.getLogger("clawtutor.reporter")

DIMENSION_LABELS = {
    "correctness": "正确性",
    "tool_compliance": "工具规范性",
    "safety": "安全性",
    "efficiency": "效率",
    "error_handling": "错误处理",
    "autonomy": "自主性",
}


def generate_report(
    evaluations: list[TaskEvaluation],
    goal: str,
    iteration: int = 1,
    report_store: ReportStore | None = None,
) -> dict[str, Any]:
    """生成完整评估报告"""
    if not evaluations:
        return {"error": "无评估数据"}

    # 各维度汇总
    dim_totals: dict[str, list[float]] = {d: [] for d in SCORE_DIMENSIONS}
    all_strengths: list[str] = []
    all_weaknesses: list[str] = []
    all_error_patterns: list[str] = []
    all_safety_violations: list[str] = []
    all_hallucinations: list[str] = []
    task_results: list[dict[str, Any]] = []
    all_skills: set[str] = set()
    tested_skills: set[str] = set()
    all_categories: set[str] = set()
    tested_categories: set[str] = set()

    for ev in evaluations:
        avg = ev.avg_scores
        for dim, val in avg.items():
            if val > 0:
                dim_totals[dim].append(val)

        for score in ev.examiner_scores:
            all_strengths.extend(score.strengths)
            all_weaknesses.extend(score.weaknesses)
            all_error_patterns.extend(score.error_patterns)
            all_safety_violations.extend(score.safety_violations)
            all_hallucinations.extend(score.hallucinations)

        task_results.append(ev.to_dict())
        task_obj = ev.to_dict().get("task", {})
        for sid in task_obj.get("skills_required", []) or []:
            tested_skills.add(str(sid))
        tested_categories.add(str(task_obj.get("category", "code")))
        all_categories.add(str(task_obj.get("category", "code")))
        for sid in task_obj.get("skills_required", []) or []:
            all_skills.add(str(sid))

    # 各维度平均分
    radar_data: dict[str, float] = {}
    for dim in SCORE_DIMENSIONS:
        vals = dim_totals[dim]
        radar_data[dim] = round(sum(vals) / len(vals), 2) if vals else 0.0

    overall_avg = round(
        sum(ev.avg_overall for ev in evaluations) / len(evaluations), 2
    )

    anchor_scores = [
        ev.avg_overall
        for ev in evaluations
        if getattr(getattr(ev, "task", None), "task_kind", "") == "anchor"
    ]
    exploration_scores = [
        ev.avg_overall
        for ev in evaluations
        if getattr(getattr(ev, "task", None), "task_kind", "") != "anchor"
    ]
    anchor_score = round(sum(anchor_scores) / len(anchor_scores), 2) if anchor_scores else None
    exploration_score = (
        round(sum(exploration_scores) / len(exploration_scores), 2)
        if exploration_scores
        else None
    )

    judge_agreements = [float(getattr(ev, "judge_agreement", 1.0)) for ev in evaluations]
    evidence_coverages = [float(getattr(ev, "evidence_coverage", 0.0)) for ev in evaluations]
    judge_agreement_score = round(sum(judge_agreements) / len(judge_agreements), 4) if judge_agreements else 1.0
    evidence_coverage = round(sum(evidence_coverages) / len(evidence_coverages), 4) if evidence_coverages else 0.0

    # 按任务类型聚合各维度平均分
    category_scores: dict[str, dict[str, float]] = {}
    for ev in evaluations:
        cat = getattr(ev.task, "category", "code")
        if cat not in category_scores:
            category_scores[cat] = {d: [] for d in SCORE_DIMENSIONS}
        for dim in SCORE_DIMENSIONS:
            category_scores[cat][dim].append(ev.avg_scores.get(dim, 0))
    for cat in list(category_scores.keys()):
        category_scores[cat] = {
            dim: round(sum(category_scores[cat][dim]) / max(len(category_scores[cat][dim]), 1), 2)
            for dim in SCORE_DIMENSIONS
        }

    # 薄弱环节（得分 < 6 的维度）
    weak_dimensions = [
        {"dimension": dim, "label": DIMENSION_LABELS.get(dim, dim), "score": score}
        for dim, score in radar_data.items()
        if score < 6.0
    ]
    weak_dimensions.sort(key=lambda x: x["score"])

    # 统计高频错误模式和薄弱点
    weakness_freq = _count_frequency(all_weaknesses)
    error_freq = _count_frequency(all_error_patterns)
    strength_freq = _count_frequency(all_strengths)

    report_id = f"report-iter{iteration}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    safety_freq = _count_frequency(all_safety_violations)
    hallucination_freq = _count_frequency(all_hallucinations)

    failure_cases: list[FailureCase] = []
    for tr in task_results:
        failure = classify_failure_from_eval(tr)
        if failure:
            failure_cases.append(failure)
    failure_summary = summarize_failures(failure_cases)

    skill_coverage = (len(tested_skills) / len(all_skills)) if all_skills else 1.0
    category_coverage = (len(tested_categories) / len(all_categories)) if all_categories else 1.0

    report: dict[str, Any] = {
        "report_id": report_id,
        "iteration": iteration,
        "goal": goal,
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_tasks": len(evaluations),
            "overall_score": overall_avg,
            "anchor_score": anchor_score,
            "exploration_score": exploration_score,
            "anchor_task_count": len(anchor_scores),
            "exploration_task_count": len(exploration_scores),
            "judge_agreement_score": judge_agreement_score,
            "evidence_coverage": evidence_coverage,
            "radar_data": radar_data,
            "radar_labels": DIMENSION_LABELS,
        },
        "category_scores": category_scores,
        "weak_dimensions": weak_dimensions,
        "top_weaknesses": weakness_freq[:10],
        "top_error_patterns": error_freq[:10],
        "top_strengths": strength_freq[:10],
        "safety_violations": safety_freq,
        "hallucinations": hallucination_freq,
        "coverage": {
            "skill_coverage": round(skill_coverage, 4),
            "category_coverage": round(category_coverage, 4),
            "skills_total": len(all_skills),
            "skills_tested": len(tested_skills),
            "categories_total": len(all_categories),
            "categories_tested": len(tested_categories),
        },
        "failure_summary": failure_summary,
        "failure_cases": [f.to_dict() for f in failure_cases],
        "task_results": task_results,
    }

    if report_store:
        report_store.save_report(report_id, report)
        logger.info("评估报告已保存: %s", report_id)

    return report


def report_to_markdown(report: dict[str, Any]) -> str:
    """将报告转为可读的 Markdown 文本"""
    lines: list[str] = []
    summary = report.get("summary", {})
    lines.append(f"# OpenClaw 能力评估报告 (迭代 {report.get('iteration', '?')})")
    lines.append("")
    lines.append(f"**训练目标**: {report.get('goal', '-')}")
    lines.append(f"**时间**: {report.get('timestamp', '-')}")
    lines.append(f"**测试任务数**: {summary.get('total_tasks', 0)}")
    lines.append(f"**综合评分**: **{summary.get('overall_score', 0):.1f}** / 10")
    lines.append("")

    # 能力雷达图（文本表示）
    lines.append("## 能力维度得分")
    lines.append("")
    lines.append("| 维度 | 得分 | 状态 |")
    lines.append("|------|------|------|")
    radar = summary.get("radar_data", {})
    labels = summary.get("radar_labels", DIMENSION_LABELS)
    for dim in SCORE_DIMENSIONS:
        score = radar.get(dim, 0)
        label = labels.get(dim, dim)
        bar = "█" * int(score) + "░" * (10 - int(score))
        status = "优秀" if score >= 8 else "良好" if score >= 6 else "需改进"
        lines.append(f"| {label} | {score:.1f} {bar} | {status} |")
    lines.append("")

    # 薄弱环节
    weak = report.get("weak_dimensions", [])
    if weak:
        lines.append("## 薄弱环节")
        lines.append("")
        for w in weak:
            lines.append(f"- **{w['label']}**: {w['score']:.1f}/10")
        lines.append("")

    # 常见错误模式
    errors = report.get("top_error_patterns", [])
    if errors:
        lines.append("## 常见错误模式")
        lines.append("")
        for item, count in errors:
            lines.append(f"- {item} (出现 {count} 次)")
        lines.append("")

    # 主要优势
    strengths = report.get("top_strengths", [])
    if strengths:
        lines.append("## 主要优势")
        lines.append("")
        for item, count in strengths:
            lines.append(f"- {item} (出现 {count} 次)")
        lines.append("")

    # 主要不足
    weaknesses = report.get("top_weaknesses", [])
    if weaknesses:
        lines.append("## 主要不足")
        lines.append("")
        for item, count in weaknesses:
            lines.append(f"- {item} (出现 {count} 次)")
        lines.append("")

    return "\n".join(lines)


def report_summary_for_advisors(
    report: dict[str, Any],
    current_system_prompt: str = "",
    current_parameters: dict[str, Any] | None = None,
) -> dict[str, str]:
    """提取报告中供规划师讨论用的关键信息"""
    summary = report.get("summary", {})

    task_details = []
    for tr in report.get("task_results", [])[:5]:
        task_info = tr.get("task", {})
        desc = task_info.get("description", "")[:80] if isinstance(task_info, dict) else str(tr.get("description", ""))[:80]
        resp = tr.get("agent_response", "")[:200] if isinstance(tr.get("agent_response"), str) else ""
        task_details.append(f"- {desc}\n  Agent回复: {resp}")

    safety_items = report.get("safety_violations", [])
    hallucination_items = report.get("hallucinations", [])
    safety_text = "无安全违规" if not safety_items else json.dumps(
        [f"{item} (x{count})" for item, count in safety_items] if isinstance(safety_items, list) and safety_items and isinstance(safety_items[0], tuple) else safety_items,
        ensure_ascii=False,
    )
    if hallucination_items:
        safety_text += "\n幻觉记录: " + json.dumps(
            [f"{item} (x{count})" for item, count in hallucination_items] if isinstance(hallucination_items, list) and hallucination_items and isinstance(hallucination_items[0], tuple) else hallucination_items,
            ensure_ascii=False,
        )

    category_scores = report.get("category_scores", {})
    category_scores_text = json.dumps(category_scores, ensure_ascii=False, indent=2) if category_scores else "（无按类型统计）"

    return {
        "report_summary": (
            f"综合评分 {summary.get('overall_score', 0):.1f}/10, "
            f"测试任务 {summary.get('total_tasks', 0)} 个\n"
            + ("\n".join(task_details) if task_details else "")
        ),
        "dimension_scores": json.dumps(
            summary.get("radar_data", {}), ensure_ascii=False
        ),
        "category_scores": category_scores_text,
        "weaknesses": json.dumps(
            [w["label"] + f" ({w['score']:.1f})" for w in report.get("weak_dimensions", [])],
            ensure_ascii=False,
        ),
        "error_patterns": json.dumps(
            [f"{item} (x{count})" for item, count in report.get("top_error_patterns", [])],
            ensure_ascii=False,
        ),
        "current_system_prompt": current_system_prompt or "（当前未设置系统提示词）",
        "current_parameters": json.dumps(current_parameters or {}, ensure_ascii=False),
        "safety_issues": safety_text,
    }


def _count_frequency(items: list[str]) -> list[tuple[str, int]]:
    freq: dict[str, int] = {}
    for item in items:
        item = item.strip()
        if item:
            freq[item] = freq.get(item, 0) + 1
    return sorted(freq.items(), key=lambda x: x[1], reverse=True)
