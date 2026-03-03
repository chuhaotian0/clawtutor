"""V2 课程化任务编排引擎。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .skill_graph import SkillGraph, TaskBlueprint


@dataclass
class CurriculumMix:
    base_ratio: float = 0.5
    transfer_ratio: float = 0.3
    adversarial_ratio: float = 0.2


def adapt_mix_by_weak_dimensions(
    weak_dimension_scores: dict[str, float] | None = None,
    default_mix: CurriculumMix | None = None,
) -> CurriculumMix:
    """根据薄弱维度动态调整课程配比。"""
    mix = default_mix or CurriculumMix()
    weak_dimension_scores = weak_dimension_scores or {}
    if not weak_dimension_scores:
        return mix

    error_handling = float(weak_dimension_scores.get("error_handling", 10.0))
    autonomy = float(weak_dimension_scores.get("autonomy", 10.0))
    tool_compliance = float(weak_dimension_scores.get("tool_compliance", 10.0))

    base = mix.base_ratio
    transfer = mix.transfer_ratio
    adversarial = mix.adversarial_ratio

    # 错误处理/自主性偏弱时提高迁移与对抗任务占比
    if error_handling < 6.0 or autonomy < 6.0:
        transfer += 0.08
        adversarial += 0.07
        base -= 0.15
    # 工具规范偏弱时增加对抗任务，以覆盖异常工具路径
    if tool_compliance < 6.0:
        adversarial += 0.05
        base -= 0.05

    base = max(0.2, base)
    transfer = max(0.15, transfer)
    adversarial = max(0.1, adversarial)
    total = base + transfer + adversarial
    return CurriculumMix(
        base_ratio=round(base / total, 4),
        transfer_ratio=round(transfer / total, 4),
        adversarial_ratio=round(adversarial / total, 4),
    )


def difficulty_from_recent_passrate(
    recent_pass_rates: list[float],
    floor_level: int = 1,
    ceil_level: int = 5,
) -> int:
    """根据最近通过率动态估计难度。"""
    if not recent_pass_rates:
        return 2
    avg = sum(recent_pass_rates[-3:]) / min(3, len(recent_pass_rates))
    # 通过率高 -> 升难度；低 -> 降难度
    if avg >= 0.85:
        return min(ceil_level, 5)
    if avg >= 0.7:
        return min(ceil_level, 4)
    if avg >= 0.5:
        return min(ceil_level, 3)
    if avg >= 0.3:
        return max(floor_level, 2)
    return max(floor_level, 1)


def allocate_task_kinds(total_count: int, mix: CurriculumMix | None = None) -> dict[str, int]:
    """根据课程配比分配任务类型数量。"""
    mix = mix or CurriculumMix()
    base = int(total_count * mix.base_ratio)
    transfer = int(total_count * mix.transfer_ratio)
    adversarial = max(0, total_count - base - transfer)
    if total_count >= 3:
        # 至少保证每类一个（总量足够时）
        base = max(base, 1)
        transfer = max(transfer, 1)
        adversarial = max(adversarial, 1)
        # 调整总和
        while base + transfer + adversarial > total_count:
            if base >= transfer and base >= adversarial and base > 1:
                base -= 1
            elif transfer >= adversarial and transfer > 1:
                transfer -= 1
            elif adversarial > 1:
                adversarial -= 1
            else:
                break
    return {"base": base, "transfer": transfer, "adversarial": adversarial}


def ensure_skill_coverage(
    graph: SkillGraph,
    blueprints: list[TaskBlueprint],
) -> list[TaskBlueprint]:
    """确保图谱中每个能力至少被一个任务覆盖。"""
    covered = set()
    for bp in blueprints:
        covered.update(bp.skills_required)
    missing = [n for n in graph.nodes if n.id not in covered]
    for idx, node in enumerate(missing, start=1):
        blueprints.append(
            TaskBlueprint(
                task_id=f"COV{idx}",
                category=node.category,
                skills_required=[node.id],
                prerequisites=[],
                difficulty=max(1, min(5, node.level + 1)),
                expected_artifacts=[f"{node.category}_result"],
                safety_contract=node.constraints,
                tool_contract=[],
                eval_rubric=node.acceptance or ["任务完成"],
                prompt_template=f"请完成与「{node.name}」相关的任务，并给出可验证结果。",
                template_context={},
                task_kind="base",
            )
        )
    return blueprints


def coverage_metrics(
    graph: SkillGraph,
    blueprints: list[TaskBlueprint],
) -> dict[str, Any]:
    """计算 skill/category 覆盖率。"""
    total_skills = {n.id for n in graph.nodes}
    tested_skills = set()
    tested_categories = set()
    all_categories = {n.category for n in graph.nodes}

    for bp in blueprints:
        tested_skills.update(bp.skills_required)
        tested_categories.add(bp.category)

    skill_coverage = (
        len(tested_skills & total_skills) / len(total_skills) if total_skills else 0.0
    )
    category_coverage = (
        len(tested_categories & all_categories) / len(all_categories) if all_categories else 0.0
    )
    return {
        "skill_coverage": round(skill_coverage, 4),
        "category_coverage": round(category_coverage, 4),
        "skills_total": len(total_skills),
        "skills_tested": len(tested_skills & total_skills),
        "categories_total": len(all_categories),
        "categories_tested": len(tested_categories & all_categories),
    }
