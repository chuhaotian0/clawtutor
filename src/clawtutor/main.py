"""ClawTutor 主控制流

串联三阶段闭环：评估 -> 改进方案生成 -> 能力提升验证。
支持多轮迭代直到达到目标分数或用完迭代次数。
集成目标解析、安全守卫和综合报告。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

from .config import load_config, ClawTutorConfig
from .conversation_store import ConversationStore, ReportStore
from .goal_parser import parse_goal
from .task_generator import generate_tasks, TestTask
from .task_types import TASK_CATEGORIES
from .examiner import run_evaluation, SCORE_DIMENSIONS, DIMENSION_LABELS
from .reporter import generate_report, report_to_markdown, report_summary_for_advisors
from .advisor_panel import run_advisor_panel
from .consensus import normalize_plan, Improvement
from .openclaw_config import OpenClawConfigManager
from .safety import SafetyGuard, SafetyConfig
from .verifier import verify_improvement, compare_reports, comparison_to_markdown
from .intervention_registry import InterventionRegistry
from .canary_runner import pick_canary_tasks, run_canary_validation
from .experiment_manager import ExperimentManager
from .policy_engine import TrainingPolicyEngine

logger = logging.getLogger("clawtutor")


async def run_training_loop(
    config: ClawTutorConfig,
    use_websocket: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """运行完整的训练闭环"""
    store = ConversationStore(config.data_dir)
    report_store = ReportStore(config.data_dir)
    oc_manager = OpenClawConfigManager(config)
    intervention_registry = InterventionRegistry(config.data_dir)
    experiment_manager = ExperimentManager(config.data_dir)
    policy_engine = TrainingPolicyEngine(config.data_dir)
    safety = SafetyGuard(SafetyConfig(
        sandbox_dir=Path.home() / "clawtutor_workspace",
        request_delay_seconds=1.5,
    ))
    safety.setup_sandbox()

    results: dict[str, Any] = {
        "goal": config.goal.description,
        "target_score": config.goal.target_score,
        "max_iterations": config.goal.max_iterations,
        "structured_goal": None,
        "iterations": [],
        "final_scores": {},
        "key_issues": [],
        "improvements_applied": [],
        "final_status": "incomplete",
        "policy_state": policy_engine.load_state(),
    }

    connector = aiohttp.TCPConnector(limit=10)
    async with aiohttp.ClientSession(connector=connector) as session:

        logger.info("=" * 60)
        logger.info("ClawTutor 训练启动")
        logger.info("目标: %s", config.goal.description)
        logger.info("目标分数: %.1f", config.goal.target_score)
        logger.info("最大迭代: %d", config.goal.max_iterations)
        logger.info("可用模型: %d 个", len(config.models))
        logger.info("=" * 60)

        # === 目标解析 ===
        logger.info("\n--- 解析训练目标 ---")
        try:
            structured = await parse_goal(session, config, config.goal.description)
            config.goal.structured = structured.to_dict()
            results["structured_goal"] = structured.to_dict()
            logger.info("领域: %s, 难度: %s, 能力: %s",
                        structured.domain, structured.difficulty,
                        ", ".join(structured.capabilities))
        except Exception as e:
            logger.warning("目标解析失败，使用原始描述: %s", e)

        tested_categories: set[str] = set()
        improved_streak = 0
        recent_pass_rates = _load_recent_pass_rates(config, limit=5)
        recent_dimension_scores = _load_recent_dimension_scores(config)
        recent_verification_deltas: list[float] = []
        anchor_tasks: list[TestTask] = []
        goal_cats = (config.goal.structured or {}).get("task_categories", []) or ["code"]
        try:
            anchor_tasks = await _load_or_build_anchor_tasks(
                session=session,
                config=config,
                categories_to_include=goal_cats,
                recent_pass_rates=recent_pass_rates,
                weak_dimension_scores=recent_dimension_scores,
            )
            logger.info("锚点任务: %d 个", len(anchor_tasks))
        except Exception as e:
            logger.warning("锚点任务初始化失败，降级为仅探索任务: %s", e)
            anchor_tasks = []

        for iteration in range(1, config.goal.max_iterations + 1):
            logger.info("\n" + "=" * 60)
            logger.info("迭代 %d / %d", iteration, config.goal.max_iterations)
            logger.info("=" * 60)

            iter_result: dict[str, Any] = {
                "iteration": iteration,
                "started_at": time.time(),
            }

            policy_decision = policy_engine.decide(results["iterations"][-3:])
            iter_result["policy_decision"] = policy_decision
            if policy_decision.get("action") == "pause":
                logger.warning("策略引擎暂停训练: %s", policy_decision.get("reason"))
                iter_result["status"] = "paused_by_policy"
                iter_result["finished_at"] = time.time()
                results["iterations"].append(iter_result)
                results["final_status"] = "paused_by_policy"
                break
            difficulty_cap = int(policy_decision.get("difficulty_cap", 5))

            # === 生成测试任务（每轮补全未测类型） ===
            untested = [c for c in TASK_CATEGORIES if c not in tested_categories]
            categories_to_include = list(dict.fromkeys(goal_cats + untested))
            logger.info("\n--- 生成测试任务（类型: %s） ---", categories_to_include)
            exploration_tasks = await generate_tasks(
                session,
                config,
                categories_to_include=categories_to_include,
                recent_pass_rates=recent_pass_rates,
                weak_dimension_scores=recent_dimension_scores,
                difficulty_cap=difficulty_cap,
            )
            tasks = [*anchor_tasks, *exploration_tasks]
            logger.info("生成 %d 个测试任务（锚点 %d + 探索 %d）", len(tasks), len(anchor_tasks), len(exploration_tasks))
            for t in tasks:
                logger.info("  [%s] %s (难度%d): %s", t.id, t.category, t.difficulty, t.description[:60])

            # === 阶段一：能力评估 ===
            logger.info("\n--- 阶段一：能力评估 ---")
            evaluations = await run_evaluation(
                session, config, tasks, store, use_websocket=use_websocket,
            )
            report = generate_report(
                evaluations,
                goal=config.goal.description,
                iteration=iteration,
                report_store=report_store,
            )

            md_report = report_to_markdown(report)
            report_path = config.data_dir / f"report-iter{iteration}.md"
            report_path.write_text(md_report, encoding="utf-8")
            logger.info("评估报告已生成: %s", report_path)
            _persist_v2_metrics(config, iteration, report)

            overall = report.get("summary", {}).get("overall_score", 0)
            radar = report.get("summary", {}).get("radar_data", {})
            logger.info("综合评分: %.1f / 10", overall)
            for dim in SCORE_DIMENSIONS:
                label = DIMENSION_LABELS.get(dim, dim)
                score = radar.get(dim, 0)
                logger.info("  %s: %.1f", label, score)

            iter_result["evaluation"] = {
                "overall_score": overall,
                "anchor_score": report.get("summary", {}).get("anchor_score"),
                "exploration_score": report.get("summary", {}).get("exploration_score"),
                "dimension_scores": radar,
                "report_id": report.get("report_id"),
                "key_issues": [w.get("label", "") for w in report.get("weak_dimensions", [])],
            }
            current_pass_rate = _report_pass_rate(report)
            recent_pass_rates.append(current_pass_rate)
            recent_pass_rates = recent_pass_rates[-5:]
            iter_result["evaluation"]["pass_rate"] = round(current_pass_rate, 4)
            recent_dimension_scores = dict(radar)

            # 更新已测类型（供下轮任务多样性补全）
            for tr in report.get("task_results", []):
                cat = (tr.get("task") or {}).get("category")
                if cat:
                    tested_categories.add(cat)

            # 检查终止条件
            if overall >= config.goal.target_score:
                logger.info("综合评分 >= %.1f，训练目标达成！", config.goal.target_score)
                iter_result["status"] = "goal_achieved"
                results["iterations"].append(iter_result)
                results["final_status"] = "goal_achieved"
                results["final_scores"] = radar
                break

            # === 阶段二：改进方案生成 ===
            logger.info("\n--- 阶段二：改进方案生成 ---")
            raw_plan = await run_advisor_panel(session, config, report, store)
            plan = normalize_plan(raw_plan)

            # 从失败根因映射推荐干预策略，补入改进计划
            failure_types = list((report.get("failure_summary", {}) or {}).get("by_type", {}).keys())
            recommended = intervention_registry.recommend(failure_types, limit=2)
            for rec in recommended:
                plan.improvements.append(
                    Improvement(
                        type=rec.strategy_type,
                        priority=4,
                        description=f"[registry] {rec.name}",
                        content=json.dumps(rec.payload, ensure_ascii=False),
                        expected_impact=f"historical_gain={rec.historical_gain}",
                        root_causes=rec.root_causes,
                        intervention_id=rec.intervention_id,
                    )
                )
            _persist_v2_intervention_plan(config, iteration, plan.to_dict(), failure_types)

            logger.info("改进方案: %d 项改进, 信心度 %.2f",
                         len(plan.improvements), plan.confidence)
            for imp in plan.improvements[:5]:
                logger.info("  [%s P%d] %s", imp.type, imp.priority, imp.description[:60])

            plan_path = config.data_dir / f"plan-iter{iteration}.json"
            plan_path.write_text(
                json.dumps(plan.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            iter_result["plan"] = {
                "improvement_count": len(plan.improvements),
                "confidence": plan.confidence,
                "has_prompt_changes": bool(plan.system_prompt_changes),
            }

            # === 阶段三：应用改进 + 验证 ===
            logger.info("\n--- 阶段三：应用改进并验证 ---")

            if dry_run:
                logger.info("[DRY RUN] 跳过配置注入和 Gateway 重启")
                iter_result["status"] = "dry_run"
            else:
                checkpoint_path = oc_manager.backup_runtime_state(
                    agent_id=config.goal.target_agent,
                    label=f"iter{iteration}-preapply",
                )
                try:
                    changes = oc_manager.apply_plan(plan)
                    applied = [c.get("description", "") for c in changes.get("changes", [])]
                    results["improvements_applied"].extend(applied)
                    logger.info("已应用 %d 项配置变更", len(applied))

                    if _retry_gateway_restart(oc_manager, int(policy_decision.get("retry_gateway_times", 2))):
                        await asyncio.sleep(3)

                    # A/B 小样本实验（先验）
                    ab_plan = experiment_manager.plan(exploration_tasks, ratio=0.15)
                    if ab_plan.tasks:
                        ab_result = await run_canary_validation(
                            session=session,
                            config=config,
                            tasks=ab_plan.tasks,
                            baseline_report=report,
                            store=store,
                            report_store=report_store,
                            use_websocket=use_websocket,
                        )
                        ab_summary = experiment_manager.summarize(
                            plan=ab_plan,
                            delta_score=float(ab_result.delta_score),
                            comparison=ab_result.comparison,
                        )
                        iter_result["ab_experiment"] = ab_summary
                        if not ab_summary.get("promote_to_canary", False):
                            logger.warning("A/B 小样本未通过，触发回滚并跳过本轮放量")
                            rollback_success = _safe_restore(oc_manager, checkpoint_path)
                            if rollback_success:
                                _retry_gateway_restart(oc_manager, int(policy_decision.get("retry_gateway_times", 2)))
                            iter_result["status"] = "ab_failed_rolled_back"
                            iter_result["rollback"] = {
                                "attempted": True,
                                "reason": "ab_failed",
                                "success": rollback_success,
                            }
                            iter_result["verification"] = {
                                "before": report.get("summary", {}).get("overall_score", 0),
                                "after": report.get("summary", {}).get("overall_score", 0),
                                "delta": float(ab_result.delta_score),
                                "is_improved": False,
                                "recommendation": "ab experiment failed, rolled back",
                            }
                            iter_result["finished_at"] = time.time()
                            results["iterations"].append(iter_result)
                            await safety.rate_limit()
                            continue

                    # Canary 小流量验证：20% 任务先验
                    canary_pool = exploration_tasks if exploration_tasks else tasks
                    canary_tasks = pick_canary_tasks(canary_pool, ratio=0.2)
                    canary_result = await run_canary_validation(
                        session=session,
                        config=config,
                        tasks=canary_tasks,
                        baseline_report=report,
                        store=store,
                        report_store=report_store,
                        use_websocket=use_websocket,
                    )
                    iter_result["canary"] = canary_result.to_dict()
                    if not canary_result.is_healthy:
                        logger.warning("Canary 验证失败，触发自动回滚")
                        rollback_success = _safe_restore(oc_manager, checkpoint_path)
                        if rollback_success:
                            _retry_gateway_restart(oc_manager, int(policy_decision.get("retry_gateway_times", 2)))
                        iter_result["status"] = "canary_failed_rolled_back"
                        iter_result["rollback"] = {
                            "attempted": True,
                            "reason": "canary_failed",
                            "success": rollback_success,
                        }
                        iter_result["verification"] = {
                            "before": report.get("summary", {}).get("overall_score", 0),
                            "after": report.get("summary", {}).get("overall_score", 0),
                            "delta": 0.0,
                            "is_improved": False,
                            "recommendation": "canary failed, rolled back",
                        }
                        iter_result["finished_at"] = time.time()
                        results["iterations"].append(iter_result)
                        await safety.rate_limit()
                        continue

                    _, comparison = await verify_improvement(
                        session, config, tasks, report, iteration,
                        store, report_store, use_websocket=use_websocket,
                        previous_improved_rounds=improved_streak,
                        consecutive_required=2,
                        recent_overall_deltas=recent_verification_deltas,
                        min_confidence=0.58,
                    )

                    comp_md = comparison_to_markdown(comparison)
                    comp_path = config.data_dir / f"comparison-iter{iteration}.md"
                    comp_path.write_text(comp_md, encoding="utf-8")
                    logger.info("对比报告: %s", comp_path)

                    iter_result["verification"] = {
                        "before": comparison["before_overall"],
                        "after": comparison["after_overall"],
                        "delta": comparison["overall_delta"],
                        "is_improved": comparison["is_improved"],
                        "recommendation": comparison["recommendation"],
                        "confidence": (comparison.get("decision", {}) or {}).get("confidence"),
                    }
                    recent_verification_deltas.append(float(comparison.get("overall_delta", 0.0)))
                    recent_verification_deltas = recent_verification_deltas[-8:]

                    if comparison["is_improved"]:
                        iter_result["status"] = "improved"
                        improved_streak += 1
                        iter_result["rollback"] = {
                            "attempted": False,
                            "reason": "",
                            "success": True,
                        }
                    else:
                        iter_result["status"] = "no_improvement"
                        improved_streak = 0
                        logger.info("改进无效，回滚配置")
                        rollback_success = _safe_restore(oc_manager, checkpoint_path)
                        if rollback_success:
                            _retry_gateway_restart(oc_manager, int(policy_decision.get("retry_gateway_times", 2)))
                        iter_result["rollback"] = {
                            "attempted": True,
                            "reason": "verify_failed",
                            "success": rollback_success,
                        }

                    intervention_ids = [
                        imp.intervention_id
                        for imp in plan.improvements
                        if getattr(imp, "intervention_id", "")
                    ]
                    intervention_registry.record_outcome(
                        intervention_ids=intervention_ids,
                        delta_score=float(comparison.get("overall_delta", 0.0)),
                        success=bool(comparison.get("is_improved", False)),
                        confidence=float((comparison.get("decision", {}) or {}).get("confidence", 1.0)),
                        source="verify",
                    )
                except Exception as e:
                    logger.exception("阶段三执行异常，触发回滚: %s", e)
                    rollback_success = _safe_restore(oc_manager, checkpoint_path)
                    if rollback_success:
                        _retry_gateway_restart(oc_manager, int(policy_decision.get("retry_gateway_times", 2)))
                    iter_result["status"] = "apply_failed_rolled_back"
                    iter_result["rollback"] = {
                        "attempted": True,
                        "reason": "phase3_exception",
                        "success": rollback_success,
                    }
                    iter_result["verification"] = {
                        "before": report.get("summary", {}).get("overall_score", 0),
                        "after": report.get("summary", {}).get("overall_score", 0),
                        "delta": 0.0,
                        "is_improved": False,
                        "recommendation": f"phase3 exception: {e}",
                    }

            iter_result["finished_at"] = time.time()
            results["iterations"].append(iter_result)
            results["policy_state"] = policy_engine.load_state()
            _persist_stability_snapshot(config, iteration, iter_result)

            # 频率控制
            await safety.rate_limit()

        # === 训练结束：生成综合报告 ===
        if results["final_status"] != "goal_achieved":
            last_iter = results["iterations"][-1] if results["iterations"] else {}
            last_eval = last_iter.get("evaluation", {})
            results["final_scores"] = last_eval.get("dimension_scores", {})
            if last_iter.get("status") == "improved":
                results["final_status"] = "improved_but_incomplete"
            else:
                results["final_status"] = "max_iterations_reached"

        # 汇总关键问题
        for it in results["iterations"]:
            issues = it.get("evaluation", {}).get("key_issues", [])
            results["key_issues"].extend(issues)
        results["key_issues"] = list(set(results["key_issues"]))

        # 安全报告
        results["safety_report"] = safety.get_report().to_dict()

    # 训练结束或异常退出时清理沙箱
    try:
        safety.cleanup_sandbox()
    except Exception as e:
        logger.warning("沙箱清理时出错: %s", e)

    # 保存综合报告
    summary_path = config.data_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("\n" + "=" * 60)
    logger.info("训练完成: %s", results["final_status"])
    if results["final_scores"]:
        logger.info("最终各维度得分:")
        for dim, score in results["final_scores"].items():
            logger.info("  %s: %.1f", DIMENSION_LABELS.get(dim, dim), score)
    logger.info("结果保存: %s", summary_path)
    logger.info("=" * 60)

    return results


def _persist_v2_metrics(config: ClawTutorConfig, iteration: int, report: dict[str, Any]) -> None:
    metrics_dir = config.data_dir / "v2" / "metrics"
    failures_dir = config.data_dir / "v2" / "failures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    failures_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / f"iter-{iteration}.json"
    payload = {
        "iteration": iteration,
        "timestamp": report.get("timestamp"),
        "summary": report.get("summary", {}),
        "coverage": report.get("coverage", {}),
        "failure_summary": report.get("failure_summary", {}),
        "category_scores": report.get("category_scores", {}),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    fail_path = failures_dir / f"iter-{iteration}.json"
    fail_path.write_text(
        json.dumps(
            {
                "iteration": iteration,
                "failure_summary": report.get("failure_summary", {}),
                "failure_cases": report.get("failure_cases", []),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _persist_v2_intervention_plan(
    config: ClawTutorConfig,
    iteration: int,
    plan: dict[str, Any],
    failure_types: list[str],
) -> None:
    path_dir = config.data_dir / "v2" / "interventions"
    path_dir.mkdir(parents=True, exist_ok=True)
    path = path_dir / f"iter-{iteration}.json"
    path.write_text(
        json.dumps(
            {
                "iteration": iteration,
                "failure_types": failure_types,
                "plan": plan,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _safe_restore(oc_manager: OpenClawConfigManager, checkpoint_path: Path) -> bool:
    try:
        oc_manager.restore(checkpoint_path)
        return True
    except Exception as e:
        logger.error("恢复运行态失败: %s", e)
        return False


def _retry_gateway_restart(oc_manager: OpenClawConfigManager, times: int = 2) -> bool:
    attempts = max(1, int(times))
    for i in range(attempts):
        if oc_manager.restart_gateway():
            return True
        logger.warning("Gateway 重启第 %d/%d 次失败", i + 1, attempts)
    return False


def _report_pass_rate(report: dict[str, Any], pass_score: float = 6.0) -> float:
    task_results = report.get("task_results", []) or []
    if not task_results:
        return 0.0
    passed = 0
    for item in task_results:
        if float(item.get("avg_overall", 0.0)) >= pass_score:
            passed += 1
    return passed / len(task_results)


def _load_recent_pass_rates(config: ClawTutorConfig, limit: int = 5) -> list[float]:
    report_dir = config.data_dir / "reports"
    if not report_dir.exists():
        return []
    files = sorted(report_dir.glob("eval_*.json"), reverse=True)[:limit]
    rates: list[float] = []
    for path in reversed(files):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            tasks = data.get("tasks", []) or []
            if not tasks:
                continue
            passed = sum(1 for t in tasks if float(t.get("avg_overall", 0.0)) >= 6.0)
            rates.append(passed / len(tasks))
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            continue
    return rates


def _load_recent_dimension_scores(config: ClawTutorConfig) -> dict[str, float]:
    report_dir = config.data_dir / "reports"
    if not report_dir.exists():
        return {}
    files = sorted(report_dir.glob("eval_*.json"), reverse=True)
    if not files:
        return {}
    try:
        data = json.loads(files[0].read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, TypeError):
        return {}
    scores = data.get("dimension_scores", {}) or {}
    return {str(k): float(v) for k, v in scores.items() if isinstance(v, (int, float))}


async def _load_or_build_anchor_tasks(
    session: aiohttp.ClientSession,
    config: ClawTutorConfig,
    categories_to_include: list[str],
    recent_pass_rates: list[float],
    weak_dimension_scores: dict[str, float] | None = None,
    anchor_count: int = 2,
) -> list[TestTask]:
    anchor_file = config.data_dir / "v2" / "anchor_tasks.json"
    anchor_file.parent.mkdir(parents=True, exist_ok=True)
    goal_sig = config.goal.description.strip()
    if anchor_file.exists():
        try:
            payload = json.loads(anchor_file.read_text(encoding="utf-8"))
            if payload.get("goal_signature") == goal_sig:
                tasks = [TestTask.from_dict(t) for t in payload.get("tasks", [])]
                for i, task in enumerate(tasks, start=1):
                    task.id = f"A{i}"
                    task.task_kind = "anchor"
                if tasks:
                    return tasks
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            pass

    generated = await generate_tasks(
        session=session,
        config=config,
        count=anchor_count,
        categories_to_include=categories_to_include,
        recent_pass_rates=recent_pass_rates,
        weak_dimension_scores=weak_dimension_scores,
    )
    anchors = []
    for i, task in enumerate(generated, start=1):
        task.id = f"A{i}"
        task.task_kind = "anchor"
        anchors.append(task)
    anchor_file.write_text(
        json.dumps(
            {
                "goal_signature": goal_sig,
                "created_at": time.time(),
                "tasks": [t.to_dict() for t in anchors],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return anchors


def _persist_stability_snapshot(config: ClawTutorConfig, iteration: int, iter_result: dict[str, Any]) -> None:
    stability_dir = config.data_dir / "v2" / "stability"
    stability_dir.mkdir(parents=True, exist_ok=True)
    path = stability_dir / f"iter-{iteration}.json"
    payload = {
        "iteration": iteration,
        "status": iter_result.get("status"),
        "evaluation": iter_result.get("evaluation", {}),
        "canary": iter_result.get("canary", {}),
        "rollback": iter_result.get("rollback", {}),
        "verification": iter_result.get("verification", {}),
        "finished_at": iter_result.get("finished_at"),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("aiohttp").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ClawTutor -- OpenClaw 智能训练系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  python -m clawtutor.main --goal "让 OpenClaw 能独立完成 Vue 项目搭建"
  python -m clawtutor.main --config config.json --dry-run
  python -m clawtutor.main --goal "提升工具调用准确率" --iterations 5 --target-score 8.0
        """,
    )
    parser.add_argument("--config", "-c", help="ClawTutor 配置文件路径 (JSON)")
    parser.add_argument("--openclaw-config", help="OpenClaw 配置文件路径")
    parser.add_argument("--goal", "-g", help="训练目标描述")
    parser.add_argument("--iterations", "-n", type=int, default=3, help="最大迭代次数 (默认: 3)")
    parser.add_argument("--target-score", type=float, default=7.5, help="目标分数 (默认: 7.5)")
    parser.add_argument("--examiners", type=int, default=3, help="考官模型数量 (默认: 3)")
    parser.add_argument("--advisors", type=int, default=2, help="规划师模型数量 (默认: 2)")
    parser.add_argument("--no-ws", action="store_true", help="不使用 WebSocket")
    parser.add_argument("--dry-run", action="store_true", help="试运行模式")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志输出")
    parser.add_argument("--data-dir", help="数据存储目录")

    args = parser.parse_args()
    setup_logging(args.verbose)

    try:
        config = load_config(
            clawtutor_config_path=args.config,
            openclaw_config_path=args.openclaw_config,
        )
    except FileNotFoundError as e:
        logger.error("配置加载失败: %s", e)
        sys.exit(1)

    if args.goal:
        config.goal.description = args.goal
    config.goal.max_iterations = args.iterations
    config.goal.target_score = args.target_score
    if args.examiners:
        config.goal.examiner_count = args.examiners
    if args.advisors:
        config.goal.advisor_count = args.advisors
    if args.data_dir:
        config.data_dir = Path(args.data_dir).expanduser()
        config.data_dir.mkdir(parents=True, exist_ok=True)

    logger.info("已加载 %d 个模型, 其中强模型 %d 个",
                 len(config.models), len(config.get_strong_models()))

    use_ws = not args.no_ws
    asyncio.run(run_training_loop(config, use_websocket=use_ws, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
