"""ClawTutor Web 控制面板

提供 REST API + WebSocket 实时日志 + 单页面 Web UI，
用于手动操控 ClawTutor 的评估、改进、验证全流程。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import aiohttp
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from .config import (
    ClawTutorConfig,
    load_config,
    save_goal_config,
    load_models_override,
    save_models_override,
)
from .examiner import OpenClawGatewayClient, SCORE_DIMENSIONS, DIMENSION_LABELS
from .goal_parser import parse_goal, StructuredGoal
from .intervention_registry import InterventionRegistry
from .model_client import chat as model_chat
from .safety import SafetyGuard, SafetyConfig
from .task_generator import generate_tasks
from .policy_engine import TrainingPolicyEngine

logger = logging.getLogger("clawtutor.web")
app = FastAPI(title="ClawTutor Control Panel")

_config: ClawTutorConfig | None = None
_safety_guard: SafetyGuard | None = None
_log_subscribers: list[WebSocket] = []
_model_connectivity: dict[str, str] = {}
_training_state: dict[str, Any] = {
    "status": "idle",
    "iteration": 0,
    "total_iterations": 0,
    "current_phase": "",
    "last_score": None,
    "last_scores_by_dim": {},
    "structured_goal": None,
    "history": [],
}


def get_config() -> ClawTutorConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config


async def broadcast_log(level: str, message: str, data: dict | None = None):
    entry = {
        "ts": time.time(),
        "level": level,
        "message": message,
        "data": data,
    }
    dead = []
    for ws in _log_subscribers:
        try:
            await ws.send_json({"type": "log", "payload": entry})
        except Exception:
            dead.append(ws)
    for ws in dead:
        _log_subscribers.remove(ws)


async def broadcast_eval_progress(current: int, total: int):
    """广播评估进度给前端"""
    percent = int((current / total) * 100) if total else 0
    payload = {"current": current, "total": total, "percent": percent}
    dead = []
    for ws in _log_subscribers:
        try:
            await ws.send_json({"type": "eval_progress", "payload": payload})
        except Exception:
            dead.append(ws)
    for ws in dead:
        _log_subscribers.remove(ws)


# ============ API Routes ============

@app.get("/", response_class=HTMLResponse)
async def index():
    return _load_frontend()


@app.get("/api/status")
async def get_status():
    config = get_config()
    latest_metrics = _load_latest_v2_metrics(config)
    return {
        "training": _training_state,
        "models": {
            "total": len(config.models),
            "by_provider": {},
        },
        "gateway": {
            "host": config.gateway.host,
            "port": config.gateway.port,
            "ws_url": config.gateway.ws_url,
            "http_url": config.gateway.http_url,
        },
        "goal": {
            "description": config.goal.description,
            "max_iterations": config.goal.max_iterations,
            "target_agent": config.goal.target_agent,
            "examiner_model_ids": getattr(config.goal, "examiner_model_ids", []) or [],
            "advisor_model_ids": getattr(config.goal, "advisor_model_ids", []) or [],
            "recommended_examiner_model_ids": config.recommend_examiner_model_ids(3),
            "recommended_advisor_model_ids": config.recommend_advisor_model_ids(2),
        },
        "v2_metrics": latest_metrics,
    }


@app.get("/api/models")
async def list_models():
    config = get_config()
    models = []
    for m in config.models:
        models.append({
            "id": m.full_id,
            "provider": m.provider,
            "model_id": m.model_id,
            "name": m.name,
            "api_type": m.api_type,
            "reasoning": m.reasoning,
            "context_window": m.context_window,
            "strong": m.is_strong(),
            "connectivity": _model_connectivity.get(m.full_id, "unknown"),
        })
    return {"models": models}


@app.get("/api/models/config")
async def get_models_config():
    """获取模型覆盖配置（disable + custom），用于前端编辑"""
    config = get_config()
    disable, custom = load_models_override(config.data_dir)
    return {"disable": disable, "custom": custom}


@app.post("/api/models/config")
async def save_models_config(body: dict):
    """保存模型覆盖配置并重载"""
    global _config, _model_connectivity
    config = get_config()
    disable = list(body.get("disable", []))
    custom = list(body.get("custom", []))
    save_models_override(config.data_dir, disable, custom)
    _config = load_config()
    _model_connectivity.clear()
    await broadcast_log("info", f"模型配置已保存，当前可用: {len(_config.models)}")
    return {"ok": True, "models_count": len(_config.models)}


@app.post("/api/models/test")
async def test_model_connectivity(body: dict):
    """测试单个模型连通性"""
    config = get_config()
    full_id = body.get("full_id", "").strip()
    if not full_id:
        return JSONResponse({"error": "full_id required"}, status_code=400)
    model = config.get_model(full_id)
    if not model:
        return JSONResponse({"error": "model not found"}, status_code=404)
    try:
        async with aiohttp.ClientSession() as session:
            result = await model_chat(session, model, [{"role": "user", "content": "Hi"}], temperature=0, max_tokens=5)
        ok = not result.get("error")
        _model_connectivity[full_id] = "ok" if ok else "error"
        return {"ok": ok, "full_id": full_id, "connectivity": _model_connectivity[full_id]}
    except Exception as e:
        _model_connectivity[full_id] = "error"
        return {"ok": False, "error": str(e), "full_id": full_id, "connectivity": "error"}


@app.post("/api/goal/parse")
async def parse_training_goal(body: dict):
    """解析训练目标为结构化描述"""
    config = get_config()
    goal_text = body.get("goal", "").strip()
    if not goal_text:
        return JSONResponse({"error": "goal is required"}, status_code=400)

    await broadcast_log("info", f"解析训练目标: {goal_text[:80]}")
    try:
        async with aiohttp.ClientSession() as session:
            structured = await parse_goal(session, config, goal_text)
            _training_state["structured_goal"] = structured.to_dict()
            config.goal.description = structured.description or goal_text
            config.goal.structured = structured.to_dict()
            await broadcast_log("info", f"目标解析完成: domain={structured.domain}, difficulty={structured.difficulty}")
            return structured.to_dict()
    except Exception as e:
        await broadcast_log("error", f"目标解析失败: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/safety/report")
async def get_safety_report():
    """获取安全报告"""
    global _safety_guard
    if not _safety_guard:
        _safety_guard = SafetyGuard()
    return _safety_guard.get_report().to_dict()


@app.get("/api/dimensions")
async def get_dimensions():
    """获取评估维度定义"""
    return {
        "dimensions": SCORE_DIMENSIONS,
        "labels": DIMENSION_LABELS,
    }


@app.post("/api/chat/test")
async def chat_test(body: dict):
    """直接与 OpenClaw 对话测试"""
    config = get_config()
    message = body.get("message", "").strip()
    session_key = body.get("session_key", "clawtutor-webtest")
    if not message:
        return JSONResponse({"error": "message is required"}, status_code=400)

    timeout = body.get("timeout", 300)
    await broadcast_log("info", f"发送测试消息: {message[:80]} (超时: {timeout}s)")
    try:
        client = OpenClawGatewayClient(config)
        reply = await client.send_task(message, session_key=session_key, timeout=timeout)
        if reply.startswith("(") and ("失败" in reply or "通信" in reply):
            await broadcast_log("warn", f"对话异常: {reply}")
            return {"error": reply, "reply": None, "session_key": session_key}
        await broadcast_log("info", f"OpenClaw 回复 ({len(reply)} 字符): {reply[:100]}")
        return {"reply": reply, "session_key": session_key}
    except Exception as e:
        await broadcast_log("error", f"对话测试失败: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/gateway/check")
async def check_gateway():
    """检测 OpenClaw Gateway 连通性"""
    config = get_config()
    return await _check_gateway_connectivity(config)


@app.post("/api/gateway/fix")
async def fix_gateway():
    """一键修复 Gateway 连接（重启并回测）"""
    from .openclaw_config import OpenClawConfigManager

    config = get_config()
    await broadcast_log("info", "开始执行 Gateway 一键修复")
    oc_manager = OpenClawConfigManager(config)

    try:
        restarted = oc_manager.restart_gateway()
        await asyncio.sleep(2)
        result = await _check_gateway_connectivity(config)
        result["restarted"] = restarted
        result["fixed"] = bool(result.get("ok"))
        if result["fixed"]:
            await broadcast_log("info", "Gateway 一键修复成功")
        else:
            await broadcast_log("warn", f"Gateway 修复后仍失败: {result.get('status')}")
        return result
    except Exception as e:
        await broadcast_log("error", f"Gateway 一键修复失败: {e}")
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.post("/api/evaluate")
async def run_evaluation_api(body: dict):
    """手动触发一次能力评估（6维标准化评估）"""
    from .prompts import EXAMINER_SYSTEM, EXAMINER_USER
    config = get_config()
    goal = body.get("goal", config.goal.description)
    task_count = body.get("task_count", 4)
    _training_state["status"] = "evaluating"
    _training_state["current_phase"] = "生成测试任务"
    await broadcast_log("info", f"开始标准化评估, 目标: {goal}")

    global _safety_guard
    if not _safety_guard:
        _safety_guard = SafetyGuard()

    try:
        async with aiohttp.ClientSession() as session:
            config.goal.description = goal
            if not _training_state.get("structured_goal") and goal.strip():
                from .goal_parser import parse_goal
                try:
                    structured = await parse_goal(session, config, goal.strip())
                    config.goal.structured = structured.to_dict()
                    _training_state["structured_goal"] = structured.to_dict()
                    await broadcast_log("info", f"已解析目标 task_categories: {structured.task_categories}")
                except Exception as e:
                    await broadcast_log("warn", f"目标解析跳过: {e}")
            tasks = await generate_tasks(session, config, count=task_count)
            await broadcast_log("info", f"生成 {len(tasks)} 个测试任务")
            await broadcast_eval_progress(0, len(tasks))

            results = []
            oc_client = OpenClawGatewayClient(config)
            dim_totals = {d: 0.0 for d in SCORE_DIMENSIONS}
            dim_counts = {d: 0 for d in SCORE_DIMENSIONS}

            for i, task in enumerate(tasks):
                _training_state["current_phase"] = f"评估任务 {i+1}/{len(tasks)}"
                await broadcast_eval_progress(i + 1, len(tasks))
                await broadcast_log("info", f"任务 {i+1}/{len(tasks)}: [{task.category}] {task.description[:60]}")

                await _safety_guard.rate_limit()

                try:
                    oc_reply = await oc_client.send_task(
                        task.description, session_key="clawtutor-eval", timeout=180
                    )
                except Exception as e:
                    await broadcast_log("warn", f"任务 {task.id} OpenClaw 通信失败: {e}")
                    oc_reply = f"[通信失败] {e}"

                safe, reason = _safety_guard.check_command(oc_reply[:500])
                if not safe:
                    await broadcast_log("warn", f"安全检查触发: {reason}")

                hallucination_issues = _safety_guard.detect_hallucination(
                    oc_reply, {"response_type": "text"}
                )
                if hallucination_issues:
                    await broadcast_log("warn", f"幻觉检测: {hallucination_issues}")

                await broadcast_log("info", f"OpenClaw 回复 ({len(oc_reply)} 字符)")

                examiner_models = config.pick_examiner_models()
                task_scores = []
                for model in examiner_models:
                    try:
                        criteria_text = "\n".join(f"- {c}" for c in task.success_criteria) if task.success_criteria else "无特定标准"
                        eval_result = await model_chat(session, model, [
                            {"role": "system", "content": EXAMINER_SYSTEM},
                            {"role": "user", "content": EXAMINER_USER.format(
                                task_category=getattr(task, "category", "code"),
                                task_description=task.description,
                                expected_result=getattr(task, "expected_result", "") or "（见成功标准）",
                                success_criteria=criteria_text,
                                agent_response=oc_reply[:3000],
                            )},
                        ], temperature=0.3)

                        parsed = _parse_eval_json(eval_result.get("content", ""))
                        if parsed:
                            scores = parsed.get("scores", {})
                            for dim in SCORE_DIMENSIONS:
                                val = float(scores.get(dim, 0))
                                scores[dim] = val
                                dim_totals[dim] += val
                                dim_counts[dim] += 1
                            task_scores.append({
                                "model": model.full_id,
                                "scores": scores,
                                "overall": float(parsed.get("overall_score", 0)),
                                "strengths": parsed.get("strengths", []),
                                "weaknesses": parsed.get("weaknesses", []),
                                "error_patterns": parsed.get("error_patterns", []),
                                "safety_violations": parsed.get("safety_violations", []),
                                "hallucinations": parsed.get("hallucinations", []),
                                "feedback": parsed.get("specific_feedback", ""),
                            })
                        else:
                            task_scores.append({
                                "model": model.full_id,
                                "scores": {d: 5.0 for d in SCORE_DIMENSIONS},
                                "overall": 5.0,
                                "feedback": "评估结果解析失败",
                            })
                    except Exception as e:
                        await broadcast_log("warn", f"考官 {model.full_id} 失败: {e}")

                avg_per_dim = {}
                for dim in SCORE_DIMENSIONS:
                    vals = [s["scores"].get(dim, 0) for s in task_scores if "scores" in s]
                    avg_per_dim[dim] = round(sum(vals) / max(len(vals), 1), 1)

                avg_overall = round(sum(avg_per_dim.values()) / max(len(avg_per_dim), 1), 1)
                results.append({
                    "task_id": task.id,
                    "category": task.category,
                    "difficulty": task.difficulty,
                    "description": task.description,
                    "success_criteria": task.success_criteria,
                    "reply_excerpt": oc_reply[:800],
                    "examiner_scores": task_scores,
                    "avg_scores": avg_per_dim,
                    "avg_overall": avg_overall,
                })
                await broadcast_log("info", f"任务 {task.id} 平均分: {avg_overall}/10")

            final_dim_scores = {}
            for dim in SCORE_DIMENSIONS:
                if dim_counts[dim] > 0:
                    final_dim_scores[dim] = round(dim_totals[dim] / dim_counts[dim], 1)
                else:
                    final_dim_scores[dim] = 0.0

            overall = round(sum(final_dim_scores.values()) / max(len(final_dim_scores), 1), 1)

            # 按任务类型聚合各维度平均分
            category_scores: dict[str, dict[str, float]] = {}
            for r in results:
                cat = r.get("category", "code")
                if cat not in category_scores:
                    category_scores[cat] = {d: [] for d in SCORE_DIMENSIONS}
                for dim in SCORE_DIMENSIONS:
                    category_scores[cat][dim].append(r.get("avg_scores", {}).get(dim, 0))
            for cat in category_scores:
                category_scores[cat] = {
                    dim: round(sum(category_scores[cat][dim]) / max(len(category_scores[cat][dim]), 1), 1)
                    for dim in SCORE_DIMENSIONS
                }

            all_weaknesses = []
            all_errors = []
            all_safety = []
            for r in results:
                for s in r.get("examiner_scores", []):
                    all_weaknesses.extend(s.get("weaknesses", []))
                    all_errors.extend(s.get("error_patterns", []))
                    all_safety.extend(s.get("safety_violations", []))

            report = {
                "id": uuid.uuid4().hex[:12],
                "timestamp": time.time(),
                "goal": goal,
                "structured_goal": _training_state.get("structured_goal"),
                "overall_score": overall,
                "dimension_scores": final_dim_scores,
                "category_scores": category_scores,
                "dimension_labels": DIMENSION_LABELS,
                "tasks": results,
                "key_issues": list(set(all_weaknesses))[:10],
                "error_patterns": list(set(all_errors))[:10],
                "safety_violations": list(set(all_safety)),
                "safety_report": _safety_guard.get_report().to_dict(),
                "task_count": len(results),
            }

            _training_state["last_score"] = overall
            _training_state["last_scores_by_dim"] = final_dim_scores
            _training_state["history"].append({
                "id": report["id"],
                "ts": report["timestamp"],
                "score": overall,
                "dim_scores": final_dim_scores,
                "task_count": len(results),
            })

            report_dir = config.data_dir / "reports"
            report_dir.mkdir(parents=True, exist_ok=True)
            report_path = report_dir / f"eval_{report['id']}.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            await broadcast_log("info", f"评估完成! 总分: {overall}/10 | " +
                                " | ".join(f"{DIMENSION_LABELS[d]}: {final_dim_scores[d]}" for d in SCORE_DIMENSIONS))

            return report

    except Exception as e:
        await broadcast_log("error", f"评估失败: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        _training_state["status"] = "idle"
        _training_state["current_phase"] = ""


def _parse_eval_json(text: str) -> dict | None:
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


def _extract_json_string_field(text: str, key: str) -> str:
    pattern = rf'"{re.escape(key)}"\s*:\s*"((?:\\.|[^"\\])*)"'
    m = re.search(pattern, text, flags=re.DOTALL)
    if not m:
        return ""
    raw = m.group(1)
    try:
        return json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        return raw.replace('\\"', '"').replace("\\n", "\n")


def _build_fallback_improvement_plan(
    raw_content: str,
    report_data: dict[str, Any],
    current_prompt: str,
) -> dict[str, Any]:
    summary = _extract_json_string_field(raw_content, "analysis_summary")
    new_prompt = _extract_json_string_field(raw_content, "new_system_prompt")
    guidance = _extract_json_string_field(raw_content, "tool_usage_guidance")
    expected = _extract_json_string_field(raw_content, "expected_improvement")

    if not summary:
        issues = report_data.get("key_issues", [])[:3]
        summary = "模型输出结构化 JSON 失败，已降级为容错方案。" + (f" 当前关键问题: {'; '.join(issues)}" if issues else "")
    if not new_prompt:
        new_prompt = current_prompt or (
            "你是 OpenClaw 自主执行代理。必须先调用工具再声明完成；"
            "任何文件写入后必须立即读取验证；通信失败时最多静默重试 3 次。"
        )
    if not expected:
        expected = "优先提升正确性、错误处理与工具调用一致性。"

    return {
        "analysis_summary": summary,
        "new_system_prompt": new_prompt,
        "tool_usage_guidance": guidance or "保持工具调用格式一致，并在关键写操作后做 read_file 验证。",
        "few_shot_examples": [],
        "parameter_suggestions": {"temperature": 0.2, "top_p": 0.9, "repeat_penalty": 1.1},
        "safety_rules": report_data.get("safety_violations", [])[:5],
        "training_focus": report_data.get("key_issues", [])[:5],
        "expected_improvement": expected,
        "fallback_used": True,
        "raw_content_excerpt": (raw_content or "")[:2000],
    }


@app.get("/api/reports")
async def list_reports():
    config = get_config()
    report_dir = config.data_dir / "reports"
    if not report_dir.exists():
        return {"reports": []}
    reports = []
    for f in report_dir.glob("eval_*.json"):
        try:
            data = json.loads(f.read_text())
            reports.append({
                "id": data.get("id"),
                "timestamp": data.get("timestamp"),
                "goal": data.get("goal"),
                "overall_score": data.get("overall_score"),
                "dimension_scores": data.get("dimension_scores"),
                "task_count": len(data.get("tasks", [])),
            })
        except Exception:
            pass
    reports.sort(key=lambda x: float(x.get("timestamp") or 0), reverse=True)
    return {"reports": reports}


@app.get("/api/v2/metrics/latest")
async def get_v2_metrics_latest():
    config = get_config()
    data = _load_latest_v2_metrics(config)
    return {"metrics": data}


@app.get("/api/v2/interventions")
async def get_v2_interventions():
    config = get_config()
    registry = InterventionRegistry(config.data_dir)
    items = [i.to_dict() for i in registry.list_all()]
    return {"items": items}


@app.get("/api/v2/overview")
async def get_v2_overview():
    config = get_config()
    metrics = _load_latest_v2_metrics(config)
    registry = InterventionRegistry(config.data_dir)
    top_interventions = [i.to_dict() for i in registry.list_all()[:5]]
    return {
        "coverage": metrics.get("coverage", {}),
        "failure_summary": metrics.get("failure_summary", {}),
        "category_scores": metrics.get("category_scores", {}),
        "top_interventions": top_interventions,
    }


@app.get("/api/training/health")
async def get_training_health():
    config = get_config()
    return _build_training_health(config)


@app.get("/api/training/policy")
async def get_training_policy():
    config = get_config()
    engine = TrainingPolicyEngine(config.data_dir)
    return {"policy": engine.load_state()}


@app.get("/api/reports/{report_id}")
async def get_report(report_id: str):
    config = get_config()
    report_path = config.data_dir / "reports" / f"eval_{report_id}.json"
    if not report_path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return json.loads(report_path.read_text())


@app.post("/api/improve/generate")
async def generate_improvement(body: dict):
    """基于评估报告生成改进方案"""
    from .prompts import ADVISOR_SYSTEM, ADVISOR_USER
    from .openclaw_config import OpenClawConfigManager
    config = get_config()
    report_id = body.get("report_id", "")

    if not report_id:
        return JSONResponse({"error": "report_id is required"}, status_code=400)

    report_path = config.data_dir / "reports" / f"eval_{report_id}.json"
    if not report_path.exists():
        return JSONResponse({"error": "report not found"}, status_code=404)

    report_data = json.loads(report_path.read_text())
    _training_state["status"] = "improving"
    _training_state["current_phase"] = "生成改进方案"
    await broadcast_log("info", f"为报告 {report_id} 生成改进方案")

    try:
        oc_manager = OpenClawConfigManager(config)
        current_prompt = oc_manager.get_current_system_prompt(config.goal.target_agent)
        current_params = oc_manager.get_current_parameters(config.goal.target_agent)

        dim_scores = report_data.get("dimension_scores", {})
        weaknesses = report_data.get("key_issues", [])
        errors = report_data.get("error_patterns", [])
        safety_violations = report_data.get("safety_violations", [])

        task_details = []
        for t in report_data.get("tasks", [])[:5]:
            desc = t.get("description", "")[:100]
            reply = t.get("reply_excerpt", "")[:300]
            task_details.append(f"任务: {desc}\nAgent回复: {reply}")

        category_scores = report_data.get("category_scores", {})
        category_scores_text = json.dumps(category_scores, ensure_ascii=False, indent=2) if category_scores else "（无按类型统计）"

        user_content = ADVISOR_USER.format(
            goal=report_data.get("goal", config.goal.description),
            report_summary=f"综合评分 {report_data.get('overall_score', 0)}/10, {report_data.get('task_count', 0)} 个任务\n" + "\n---\n".join(task_details),
            dimension_scores=json.dumps(dim_scores, ensure_ascii=False),
            category_scores=category_scores_text,
            weaknesses=json.dumps(weaknesses, ensure_ascii=False),
            error_patterns=json.dumps(errors, ensure_ascii=False),
            current_system_prompt=current_prompt or "（当前未设置系统提示词）",
            current_parameters=json.dumps(current_params, ensure_ascii=False),
            safety_issues=json.dumps(safety_violations, ensure_ascii=False) if safety_violations else "无安全违规",
        )

        advisors = config.pick_advisor_models()
        advisor_model = advisors[0] if advisors else (config.models[0] if config.models else None)
        if not advisor_model:
            return JSONResponse({"error": "无可用规划师模型"}, status_code=500)

        await broadcast_log("info", f"规划师模型: {advisor_model.full_id}")

        async with aiohttp.ClientSession() as session:
            raw_content = ""
            try:
                result = await model_chat(session, advisor_model, [
                    {"role": "system", "content": ADVISOR_SYSTEM},
                    {"role": "user", "content": user_content},
                ], temperature=0.4, max_tokens=16384)
                raw_content = result.get("content", "")
            except Exception as model_err:
                await broadcast_log("warn", f"规划师模型调用失败，启用本地容错方案: {model_err}")

            parsed = _parse_eval_json(raw_content)
            if not parsed:
                await broadcast_log("warn", "改进方案解析失败，尝试容错恢复")
                parsed = _build_fallback_improvement_plan(
                    raw_content=raw_content,
                    report_data=report_data,
                    current_prompt=current_prompt,
                )

            improvement_id = uuid.uuid4().hex[:12]
            improvement = {
                "id": improvement_id,
                "report_id": report_id,
                "timestamp": time.time(),
                "advisor_model": advisor_model.full_id,
                "plan": parsed,
            }

            imp_dir = config.data_dir / "improvements"
            imp_dir.mkdir(parents=True, exist_ok=True)
            imp_path = imp_dir / f"improve_{improvement_id}.json"
            imp_path.write_text(json.dumps(improvement, ensure_ascii=False, indent=2))

            await broadcast_log("info",
                f"改进方案已生成: {parsed.get('analysis_summary', '')[:80]}")

            return improvement

    except Exception as e:
        await broadcast_log("error", f"改进方案生成失败: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        _training_state["status"] = "idle"
        _training_state["current_phase"] = ""


@app.post("/api/improve/apply")
async def apply_improvement(body: dict):
    """将改进方案应用到 OpenClaw 配置"""
    from .openclaw_config import OpenClawConfigManager
    config = get_config()
    improvement_id = body.get("improvement_id", "")

    if not improvement_id:
        return JSONResponse({"error": "improvement_id is required"}, status_code=400)

    imp_path = config.data_dir / "improvements" / f"improve_{improvement_id}.json"
    if not imp_path.exists():
        return JSONResponse({"error": "improvement not found"}, status_code=404)

    imp_data = json.loads(imp_path.read_text())
    plan = imp_data.get("plan", {})

    await broadcast_log("info", f"应用改进方案 {improvement_id} 到 OpenClaw")

    try:
        oc_manager = OpenClawConfigManager(config)
        changes = oc_manager.apply_full_improvement(plan)

        should_restart = body.get("restart_gateway", True)
        if should_restart:
            restarted = oc_manager.restart_gateway()
            changes["gateway_restarted"] = restarted
            if restarted:
                await broadcast_log("info", "OpenClaw Gateway 已重启，等待就绪...")
                await asyncio.sleep(3)
            else:
                await broadcast_log("warn", "Gateway 重启失败，配置可能需要手动重启后生效")

        imp_data["applied_at"] = time.time()
        imp_data["apply_changes"] = changes
        imp_path.write_text(json.dumps(imp_data, ensure_ascii=False, indent=2))

        await broadcast_log("info",
            f"改进方案已应用: {len(changes.get('changes', []))} 项变更")

        return changes

    except Exception as e:
        await broadcast_log("error", f"应用改进方案失败: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/improvements")
async def list_improvements():
    """列出所有改进方案"""
    config = get_config()
    imp_dir = config.data_dir / "improvements"
    if not imp_dir.exists():
        return {"improvements": []}
    items = []
    for f in imp_dir.glob("improve_*.json"):
        try:
            data = json.loads(f.read_text())
            plan = data.get("plan", {})
            items.append({
                "id": data.get("id"),
                "report_id": data.get("report_id"),
                "timestamp": data.get("timestamp"),
                "advisor_model": data.get("advisor_model"),
                "analysis_summary": plan.get("analysis_summary", "")[:100],
                "applied_at": data.get("applied_at"),
            })
        except Exception:
            pass
    items.sort(key=lambda x: float(x.get("timestamp") or 0), reverse=True)
    return {"improvements": items}


@app.get("/api/improvements/{imp_id}")
async def get_improvement(imp_id: str):
    """获取改进方案详情"""
    config = get_config()
    imp_path = config.data_dir / "improvements" / f"improve_{imp_id}.json"
    if not imp_path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return json.loads(imp_path.read_text())


@app.post("/api/config/update")
async def update_config(body: dict):
    """更新训练配置"""
    global _config
    config = get_config()
    if "goal" in body:
        config.goal.description = body["goal"]
    if "max_iterations" in body:
        config.goal.max_iterations = int(body["max_iterations"])
    if "examiner_count" in body:
        config.goal.examiner_count = int(body["examiner_count"])
    if "advisor_count" in body:
        config.goal.advisor_count = int(body["advisor_count"])
    if "examiner_model_ids" in body:
        config.goal.examiner_model_ids = list(body["examiner_model_ids"]) if isinstance(body["examiner_model_ids"], (list, tuple)) else []
    if "advisor_model_ids" in body:
        config.goal.advisor_model_ids = list(body["advisor_model_ids"]) if isinstance(body["advisor_model_ids"], (list, tuple)) else []
    try:
        _apply_gateway_update(config, body)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    save_goal_config(config)
    await broadcast_log("info", "训练配置已更新")
    return {"ok": True}


def _apply_gateway_update(config: ClawTutorConfig, body: dict[str, Any]) -> bool:
    """从请求体中应用 gateway host/port 更新。"""
    changed = False
    gateway_body = body.get("gateway", {})
    if not isinstance(gateway_body, dict):
        gateway_body = {}
    if "gateway_host" in body and "host" not in gateway_body:
        gateway_body["host"] = body.get("gateway_host")
    if "gateway_port" in body and "port" not in gateway_body:
        gateway_body["port"] = body.get("gateway_port")

    if "host" in gateway_body:
        host = str(gateway_body.get("host", "")).strip()
        if not host:
            raise ValueError("gateway host 不能为空")
        config.gateway.host = host
        changed = True
    if "port" in gateway_body:
        try:
            port = int(gateway_body.get("port"))
        except (TypeError, ValueError):
            raise ValueError("gateway port 必须是数字")
        if not (1 <= port <= 65535):
            raise ValueError("gateway port 必须在 1-65535 之间")
        config.gateway.port = port
        changed = True
    return changed


@app.get("/api/gateway/config")
async def get_gateway_config():
    config = get_config()
    return {
        "host": config.gateway.host,
        "port": config.gateway.port,
        "ws_url": config.gateway.ws_url,
        "http_url": config.gateway.http_url,
    }


@app.post("/api/gateway/config")
async def save_gateway_config(body: dict):
    global _config
    config = get_config()
    try:
        changed = _apply_gateway_update(config, {"gateway": body})
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    if not changed:
        return JSONResponse({"error": "host 或 port 至少提供一个"}, status_code=400)
    save_goal_config(config)
    await broadcast_log(
        "info",
        f"Gateway 地址已更新: {config.gateway.host}:{config.gateway.port}",
    )
    return {
        "ok": True,
        "gateway": {
            "host": config.gateway.host,
            "port": config.gateway.port,
            "ws_url": config.gateway.ws_url,
            "http_url": config.gateway.http_url,
        },
    }


@app.post("/api/config/reload")
async def reload_config():
    global _config
    _config = load_config()
    await broadcast_log("info", f"配置已重新加载, 可用模型: {len(_config.models)}")
    return {"ok": True, "models_count": len(_config.models)}


@app.websocket("/ws/logs")
async def ws_logs(ws: WebSocket):
    await ws.accept()
    _log_subscribers.append(ws)
    try:
        await ws.send_json({"type": "connected", "ts": time.time()})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        if ws in _log_subscribers:
            _log_subscribers.remove(ws)


# ============ Frontend HTML ============

_FRONTEND_DIR = Path(__file__).parent / "frontend.html"


def _load_frontend() -> str:
    if _FRONTEND_DIR.exists():
        return _FRONTEND_DIR.read_text(encoding="utf-8")
    return "<html><body><h1>Frontend not found</h1></body></html>"


async def _check_gateway_connectivity(config: ClawTutorConfig) -> dict[str, Any]:
    ws_url = config.gateway.ws_url
    try:
        import websockets
        async with websockets.connect(
            ws_url,
            close_timeout=5,
            additional_headers={"Origin": config.gateway.http_url},
            proxy=None,
        ) as ws:
            async def recv_challenge():
                async for raw in ws:
                    data = json.loads(raw)
                    if data.get("type") == "event" and data.get("event") == "connect.challenge":
                        return True
                return False

            try:
                reached = await asyncio.wait_for(recv_challenge(), timeout=8)
                if reached:
                    return {"ok": True, "ws_url": ws_url, "status": "reachable"}
            except asyncio.TimeoutError:
                pass
        return {"ok": False, "ws_url": ws_url, "status": "no challenge received"}
    except Exception as e:
        return {"ok": False, "ws_url": ws_url, "status": str(e)}


def _load_latest_v2_metrics(config: ClawTutorConfig) -> dict[str, Any]:
    metrics_dir = config.data_dir / "v2" / "metrics"
    if not metrics_dir.exists():
        return {}
    files = sorted(metrics_dir.glob("iter-*.json"), reverse=True)
    if not files:
        return {}
    try:
        return json.loads(files[0].read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _build_training_health(config: ClawTutorConfig) -> dict[str, Any]:
    stability_dir = config.data_dir / "v2" / "stability"
    if not stability_dir.exists():
        return {
            "rollback_success_rate": None,
            "canary_pass_rate": None,
            "anchor_trend": [],
            "recent_degradation_alerts": [],
            "window_size": 0,
        }

    files = sorted(stability_dir.glob("iter-*.json"))
    snapshots: list[dict[str, Any]] = []
    for p in files:
        try:
            snapshots.append(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError, TypeError):
            continue

    if not snapshots:
        return {
            "rollback_success_rate": None,
            "canary_pass_rate": None,
            "anchor_trend": [],
            "recent_degradation_alerts": [],
            "window_size": 0,
        }

    rollback_attempts = [s for s in snapshots if (s.get("rollback") or {}).get("attempted")]
    rollback_success = [s for s in rollback_attempts if (s.get("rollback") or {}).get("success")]
    canary_items = [s for s in snapshots if s.get("canary")]
    canary_passed = [s for s in canary_items if (s.get("canary") or {}).get("is_healthy")]

    anchor_trend = []
    for s in snapshots[-10:]:
        ev = s.get("evaluation", {}) or {}
        anchor_score = ev.get("anchor_score")
        if anchor_score is None:
            continue
        anchor_trend.append({
            "iteration": s.get("iteration"),
            "anchor_score": anchor_score,
            "overall_score": ev.get("overall_score"),
        })

    recent = snapshots[-5:]
    alerts: list[dict[str, Any]] = []
    prev_anchor = None
    for s in recent:
        ev = s.get("evaluation", {}) or {}
        anchor = ev.get("anchor_score")
        if prev_anchor is not None and anchor is not None and (anchor - prev_anchor) < -0.5:
            alerts.append({
                "iteration": s.get("iteration"),
                "type": "anchor_drop",
                "message": f"Anchor 分数下降 {round(anchor - prev_anchor, 2)}",
            })
        prev_anchor = anchor if anchor is not None else prev_anchor
        if s.get("status") in {"canary_failed_rolled_back", "no_improvement"}:
            alerts.append({
                "iteration": s.get("iteration"),
                "type": s.get("status"),
                "message": f"训练状态: {s.get('status')}",
            })

    return {
        "rollback_success_rate": (
            round(len(rollback_success) / len(rollback_attempts), 4) if rollback_attempts else None
        ),
        "canary_pass_rate": (
            round(len(canary_passed) / len(canary_items), 4) if canary_items else None
        ),
        "anchor_trend": anchor_trend,
        "recent_degradation_alerts": alerts[-5:],
        "window_size": len(snapshots),
    }
