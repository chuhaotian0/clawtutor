#!/usr/bin/env python3
"""ClawTutor 回归测试（Web/API 全链路）。

覆盖链路：
1) 前端可达
2) 基础 API: status/models/dimensions/safety
3) 目标解析
4) 评估
5) 报告查询
6) 改进生成
7) 改进应用（可关闭 gateway 重启）
8) V2 指标与干预接口
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass
class StepResult:
    name: str
    ok: bool
    elapsed_ms: int
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "elapsed_ms": self.elapsed_ms,
            "detail": self.detail,
        }


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 30,
) -> tuple[int, dict[str, Any]]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url=url, method=method, data=data, headers=headers)
    try:
        with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            status = int(resp.status)
            body = resp.read().decode("utf-8")
            return status, json.loads(body)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"error": body or f"http {e.code}"}
        return int(e.code), parsed


def _http_text(method: str, url: str, timeout: int = 15) -> tuple[int, str]:
    req = urllib.request.Request(url=url, method=method)
    with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return int(resp.status), resp.read().decode("utf-8", errors="ignore")


def _run_step(fn, name: str) -> tuple[StepResult, Any]:
    start = time.time()
    try:
        result = fn()
        elapsed = int((time.time() - start) * 1000)
        return StepResult(name=name, ok=True, elapsed_ms=elapsed), result
    except Exception as e:  # noqa: BLE001
        elapsed = int((time.time() - start) * 1000)
        return StepResult(name=name, ok=False, elapsed_ms=elapsed, detail=str(e)), None


def main() -> int:
    parser = argparse.ArgumentParser(description="ClawTutor Web/API 回归测试")
    parser.add_argument("--base-url", default="http://127.0.0.1:18800", help="Web API 地址")
    parser.add_argument("--goal", default="请创建一个文本文件并验证内容，若失败给出修复步骤", help="评估目标")
    parser.add_argument("--task-count", type=int, default=1, help="评估任务数量")
    parser.add_argument("--evaluate-timeout", type=int, default=360, help="评估接口超时(秒)")
    parser.add_argument("--restart-gateway", action="store_true", help="应用改进时是否重启 gateway")
    parser.add_argument("--out", default="", help="输出测试报告 JSON 文件")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    results: list[StepResult] = []
    runtime: dict[str, Any] = {"base_url": base}

    # 1) 前端
    step, _ = _run_step(lambda: _http_text("GET", f"{base}/"), "frontend")
    results.append(step)
    if not step.ok:
        return _finish(results, runtime, args.out)

    # 2) 基础 API
    for name, path in [
        ("status", "/api/status"),
        ("models", "/api/models"),
        ("dimensions", "/api/dimensions"),
        ("safety_report", "/api/safety/report"),
        ("v2_metrics_latest", "/api/v2/metrics/latest"),
        ("v2_overview", "/api/v2/overview"),
        ("v2_interventions", "/api/v2/interventions"),
    ]:
        step, payload = _run_step(lambda p=path: _http_json("GET", f"{base}{p}"), name)
        if step.ok:
            status, body = payload
            if status != 200 or not isinstance(body, dict):
                step.ok = False
                step.detail = f"unexpected response: status={status}"
        results.append(step)
        if not step.ok:
            return _finish(results, runtime, args.out)

    # 3) 目标解析
    step, payload = _run_step(
        lambda: _http_json("POST", f"{base}/api/goal/parse", {"goal": args.goal}, timeout=90),
        "goal_parse",
    )
    if step.ok:
        status, body = payload
        if status != 200 or "task_categories" not in body:
            step.ok = False
            step.detail = f"status={status}, missing task_categories"
    results.append(step)
    if not step.ok:
        return _finish(results, runtime, args.out)

    # 4) 评估
    step, payload = _run_step(
        lambda: _http_json(
            "POST",
            f"{base}/api/evaluate",
            {"goal": args.goal, "task_count": args.task_count},
            timeout=args.evaluate_timeout,
        ),
        "evaluate",
    )
    report_id = ""
    if step.ok:
        status, body = payload
        report_id = str(body.get("id", ""))
        if status != 200 or not report_id:
            step.ok = False
            step.detail = f"status={status}, body={json.dumps(body, ensure_ascii=False)[:300]}"
        else:
            runtime["report_id"] = report_id
            runtime["overall_score"] = body.get("overall_score")
    results.append(step)
    if not step.ok:
        return _finish(results, runtime, args.out)

    # 5) 报告列表 + 报告详情
    step, payload = _run_step(lambda: _http_json("GET", f"{base}/api/reports"), "reports_list")
    if step.ok:
        status, body = payload
        reports = body.get("reports", []) if isinstance(body, dict) else []
        if status != 200 or not any(r.get("id") == report_id for r in reports):
            step.ok = False
            step.detail = "new report id not found in list"
    results.append(step)
    if not step.ok:
        return _finish(results, runtime, args.out)

    step, payload = _run_step(lambda: _http_json("GET", f"{base}/api/reports/{report_id}"), "report_detail")
    if step.ok:
        status, body = payload
        if status != 200 or body.get("id") != report_id:
            step.ok = False
            step.detail = f"status={status}, detail id mismatch"
    results.append(step)
    if not step.ok:
        return _finish(results, runtime, args.out)

    # 6) 生成改进
    step, payload = _run_step(
        lambda: _http_json("POST", f"{base}/api/improve/generate", {"report_id": report_id}, timeout=180),
        "improve_generate",
    )
    improvement_id = ""
    if step.ok:
        status, body = payload
        improvement_id = str(body.get("id", ""))
        if status != 200 or not improvement_id:
            step.ok = False
            step.detail = f"status={status}, body={json.dumps(body, ensure_ascii=False)[:300]}"
        else:
            runtime["improvement_id"] = improvement_id
    results.append(step)
    if not step.ok:
        return _finish(results, runtime, args.out)

    # 7) 应用改进
    step, payload = _run_step(
        lambda: _http_json(
            "POST",
            f"{base}/api/improve/apply",
            {"improvement_id": improvement_id, "restart_gateway": bool(args.restart_gateway)},
            timeout=120,
        ),
        "improve_apply",
    )
    if step.ok:
        status, body = payload
        if status != 200 or "changes" not in body:
            step.ok = False
            step.detail = f"status={status}, body={json.dumps(body, ensure_ascii=False)[:300]}"
        else:
            runtime["applied_changes"] = len(body.get("changes", []))
    results.append(step)
    if not step.ok:
        return _finish(results, runtime, args.out)

    # 8) 改进列表包含刚生成的数据
    step, payload = _run_step(lambda: _http_json("GET", f"{base}/api/improvements"), "improvements_list")
    if step.ok:
        status, body = payload
        items = body.get("improvements", []) if isinstance(body, dict) else []
        if status != 200 or not any(i.get("id") == improvement_id for i in items):
            step.ok = False
            step.detail = "new improvement id not found in list"
    results.append(step)

    return _finish(results, runtime, args.out)


def _finish(results: list[StepResult], runtime: dict[str, Any], out_path: str) -> int:
    ok = all(r.ok for r in results)
    payload = {
        "ok": ok,
        "runtime": runtime,
        "steps": [r.to_dict() for r in results],
        "finished_at": int(time.time()),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
