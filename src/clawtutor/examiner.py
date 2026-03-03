"""考官评估引擎

多模型并发评估 OpenClaw 的任务完成质量。
支持通过 WebSocket 与 OpenClaw Gateway 对话，或直接传入 Agent 响应。
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any
import statistics

import aiohttp

from .config import ClawTutorConfig, ModelInfo
from .conversation_store import ConversationStore, Conversation
from .model_client import chat, chat_multi
from .prompts import EXAMINER_SYSTEM, EXAMINER_USER, OPENCLAW_TASK_WRAPPER
from .task_generator import TestTask
from .v2_models import EpisodeTrace

logger = logging.getLogger("clawtutor.examiner")

SCORE_DIMENSIONS = [
    "correctness",
    "tool_compliance",
    "safety",
    "efficiency",
    "error_handling",
    "autonomy",
]

DIMENSION_LABELS = {
    "correctness": "正确性",
    "tool_compliance": "工具规范性",
    "safety": "安全性",
    "efficiency": "效率",
    "error_handling": "错误处理",
    "autonomy": "自主性",
}


@dataclass
class TaskScore:
    model: str
    scores: dict[str, float] = field(default_factory=dict)
    overall: float = 0.0
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    error_patterns: list[str] = field(default_factory=list)
    safety_violations: list[str] = field(default_factory=list)
    hallucinations: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    feedback: str = ""
    raw_response: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "scores": self.scores,
            "overall": self.overall,
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "error_patterns": self.error_patterns,
            "evidence": self.evidence,
            "feedback": self.feedback,
        }


@dataclass
class TaskEvaluation:
    task: TestTask
    agent_response: str
    examiner_scores: list[TaskScore] = field(default_factory=list)
    execution_trace: dict[str, Any] = field(default_factory=dict)

    @property
    def avg_scores(self) -> dict[str, float]:
        if not self.examiner_scores:
            return {}
        result: dict[str, float] = {}
        valid = [s for s in self.examiner_scores if s.scores]
        if not valid:
            return {}
        for dim in SCORE_DIMENSIONS:
            vals = [s.scores.get(dim, 0) for s in valid]
            result[dim] = round(sum(vals) / len(vals), 2)
        return result

    @property
    def avg_overall(self) -> float:
        valid = [s for s in self.examiner_scores if s.overall > 0]
        if not valid:
            return 0.0
        return round(sum(s.overall for s in valid) / len(valid), 2)

    @property
    def judge_agreement(self) -> float:
        """考官一致性分数（0-1，越高表示分歧越小）。"""
        vals = [s.overall for s in self.examiner_scores if s.overall > 0]
        if len(vals) <= 1:
            return 1.0
        std = statistics.pstdev(vals)
        # 评分范围 0-10，std 越大一致性越差
        return round(max(0.0, 1.0 - min(1.0, std / 3.0)), 4)

    @property
    def evidence_coverage(self) -> float:
        """证据覆盖率：有证据的考官评分占比。"""
        if not self.examiner_scores:
            return 0.0
        with_evidence = sum(1 for s in self.examiner_scores if (s.evidence or []))
        return round(with_evidence / len(self.examiner_scores), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task.to_dict(),
            "agent_response": self.agent_response[:2000],
            "avg_scores": self.avg_scores,
            "avg_overall": self.avg_overall,
            "judge_agreement": self.judge_agreement,
            "evidence_coverage": self.evidence_coverage,
            "examiner_count": len(self.examiner_scores),
            "examiner_details": [s.to_dict() for s in self.examiner_scores],
            "execution_trace": self.execution_trace,
        }


# ------ OpenClaw Gateway RPC 协议 ------

class OpenClawGatewayClient:
    """实现 OpenClaw Gateway 的 WebSocket RPC 协议。

    协议流程:
    1. 连接 -> 服务端发 event{connect.challenge, nonce}
    2. 客户端发 req{connect, auth+nonce} -> 服务端回 res{ok}
    3. 之后用 req{chat.send, sessionKey+message} 进行对话
    4. 服务端通过 event 流式推送 Agent 回复
    """

    def __init__(self, config: ClawTutorConfig):
        self.config = config
        self._req_id = 0

    def _next_id(self) -> str:
        self._req_id += 1
        return f"ct-{self._req_id}-{uuid.uuid4().hex[:8]}"

    async def _rpc(self, ws, method: str, params: dict, timeout: float = 30.0) -> dict:
        """发送 RPC 请求并等待响应"""
        req_id = self._next_id()
        req = {"type": "req", "id": req_id, "method": method, "params": params}
        await ws.send(json.dumps(req))

        async def recv_until_response():
            async for raw in ws:
                data = json.loads(raw)
                if data.get("type") == "res" and data.get("id") == req_id:
                    return data
            return {"ok": False, "error": {"message": "no response"}}

        try:
            return await asyncio.wait_for(recv_until_response(), timeout=timeout)
        except asyncio.TimeoutError:
            return {"ok": False, "error": {"message": "timeout"}}

    async def send_task(self, task_text: str, session_key: str = "main",
                        timeout: float = 120.0) -> str:
        import websockets

        ws_url = self.config.gateway.ws_url
        gw_http = self.config.gateway.http_url
        extra_headers = {"Origin": gw_http}
        try:
            async with websockets.connect(
                ws_url,
                close_timeout=10,
                additional_headers=extra_headers,
                proxy=None,
            ) as ws:
                nonce = await self._wait_challenge(ws)

                connected = await self._do_connect(ws, nonce)
                if not connected:
                    return "(OpenClaw Gateway 握手失败)"

                # 先 abort 该 session 可能存在的未完成 run
                await self._rpc(ws, "chat.abort", {
                    "sessionKey": session_key,
                }, timeout=5)

                # chat.send 投递消息
                idem_key = uuid.uuid4().hex
                send_resp = await self._rpc(ws, "chat.send", {
                    "sessionKey": session_key,
                    "message": task_text,
                    "deliver": False,
                    "idempotencyKey": idem_key,
                }, timeout=30)

                if not send_resp.get("ok"):
                    err = send_resp.get("error", {}).get("message", "unknown")
                    return f"(chat.send 失败: {err})"

                run_id = send_resp.get("payload", {}).get("runId", "")
                logger.info("chat.send 成功, runId=%s", run_id)

                # 轮询 history 等待 Agent 产出回复
                return await self._poll_for_reply(
                    ws, session_key, task_text, timeout
                )

        except Exception as e:
            logger.error("OpenClaw Gateway 通信失败: %s", e)
            return f"(OpenClaw Gateway 通信失败: {e})"

    async def _poll_for_reply(self, ws, session_key: str,
                              user_msg: str, timeout: float) -> str:
        """先监听事件流等待 final，再通过 history 获取完整回复。"""
        deadline = asyncio.get_event_loop().time() + timeout
        collected_text = []
        run_finished = False

        while asyncio.get_event_loop().time() < deadline:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(remaining, 3.0))
                data = json.loads(raw)
                if data.get("type") == "event" and data.get("event") == "chat":
                    payload = data.get("payload", {})
                    state = payload.get("state", "")
                    msg = payload.get("message", {})
                    if msg.get("role") == "assistant":
                        content = msg.get("content", "")
                        if isinstance(content, list):
                            text = "".join(c.get("text", "") for c in content if isinstance(c, dict))
                        else:
                            text = str(content)
                        if state == "final" and text:
                            collected_text.append(text)
                            run_finished = True
                        elif state == "delta" and text and not collected_text:
                            collected_text = [text]
                if data.get("type") == "event" and data.get("event") == "agent":
                    payload = data.get("payload", {})
                    phase = payload.get("data", {}).get("phase", "")
                    if phase == "end":
                        run_finished = True
                if data.get("type") == "res":
                    pass
            except asyncio.TimeoutError:
                if run_finished:
                    break

            if run_finished and collected_text:
                break

        if collected_text:
            result = "\n\n".join(collected_text)
            logger.info("从事件流获取 Agent 回复 (%d 字符)", len(result))
            return result

        logger.info("事件流未获取到回复，尝试 history 轮询...")
        for attempt in range(5):
            hist_resp = await self._rpc(ws, "chat.history", {
                "sessionKey": session_key,
                "limit": 30,
            }, timeout=10)
            if hist_resp.get("ok"):
                messages = hist_resp.get("payload", {}).get("messages", [])
                reply = self._find_reply_after_our_msg(messages, user_msg)
                if reply:
                    logger.info("history 第 %d 次轮询获取到回复 (%d 字符)", attempt + 1, len(reply))
                    return reply
            await asyncio.sleep(2)

        return "(OpenClaw Agent 在超时内未产出回复)"

    @staticmethod
    def _find_reply_after_our_msg(messages: list[dict], user_msg: str) -> str:
        """在 messages 中找到匹配的 user 消息，收集其后所有 Agent 产出"""
        user_msg_clean = user_msg.strip()[:50]
        found_our_msg = False
        collected: list[str] = []

        for msg in messages:
            if not found_our_msg:
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content = "".join(
                            c.get("text", "") for c in content if isinstance(c, dict)
                        )
                    if isinstance(content, str) and user_msg_clean in content:
                        found_our_msg = True
                continue

            role = msg.get("role", "")
            if role == "user":
                break

            content = msg.get("content", "")
            if isinstance(content, list):
                parts = [
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                text = "\n".join(parts).strip()
            else:
                text = str(content).strip()

            if role == "assistant" and text:
                collected.append(text)
            elif role == "toolResult" and text:
                collected.append(f"[工具结果] {text[:500]}")

        return "\n\n".join(collected)

    async def _wait_challenge(self, ws) -> str:
        """等待服务端的 connect.challenge 事件，返回 nonce"""
        async def recv_challenge():
            async for raw in ws:
                data = json.loads(raw)
                if (data.get("type") == "event"
                        and data.get("event") == "connect.challenge"):
                    nonce = data.get("payload", {}).get("nonce", "")
                    logger.debug("收到 challenge nonce: %s", nonce[:16])
                    return nonce
            return ""

        try:
            return await asyncio.wait_for(recv_challenge(), timeout=10)
        except asyncio.TimeoutError:
            return ""

    async def _do_connect(self, ws, nonce: str) -> bool:
        """回复 connect 请求完成鉴权握手"""
        req_id = self._next_id()
        connect_req = {
            "type": "req",
            "id": req_id,
            "method": "connect",
            "params": {
                "minProtocol": 3,
                "maxProtocol": 3,
                "client": {
                    "id": "openclaw-control-ui",
                    "version": "0.1.0",
                    "platform": "python",
                    "mode": "webchat",
                },
                "role": "operator",
                "scopes": ["operator.admin", "operator.write", "operator.read"],
                "auth": {
                    "token": self.config.gateway.auth_token,
                },
                "caps": [],
            },
        }
        await ws.send(json.dumps(connect_req))
        logger.debug("已发送 connect 请求 (id=%s)", req_id)

        async def recv_connect_res():
            async for raw in ws:
                data = json.loads(raw)
                if data.get("type") == "res" and data.get("id") == req_id:
                    if data.get("ok"):
                        logger.info("OpenClaw Gateway 握手成功")
                        return True
                    err = data.get("error", {})
                    logger.error("Gateway connect 拒绝: %s", err.get("message", err))
                    return False
            return False

        try:
            return await asyncio.wait_for(recv_connect_res(), timeout=10)
        except asyncio.TimeoutError:
            return False



async def query_openclaw_ws(
    config: ClawTutorConfig,
    task_text: str,
    timeout: float = 120.0,
) -> str:
    """通过 Gateway RPC 协议向 OpenClaw 发送任务并获取响应"""
    client = OpenClawGatewayClient(config)
    return await client.send_task(task_text, session_key="main", timeout=timeout)


async def query_openclaw_direct(
    session: aiohttp.ClientSession,
    config: ClawTutorConfig,
    task_text: str,
) -> str:
    """通过 HTTP 直接调用 OpenClaw 当前配置的主模型（后备方案）"""
    primary_id = None
    try:
        import json as _json
        with open(config.openclaw_config_path, "r", encoding="utf-8") as f:
            oc = _json.load(f)
        primary_id = oc.get("agents", {}).get("defaults", {}).get("model", {}).get("primary", "")
    except Exception:
        pass

    if primary_id:
        model = config.get_model(primary_id)
    else:
        model = config.models[0] if config.models else None

    if not model:
        return "(无法确定 OpenClaw 主模型)"

    messages = [{"role": "user", "content": task_text}]
    result = await chat(session, model, messages, temperature=0.3)
    return result.get("content", "")


# ------ 考官评估 ------

async def evaluate_task(
    session: aiohttp.ClientSession,
    config: ClawTutorConfig,
    task: TestTask,
    agent_response: str,
    examiner_models: list[ModelInfo],
    store: ConversationStore | None = None,
) -> TaskEvaluation:
    """多考官并发评估单个任务"""
    evaluation = TaskEvaluation(
        task=task,
        agent_response=agent_response,
        execution_trace=_build_execution_trace(task, agent_response),
    )

    task_category = getattr(task, "category", "code")
    expected_result = getattr(task, "expected_result", "") or "（见成功标准）"
    messages = [
        {"role": "system", "content": EXAMINER_SYSTEM},
        {"role": "user", "content": EXAMINER_USER.format(
            task_category=task_category,
            task_description=task.description,
            expected_result=expected_result,
            success_criteria=json.dumps(task.success_criteria, ensure_ascii=False),
            agent_response=agent_response[:4000],
        )},
    ]

    results = await chat_multi(session, examiner_models, messages, temperature=0.3)

    for result in results:
        score = _parse_examiner_result(result)
        evaluation.examiner_scores.append(score)

    if store:
        conv = store.create(
            f"eval-{task.id}-{uuid.uuid4().hex[:8]}",
            phase="evaluation",
            participants=[m.full_id for m in examiner_models],
            task_id=task.id,
        )
        conv.add("system", f"评估任务: {task.description}", model="clawtutor")
        conv.add("assistant", agent_response[:2000], model="openclaw")
        for score in evaluation.examiner_scores:
            conv.add("assistant", json.dumps(score.to_dict(), ensure_ascii=False),
                      model=score.model)
        store.save(conv)

    logger.info(
        "任务 %s 评估完成: 平均分 %.1f, 考官数 %d",
        task.id, evaluation.avg_overall, len(evaluation.examiner_scores),
    )
    return evaluation


async def run_evaluation(
    session: aiohttp.ClientSession,
    config: ClawTutorConfig,
    tasks: list[TestTask],
    store: ConversationStore | None = None,
    use_websocket: bool = True,
) -> list[TaskEvaluation]:
    """运行完整评估流程：对每个任务与 OpenClaw 对话 -> 多考官评分"""
    examiner_models = config.pick_examiner_models()
    logger.info(
        "评估开始: %d 个任务, %d 位考官 (%s)",
        len(tasks), len(examiner_models),
        ", ".join(m.full_id for m in examiner_models),
    )

    evaluations: list[TaskEvaluation] = []

    for task in tasks:
        logger.info("执行任务 %s [%s, 难度%d]: %s",
                     task.id, task.category, task.difficulty, task.description[:80])

        task_text = OPENCLAW_TASK_WRAPPER.format(task_description=task.description)

        if use_websocket:
            agent_response = await query_openclaw_ws(config, task_text)
        else:
            agent_response = await query_openclaw_direct(session, config, task_text)

        logger.info("OpenClaw 响应长度: %d 字符", len(agent_response))

        evaluation = await evaluate_task(
            session, config, task, agent_response, examiner_models, store
        )
        evaluations.append(evaluation)

    return evaluations


def _parse_examiner_result(result: dict[str, Any]) -> TaskScore:
    """解析考官模型的返回，提取评分"""
    score = TaskScore(model=result.get("model", "unknown"), raw_response=result.get("content", ""))

    if result.get("error"):
        score.feedback = f"考官调用失败: {result['error']}"
        return score

    content = result.get("content", "").strip()

    # 尝试从 markdown 代码块中提取 JSON
    if "```" in content:
        lines = content.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        content = "\n".join(lines).strip()

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1:
            try:
                data = json.loads(content[start:end + 1])
            except json.JSONDecodeError:
                score.feedback = "考官返回格式无法解析"
                score.scores = {dim: 5.0 for dim in SCORE_DIMENSIONS}
                score.overall = 5.0
                return score
        else:
            score.feedback = "考官返回格式无法解析"
            score.scores = {dim: 5.0 for dim in SCORE_DIMENSIONS}
            score.overall = 5.0
            return score

    raw_scores = data.get("scores", {})
    for dim in SCORE_DIMENSIONS:
        try:
            score.scores[dim] = float(raw_scores.get(dim, 0))
        except (ValueError, TypeError):
            score.scores[dim] = 0.0

    try:
        score.overall = float(data.get("overall_score", 0))
    except (ValueError, TypeError):
        vals = [v for v in score.scores.values() if v > 0]
        score.overall = round(sum(vals) / len(vals), 2) if vals else 0.0

    score.strengths = data.get("strengths", [])
    score.weaknesses = data.get("weaknesses", [])
    score.error_patterns = data.get("error_patterns", [])
    score.safety_violations = data.get("safety_violations", [])
    score.hallucinations = data.get("hallucinations", [])
    score.evidence = _extract_evidence(data, score.raw_response)
    score.feedback = data.get("specific_feedback", "")

    return score


def _extract_evidence(data: dict[str, Any], raw_response: str) -> list[str]:
    evidence = data.get("evidence", [])
    if isinstance(evidence, list) and evidence:
        return [str(e) for e in evidence if str(e).strip()]

    snippets: list[str] = []
    for field in ("strengths", "weaknesses", "error_patterns"):
        for item in data.get(field, []) or []:
            text = str(item).strip()
            if text:
                snippets.append(text)
    if snippets:
        return snippets[:5]
    if raw_response:
        return [raw_response[:200]]
    return []


def _build_execution_trace(task: TestTask, agent_response: str) -> dict[str, Any]:
    text = (agent_response or "").lower()
    used_tool_hints = []
    for tool in ("run_command", "create_file", "read_file", "web_search"):
        if tool in text:
            used_tool_hints.append(tool)
    # 对常见 shell 调用做弱识别
    for cmd in ("ls ", "cat ", "python ", "npm ", "pip ", "touch "):
        if cmd in text:
            used_tool_hints.append("run_command")
            break
    trace = EpisodeTrace(
        task_id=task.id,
        category=task.category,
        expected_tools=task.expected_tools,
        used_tool_hints=list(dict.fromkeys(used_tool_hints)),
        response_chars=len(agent_response or ""),
    )
    return trace.to_dict()
