"""统一模型调用层

支持 Ollama 原生 API 和 OpenAI-compatible API（百炼/火山引擎/Moonshot），
所有调用均为 async，支持并发。
"""

from __future__ import annotations

import json
import logging
from typing import Any

import aiohttp

from .config import ModelInfo

logger = logging.getLogger("clawtutor.model_client")


class ModelClientError(Exception):
    pass


# ---------- Ollama ----------

async def _ollama_chat(
    session: aiohttp.ClientSession,
    model_info: ModelInfo,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """调用 Ollama /api/chat（非流式）"""
    url = f"{model_info.base_url.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": model_info.model_id,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
        },
    }
    if max_tokens:
        payload["options"]["num_predict"] = max_tokens

    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=300)) as resp:
        if resp.status != 200:
            text = await resp.text()
            raise ModelClientError(f"Ollama {model_info.model_id} 返回 {resp.status}: {text}")
        data = await resp.json()

    return {
        "role": "assistant",
        "content": data.get("message", {}).get("content", ""),
        "model": model_info.full_id,
        "usage": {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_duration_ms": (data.get("total_duration", 0)) / 1e6,
        },
    }


# ---------- OpenAI-compatible ----------

async def _openai_chat(
    session: aiohttp.ClientSession,
    model_info: ModelInfo,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """调用 OpenAI-compatible /v1/chat/completions"""
    base = model_info.base_url.rstrip("/")
    if not base.endswith("/v1"):
        url = f"{base}/chat/completions"
    else:
        url = f"{base}/chat/completions"

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if model_info.api_key:
        headers["Authorization"] = f"Bearer {model_info.api_key}"

    payload: dict[str, Any] = {
        "model": model_info.model_id,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens

    async with session.post(url, json=payload, headers=headers,
                            timeout=aiohttp.ClientTimeout(total=300)) as resp:
        if resp.status != 200:
            text = await resp.text()
            raise ModelClientError(
                f"OpenAI-compatible {model_info.full_id} 返回 {resp.status}: {text}"
            )
        data = await resp.json()

    choice = data.get("choices", [{}])[0]
    msg = choice.get("message", {})
    usage = data.get("usage", {})

    return {
        "role": "assistant",
        "content": msg.get("content", ""),
        "model": model_info.full_id,
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        },
    }


# ---------- 路由 ----------

async def chat(
    session: aiohttp.ClientSession,
    model_info: ModelInfo,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """统一聊天入口，根据 api_type 自动路由"""
    logger.info("调用模型 %s (api=%s)", model_info.full_id, model_info.api_type)
    if model_info.api_type == "ollama":
        return await _ollama_chat(session, model_info, messages, temperature, max_tokens)
    else:
        return await _openai_chat(session, model_info, messages, temperature, max_tokens)


async def chat_multi(
    session: aiohttp.ClientSession,
    models: list[ModelInfo],
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """并发调用多个模型，返回所有结果（失败的记录错误但不中断）"""
    import asyncio

    async def _safe_call(m: ModelInfo) -> dict[str, Any]:
        try:
            return await chat(session, m, messages, temperature, max_tokens)
        except Exception as e:
            logger.error("模型 %s 调用失败: %s", m.full_id, e)
            return {
                "role": "assistant",
                "content": "",
                "model": m.full_id,
                "error": str(e),
            }

    return await asyncio.gather(*[_safe_call(m) for m in models])
