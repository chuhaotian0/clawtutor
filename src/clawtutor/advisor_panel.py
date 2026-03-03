"""智囊团多模型讨论协调器

选取最强推理模型组成规划师团队，基于评估报告进行多轮讨论，
生成 OpenClaw 的改进方案。
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

import aiohttp

from .config import ClawTutorConfig, ModelInfo
from .conversation_store import ConversationStore
from .model_client import chat, chat_multi
from .prompts import (
    ADVISOR_SYSTEM,
    ADVISOR_USER,
    ADVISOR_DISCUSSION_SYSTEM,
    ADVISOR_DISCUSSION_USER,
    COORDINATOR_SYSTEM,
    COORDINATOR_USER_INIT,
    COORDINATOR_USER_ROUND,
)
from .reporter import report_summary_for_advisors

logger = logging.getLogger("clawtutor.advisor_panel")


async def run_advisor_panel(
    session: aiohttp.ClientSession,
    config: ClawTutorConfig,
    report: dict[str, Any],
    store: ConversationStore | None = None,
) -> dict[str, Any]:
    """运行完整的智囊团讨论流程，返回最终改进方案"""
    advisor_models = config.pick_advisor_models()
    logger.info(
        "智囊团成员: %s", ", ".join(m.full_id for m in advisor_models),
    )

    conv = None
    if store:
        conv = store.create(
            f"discussion-{uuid.uuid4().hex[:8]}",
            phase="discussion",
            participants=[m.full_id for m in advisor_models],
        )

    # --- 第一步：各规划师独立提出改进方案 ---
    report_info = report_summary_for_advisors(report)
    initial_proposals = await _collect_initial_proposals(
        session, advisor_models, config.goal.description, report_info
    )

    if conv:
        for model_id, proposal in initial_proposals.items():
            conv.add("assistant", proposal, model=model_id)

    # --- 第二步：多轮讨论 ---
    coordinator_model = advisor_models[0]
    final_plan = await _run_discussion_rounds(
        session=session,
        coordinator=coordinator_model,
        advisors=advisor_models,
        initial_proposals=initial_proposals,
        max_rounds=config.goal.discussion_rounds,
        conv=conv,
    )

    if conv and store:
        conv.add("system", json.dumps(final_plan, ensure_ascii=False), model="coordinator")
        store.save(conv)

    logger.info("智囊团讨论完成，共识信心度: %.2f", final_plan.get("confidence", 0))
    return final_plan


async def _collect_initial_proposals(
    session: aiohttp.ClientSession,
    advisors: list[ModelInfo],
    goal: str,
    report_info: dict[str, str],
) -> dict[str, str]:
    """各规划师并发生成初始改进提案"""
    messages = [
        {"role": "system", "content": ADVISOR_SYSTEM},
        {"role": "user", "content": ADVISOR_USER.format(
            goal=goal,
            report_summary=report_info["report_summary"],
            dimension_scores=report_info["dimension_scores"],
            category_scores=report_info.get("category_scores", "（无按类型统计）"),
            weaknesses=report_info["weaknesses"],
            error_patterns=report_info["error_patterns"],
            current_system_prompt=report_info.get("current_system_prompt", "（未提供）"),
            current_parameters=report_info.get("current_parameters", "（未提供）"),
            safety_issues=report_info.get("safety_issues", "无"),
        )},
    ]

    results = await chat_multi(session, advisors, messages, temperature=0.5)

    proposals: dict[str, str] = {}
    for result in results:
        model_id = result.get("model", "unknown")
        proposals[model_id] = result.get("content", "")

    return proposals


async def _run_discussion_rounds(
    session: aiohttp.ClientSession,
    coordinator: ModelInfo,
    advisors: list[ModelInfo],
    initial_proposals: dict[str, str],
    max_rounds: int,
    conv: Any | None = None,
) -> dict[str, Any]:
    """运行多轮讨论直到达成共识或用完轮次"""

    # 格式化初始提案供协调员阅读
    proposals_text = "\n\n".join(
        f"### 规划师 {i + 1} ({model_id}):\n{proposal}"
        for i, (model_id, proposal) in enumerate(initial_proposals.items())
    )

    # 协调员初始摘要
    coord_messages = [
        {"role": "system", "content": COORDINATOR_SYSTEM},
        {"role": "user", "content": COORDINATOR_USER_INIT.format(
            advisor_count=len(advisors),
            proposals=proposals_text,
        )},
    ]

    coord_result = await chat(session, coordinator, coord_messages, temperature=0.3)
    coordinator_summary = coord_result.get("content", "")

    if conv:
        conv.add("assistant", coordinator_summary, model=f"coordinator:{coordinator.full_id}")

    # 尝试解析协调员的摘要
    summary_data = _try_parse_json(coordinator_summary)
    if summary_data and summary_data.get("is_final"):
        return summary_data.get("final_plan", summary_data)

    # 多轮讨论
    for round_num in range(2, max_rounds + 1):
        logger.info("讨论第 %d 轮 / %d", round_num, max_rounds)

        # 各规划师回应
        advisor_responses = await _collect_discussion_responses(
            session, advisors, initial_proposals, coordinator_summary
        )

        if conv:
            for model_id, resp in advisor_responses.items():
                conv.add("assistant", resp, model=model_id)

        # 格式化回应
        responses_text = "\n\n".join(
            f"### 规划师 ({model_id}):\n{resp}"
            for model_id, resp in advisor_responses.items()
        )

        # 协调员更新摘要
        coord_messages.append({"role": "assistant", "content": coordinator_summary})
        coord_messages.append({"role": "user", "content": COORDINATOR_USER_ROUND.format(
            round=round_num,
            previous_summary=coordinator_summary,
            responses=responses_text,
        )})

        coord_result = await chat(session, coordinator, coord_messages, temperature=0.3)
        coordinator_summary = coord_result.get("content", "")

        if conv:
            conv.add("assistant", coordinator_summary,
                      model=f"coordinator:{coordinator.full_id}")

        summary_data = _try_parse_json(coordinator_summary)
        if summary_data and summary_data.get("is_final"):
            return summary_data.get("final_plan", summary_data)

    # 轮次用完，从最后的摘要中提取方案
    logger.warning("讨论轮次用完，从最后摘要中提取方案")
    return _extract_plan_from_summary(coordinator_summary, initial_proposals)


async def _collect_discussion_responses(
    session: aiohttp.ClientSession,
    advisors: list[ModelInfo],
    initial_proposals: dict[str, str],
    coordinator_summary: str,
) -> dict[str, str]:
    """各规划师对协调员问题的回应"""
    import asyncio

    async def _respond(advisor: ModelInfo) -> tuple[str, str]:
        my_proposal = initial_proposals.get(advisor.full_id, "")
        other_text = "\n".join(
            f"- {mid}: {prop[:300]}"
            for mid, prop in initial_proposals.items()
            if mid != advisor.full_id
        )
        messages = [
            {"role": "system", "content": ADVISOR_DISCUSSION_SYSTEM},
            {"role": "user", "content": ADVISOR_DISCUSSION_USER.format(
                my_proposal=my_proposal[:1000],
                coordinator_summary=coordinator_summary[:2000],
                other_responses=other_text[:1500],
            )},
        ]
        result = await chat(session, advisor, messages, temperature=0.4)
        return advisor.full_id, result.get("content", "")

    pairs = await asyncio.gather(*[_respond(a) for a in advisors])
    return dict(pairs)


def _extract_plan_from_summary(
    summary: str,
    proposals: dict[str, str],
) -> dict[str, Any]:
    """当讨论未能明确达成共识时，从内容中合成一个方案"""
    parsed = _try_parse_json(summary)
    if parsed and "final_plan" in parsed:
        return parsed["final_plan"]

    # 合并所有提案中的改进建议
    all_improvements: list[dict[str, Any]] = []
    for proposal_text in proposals.values():
        parsed_p = _try_parse_json(proposal_text)
        if parsed_p and "improvements" in parsed_p:
            all_improvements.extend(parsed_p["improvements"])

    return {
        "system_prompt_changes": "",
        "tool_adjustments": "",
        "few_shot_examples": [],
        "parameter_changes": {},
        "workflow_suggestions": "",
        "raw_improvements": all_improvements,
        "confidence": 0.5,
        "note": "讨论未能完全收敛，此为合并方案",
    }


def _try_parse_json(text: str) -> dict[str, Any] | None:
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
