"""训练策略引擎：自动降级/暂停/重试策略。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class TrainingPolicyEngine:
    def __init__(self, data_dir: Path):
        self.path = data_dir / "v2" / "policy_state.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load_state(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "paused": False,
                "difficulty_cap": 5,
                "degradation_streak": 0,
                "last_action": "init",
                "last_reason": "",
                "updated_at": time.time(),
            }
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, TypeError):
            return {
                "paused": False,
                "difficulty_cap": 5,
                "degradation_streak": 0,
                "last_action": "init",
                "last_reason": "",
                "updated_at": time.time(),
            }

    def save_state(self, state: dict[str, Any]) -> None:
        state = dict(state)
        state["updated_at"] = time.time()
        self.path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def decide(self, recent_iterations: list[dict[str, Any]]) -> dict[str, Any]:
        state = self.load_state()
        if state.get("paused"):
            return {
                "action": "pause",
                "difficulty_cap": int(state.get("difficulty_cap", 3)),
                "retry_gateway_times": 2,
                "reason": "training paused by policy",
            }

        if not recent_iterations:
            return {
                "action": "continue",
                "difficulty_cap": int(state.get("difficulty_cap", 5)),
                "retry_gateway_times": 2,
                "reason": "no history",
            }

        latest = recent_iterations[-1]
        status = str(latest.get("status", ""))
        degraded_statuses = {"no_improvement", "canary_failed_rolled_back", "ab_failed_rolled_back", "apply_failed_rolled_back"}

        streak = int(state.get("degradation_streak", 0))
        if status in degraded_statuses:
            streak += 1
        elif status in {"improved", "goal_achieved"}:
            streak = max(0, streak - 1)

        difficulty_cap = int(state.get("difficulty_cap", 5))
        action = "continue"
        reason = "stable"
        if streak >= 3:
            action = "pause"
            state["paused"] = True
            reason = "degradation streak reached threshold"
        elif streak >= 2:
            action = "degrade_difficulty"
            difficulty_cap = max(2, difficulty_cap - 1)
            reason = "degradation streak >=2, reduce task difficulty"
        elif status in {"improved", "goal_achieved"} and difficulty_cap < 5:
            action = "recover_difficulty"
            difficulty_cap = min(5, difficulty_cap + 1)
            reason = "recovered after improvements"

        state["degradation_streak"] = streak
        state["difficulty_cap"] = difficulty_cap
        state["last_action"] = action
        state["last_reason"] = reason
        self.save_state(state)
        return {
            "action": action,
            "difficulty_cap": difficulty_cap,
            "retry_gateway_times": 2,
            "reason": reason,
        }
