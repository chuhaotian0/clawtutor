"""V2 改进包注册表（Intervention Registry）。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class Intervention:
    intervention_id: str
    name: str
    root_causes: list[str]
    strategy_type: str  # prompt | params | workflow | tool_policy
    payload: dict[str, Any]
    risk_level: str = "medium"
    historical_gain: float = 0.0
    usage_count: int = 0
    success_count: int = 0
    last_used_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "intervention_id": self.intervention_id,
            "name": self.name,
            "root_causes": self.root_causes,
            "strategy_type": self.strategy_type,
            "payload": self.payload,
            "risk_level": self.risk_level,
            "historical_gain": self.historical_gain,
            "usage_count": self.usage_count,
            "success_count": self.success_count,
            "last_used_at": self.last_used_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Intervention":
        return cls(
            intervention_id=str(data.get("intervention_id", "")),
            name=str(data.get("name", "")),
            root_causes=[str(x) for x in data.get("root_causes", [])],
            strategy_type=str(data.get("strategy_type", "workflow")),
            payload=dict(data.get("payload", {})),
            risk_level=str(data.get("risk_level", "medium")),
            historical_gain=float(data.get("historical_gain", 0.0) or 0.0),
            usage_count=int(data.get("usage_count", 0) or 0),
            success_count=int(data.get("success_count", 0) or 0),
            last_used_at=str(data.get("last_used_at", "")),
        )


class InterventionRegistry:
    """改进策略资产库，支持记录收益并按根因推荐。"""

    def __init__(self, data_dir: Path):
        self.path = data_dir / "v2" / "interventions" / "registry.json"
        self.experiment_path = data_dir / "v2" / "interventions" / "experiments.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._items: dict[str, Intervention] = {}
        self._load()
        if not self._items:
            self._seed_defaults()
            self._save()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for item in data.get("items", []):
                inv = Intervention.from_dict(item)
                self._items[inv.intervention_id] = inv
        except (json.JSONDecodeError, OSError, TypeError):
            self._items = {}

    def _save(self) -> None:
        data = {"updated_at": datetime.now().isoformat(), "items": [i.to_dict() for i in self._items.values()]}
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_all(self) -> list[Intervention]:
        return sorted(self._items.values(), key=lambda i: i.historical_gain, reverse=True)

    def recommend(self, root_causes: list[str], limit: int = 3) -> list[Intervention]:
        def score(item: Intervention) -> float:
            overlap = len(set(root_causes) & set(item.root_causes))
            success_rate = (item.success_count / item.usage_count) if item.usage_count else 0.0
            return overlap * 2.0 + item.historical_gain + success_rate

        ranked = sorted(self._items.values(), key=score, reverse=True)
        return [r for r in ranked if set(r.root_causes) & set(root_causes)][:limit]

    def record_outcome(
        self,
        intervention_ids: list[str],
        delta_score: float,
        success: bool,
        confidence: float = 1.0,
        source: str = "verify",
    ) -> None:
        if not intervention_ids:
            return
        if len(intervention_ids) > 1:
            self._record_group_experiment(intervention_ids, delta_score, success, confidence, source)
            return

        now = datetime.now().isoformat()
        iid = intervention_ids[0]
        inv = self._items.get(iid)
        if not inv:
            return
        inv.usage_count += 1
        if success:
            inv.success_count += 1
        conf = max(0.0, min(1.0, float(confidence)))
        weighted_delta = float(delta_score) * (0.4 + 0.6 * conf)
        inv.historical_gain = round((inv.historical_gain * 0.7) + (weighted_delta * 0.3), 4)
        inv.last_used_at = now
        self._save()

    def _record_group_experiment(
        self,
        intervention_ids: list[str],
        delta_score: float,
        success: bool,
        confidence: float,
        source: str,
    ) -> None:
        """多干预组合实验只记录实验日志，不污染单干预收益。"""
        payload = {
            "timestamp": datetime.now().isoformat(),
            "intervention_ids": intervention_ids,
            "delta_score": float(delta_score),
            "success": bool(success),
            "attribution_mode": "group_only",
            "confidence": max(0.0, min(1.0, float(confidence))),
            "source": source,
        }
        line = json.dumps(payload, ensure_ascii=False)
        with self.experiment_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _seed_defaults(self) -> None:
        defaults = [
            Intervention(
                intervention_id="int_action_first",
                name="行动优先执行协议",
                root_causes=["planning_failure", "execution_interruption"],
                strategy_type="prompt",
                payload={
                    "system_prompt_delta": "先执行再总结；每步必须产出可验证结果。",
                },
                risk_level="low",
            ),
            Intervention(
                intervention_id="int_tool_schema_guard",
                name="工具调用结构化约束",
                root_causes=["tool_protocol_failure"],
                strategy_type="workflow",
                payload={
                    "tool_adjustments": "工具参数严格 JSON 化，失败重试一次并输出错误定位。",
                },
                risk_level="low",
            ),
            Intervention(
                intervention_id="int_recovery_playbook",
                name="错误恢复剧本",
                root_causes=["recovery_failure", "hallucination"],
                strategy_type="few_shot",
                payload={
                    "few_shot_examples": [
                        "遇到错误时先复现、再定位、再最小修复、最后验证。",
                    ]
                },
                risk_level="medium",
            ),
        ]
        self._items = {d.intervention_id: d for d in defaults}
