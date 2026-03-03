"""A/B 实验管理：小样本预验证后再进入 Canary。"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .task_generator import TestTask


@dataclass
class ExperimentPlan:
    experiment_id: str
    tasks: list[TestTask]
    sample_size: int
    ratio: float


class ExperimentManager:
    def __init__(self, data_dir: Path):
        self.path = data_dir / "v2" / "interventions" / "ab_experiments.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def plan(self, tasks: list[TestTask], ratio: float = 0.15) -> ExperimentPlan:
        if not tasks:
            return ExperimentPlan(
                experiment_id=f"ab-{int(time.time())}",
                tasks=[],
                sample_size=0,
                ratio=ratio,
            )
        n = max(1, int(len(tasks) * ratio))
        sampled = list(tasks)
        random.shuffle(sampled)
        picked = sampled[:n]
        return ExperimentPlan(
            experiment_id=f"ab-{int(time.time())}",
            tasks=picked,
            sample_size=len(picked),
            ratio=ratio,
        )

    def summarize(
        self,
        plan: ExperimentPlan,
        delta_score: float,
        comparison: dict[str, Any],
    ) -> dict[str, Any]:
        conf = self._confidence_from_delta(delta_score, plan.sample_size)
        promote = bool(delta_score >= -0.05 and conf >= 0.55)
        summary = {
            "experiment_id": plan.experiment_id,
            "sample_size": plan.sample_size,
            "ratio": plan.ratio,
            "delta_score": round(float(delta_score), 4),
            "confidence": conf,
            "promote_to_canary": promote,
            "comparison": comparison,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return summary

    @staticmethod
    def _confidence_from_delta(delta_score: float, sample_size: int) -> float:
        base = 0.45 + min(0.3, max(-0.15, float(delta_score) * 0.18))
        sample_bonus = min(0.2, sample_size * 0.03)
        return round(max(0.0, min(1.0, base + sample_bonus)), 4)
