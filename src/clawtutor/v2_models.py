"""V2 统一领域模型定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EpisodeTrace:
    task_id: str
    category: str
    expected_tools: list[str] = field(default_factory=list)
    used_tool_hints: list[str] = field(default_factory=list)
    response_chars: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "expected_tools": self.expected_tools,
            "used_tool_hints": self.used_tool_hints,
            "response_chars": self.response_chars,
            "events": self.events,
        }
