"""对话历史 JSON 存储

每次训练会话的所有对话记录（评估对话、智囊团讨论、验证对话）
保存为独立 JSON 文件，方便回溯与对比。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class Message:
    role: str
    content: str
    model: str = ""
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Conversation:
    conversation_id: str
    phase: str  # "evaluation", "discussion", "verification"
    participants: list[str] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(self, role: str, content: str, model: str = "", **meta: Any) -> Message:
        msg = Message(role=role, content=content, model=model, metadata=meta)
        self.messages.append(msg)
        return msg


class ConversationStore:
    """基于文件系统的对话存储"""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.conversations_dir = data_dir / "conversations"
        self.conversations_dir.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, Conversation] = {}

    def create(self, conversation_id: str, phase: str,
               participants: list[str] | None = None, **meta: Any) -> Conversation:
        conv = Conversation(
            conversation_id=conversation_id,
            phase=phase,
            participants=participants or [],
            metadata=meta,
        )
        self._index[conversation_id] = conv
        return conv

    def get(self, conversation_id: str) -> Conversation | None:
        if conversation_id in self._index:
            return self._index[conversation_id]
        path = self.conversations_dir / f"{conversation_id}.json"
        if path.exists():
            return self._load(path)
        return None

    def save(self, conv: Conversation) -> Path:
        path = self.conversations_dir / f"{conv.conversation_id}.json"
        data = _serialize_conversation(conv)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        self._index[conv.conversation_id] = conv
        return path

    def list_conversations(self, phase: str | None = None) -> list[dict[str, Any]]:
        result = []
        for path in sorted(self.conversations_dir.glob("*.json"), reverse=True):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if phase and data.get("phase") != phase:
                    continue
                result.append({
                    "id": data["conversation_id"],
                    "phase": data["phase"],
                    "created_at": data.get("created_at"),
                    "message_count": len(data.get("messages", [])),
                })
            except (json.JSONDecodeError, KeyError):
                continue
        return result

    def _load(self, path: Path) -> Conversation:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        conv = Conversation(
            conversation_id=data["conversation_id"],
            phase=data["phase"],
            participants=data.get("participants", []),
            created_at=data.get("created_at", 0),
            metadata=data.get("metadata", {}),
        )
        for m in data.get("messages", []):
            conv.messages.append(Message(
                role=m["role"],
                content=m["content"],
                model=m.get("model", ""),
                timestamp=m.get("timestamp", 0),
                metadata=m.get("metadata", {}),
            ))
        self._index[conv.conversation_id] = conv
        return conv


class ReportStore:
    """评估报告存储"""

    def __init__(self, data_dir: Path):
        self.reports_dir = data_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def save_report(self, report_id: str, report_data: dict[str, Any]) -> Path:
        path = self.reports_dir / f"{report_id}.json"
        report_data["saved_at"] = datetime.now().isoformat()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)
        return path

    def load_report(self, report_id: str) -> dict[str, Any] | None:
        path = self.reports_dir / f"{report_id}.json"
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_reports(self) -> list[str]:
        return [p.stem for p in sorted(self.reports_dir.glob("*.json"), reverse=True)]


def _serialize_conversation(conv: Conversation) -> dict[str, Any]:
    return {
        "conversation_id": conv.conversation_id,
        "phase": conv.phase,
        "participants": conv.participants,
        "created_at": conv.created_at,
        "metadata": conv.metadata,
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "model": m.model,
                "timestamp": m.timestamp,
                "metadata": m.metadata,
            }
            for m in conv.messages
        ],
    }
