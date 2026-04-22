from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from app.memory.schemas import ChatMessage
from app.utils.text_encoding import repair_mojibake_if_needed, repair_text_values


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    path: Path
    updated_at: str
    message_count: int
    preview: str


class SessionStore:
    def __init__(self, conversations_dir: Path, summaries_dir: Path) -> None:
        self.conversations_dir = conversations_dir
        self.summaries_dir = summaries_dir
        self.conversations_dir.mkdir(parents=True, exist_ok=True)
        self.summaries_dir.mkdir(parents=True, exist_ok=True)

    def save_conversation(self, session_id: str, messages: list[ChatMessage]) -> Path:
        path = self.conversations_dir / f"{session_id}.json"
        payload = {
            "session_id": session_id,
            "updated_at": datetime.now().astimezone().isoformat(),
            "messages": [message.to_dict() for message in messages],
        }
        payload = repair_text_values(payload)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_summary(self, session_id: str, summary: str) -> Path:
        path = self.summaries_dir / f"{session_id}.md"
        path.write_text(repair_mojibake_if_needed(summary), encoding="utf-8")
        return path

    def list_sessions(self, limit: int = 30) -> list[SessionInfo]:
        sessions: list[SessionInfo] = []
        for path in sorted(self.conversations_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = self._read_json(path)
            if not data:
                continue
            messages = data.get("messages", [])
            sessions.append(
                SessionInfo(
                    session_id=str(data.get("session_id") or path.stem),
                    path=path,
                    updated_at=str(data.get("updated_at") or ""),
                    message_count=len(messages) if isinstance(messages, list) else 0,
                    preview=self._preview(messages, path),
                )
            )
            if len(sessions) >= limit:
                break
        return sessions

    def load_messages(self, session_id: str) -> list[ChatMessage]:
        path = self.conversations_dir / f"{session_id}.json"
        data = self._read_json(path)
        messages = data.get("messages", []) if data else []
        if not isinstance(messages, list):
            return []
        loaded: list[ChatMessage] = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if isinstance(role, str) and isinstance(content, str):
                loaded.append(ChatMessage(role=role, content=content))
        return loaded

    def delete_session(self, session_id: str, diary_dir: Path | None = None) -> dict[str, Path]:
        removed: dict[str, Path] = {}
        targets = {
            "conversation": self.conversations_dir / f"{session_id}.json",
            "summary": self.summaries_dir / f"{session_id}.md",
        }
        if diary_dir is not None:
            targets["diary"] = diary_dir / f"{session_id}.json"
        for kind, path in targets.items():
            if not path.exists():
                continue
            path.unlink()
            removed[kind] = path
        return removed

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            data = repair_text_values(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _preview(messages: object, path: Path) -> str:
        if not isinstance(messages, list):
            return f"Broken session · {path.stem[-6:]}"
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                content = str(message.get("content") or "").strip()
                if content:
                    return repair_mojibake_if_needed(content)[:80]
        return f"Empty session · {path.stem[-6:]}"
