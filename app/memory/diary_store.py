from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.utils.text_encoding import repair_mojibake_if_needed, repair_text_values


TOKEN_RE = re.compile(r"[\wа-яА-ЯёЁ]{3,}", re.UNICODE)


@dataclass
class DiaryEntry:
    session_id: str
    summary: str
    mattered: list[str] = field(default_factory=list)
    user_cared_about: list[str] = field(default_factory=list)
    constraints_reaffirmed: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: f"diary_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiaryEntry":
        data = repair_text_values(data)
        return cls(
            id=str(data.get("id") or f"diary_{uuid4().hex[:12]}"),
            session_id=str(data.get("session_id") or "unknown"),
            timestamp=str(data.get("timestamp") or datetime.now(timezone.utc).isoformat()),
            summary=str(data.get("summary") or "").strip(),
            mattered=list(data.get("mattered", [])),
            user_cared_about=list(data.get("user_cared_about", [])),
            constraints_reaffirmed=list(data.get("constraints_reaffirmed", [])),
            changed=list(data.get("changed", [])),
            unresolved=list(data.get("unresolved", [])),
            tags=list(data.get("tags", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "summary": self.summary,
            "mattered": self.mattered,
            "user_cared_about": self.user_cared_about,
            "constraints_reaffirmed": self.constraints_reaffirmed,
            "changed": self.changed,
            "unresolved": self.unresolved,
            "tags": self.tags,
        }


class DiaryStore:
    def __init__(self, diary_dir: Path) -> None:
        self.diary_dir = diary_dir
        self.diary_dir.mkdir(parents=True, exist_ok=True)

    def save(self, entry: DiaryEntry) -> Path:
        path = self.diary_dir / f"{entry.session_id}.json"
        payload = repair_text_values(entry.to_dict())
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def load_all(self) -> list[DiaryEntry]:
        entries: list[DiaryEntry] = []
        for path in sorted(self.diary_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = repair_text_values(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                entries.append(DiaryEntry.from_dict(data))
        return entries

    def retrieve(self, query: str, limit: int = 2) -> list[DiaryEntry]:
        tokens = self._tokens(query)
        scored: list[tuple[float, DiaryEntry]] = []
        for index, entry in enumerate(self.load_all()):
            entry_text = " ".join(
                [
                    entry.summary,
                    " ".join(entry.mattered),
                    " ".join(entry.user_cared_about),
                    " ".join(entry.constraints_reaffirmed),
                    " ".join(entry.changed),
                    " ".join(entry.unresolved),
                    " ".join(entry.tags),
                ]
            )
            overlap = len(tokens & self._tokens(entry_text))
            recency = max(0.0, 1.0 - index * 0.1)
            score = overlap * 2.0 + recency
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:limit]]

    def format_for_prompt(self, entries: list[DiaryEntry]) -> str:
        if not entries:
            return "No relevant diary context."
        sections: list[str] = [
            "Diary is session-level continuity only. Do not treat diary lines as facts, commitments, or current project truth unless durable memory or the current user message confirms them."
        ]
        for entry in entries:
            summary = repair_mojibake_if_needed(entry.summary)
            lines = [f"- Diary note from session {entry.session_id}: {summary[:220]}"]
            if entry.constraints_reaffirmed:
                lines.append("  Reaffirmed in that session, not durable fact: " + "; ".join(entry.constraints_reaffirmed[:3]))
            if entry.unresolved:
                lines.append("  Possibly unresolved from that session: " + "; ".join(entry.unresolved[:3]))
            sections.append("\n".join(lines))
        return "\n".join(sections)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {token.casefold() for token in TOKEN_RE.findall(text)}
