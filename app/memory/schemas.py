from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from app.utils.text_encoding import repair_mojibake_if_needed, repair_text_values


class MemoryType(str, Enum):
    PROFILE = "profile"
    PREFERENCE = "preference"
    PROJECT = "project"
    EPISODE = "episode"
    REFLECTION = "reflection"
    TASK = "task"


class Explicitness(str, Enum):
    EXPLICIT = "explicit"
    REPEATED_PATTERN = "repeated_pattern"
    INFERRED = "inferred"
    REFLECTIVE = "reflective"


@dataclass
class MemoryItem:
    type: MemoryType
    content: str
    source: str
    confidence: float
    explicitness: Explicitness
    id: str = field(default_factory=lambda: f"mem_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    verified: bool = False
    expires_at: str | None = None
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryItem":
        return cls(
            id=str(data.get("id") or f"mem_{uuid4().hex[:12]}"),
            type=MemoryType(data["type"]),
            content=repair_mojibake_if_needed(str(data["content"]).strip()),
            source=repair_mojibake_if_needed(str(data.get("source") or "unknown")),
            confidence=float(data.get("confidence", 0.5)),
            explicitness=Explicitness(data.get("explicitness", Explicitness.INFERRED)),
            timestamp=str(data.get("timestamp") or datetime.now(timezone.utc).isoformat()),
            verified=bool(data.get("verified", False)),
            expires_at=data.get("expires_at"),
            tags=repair_text_values(list(data.get("tags", []))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type.value,
            "content": repair_mojibake_if_needed(self.content),
            "source": repair_mojibake_if_needed(self.source),
            "confidence": self.confidence,
            "explicitness": self.explicitness.value,
            "timestamp": self.timestamp,
            "verified": self.verified,
            "expires_at": self.expires_at,
            "tags": repair_text_values(self.tags),
        }


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": repair_mojibake_if_needed(self.content)}
