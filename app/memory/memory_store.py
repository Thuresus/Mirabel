from __future__ import annotations

import json
from pathlib import Path

from app.memory.schemas import MemoryItem
from app.utils.text_encoding import repair_text_values


class MemoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def load(self) -> list[MemoryItem]:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        raw = repair_text_values(raw)
        return [MemoryItem.from_dict(item) for item in raw]

    def save(self, items: list[MemoryItem]) -> None:
        payload = repair_text_values([item.to_dict() for item in items])
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_many(self, new_items: list[MemoryItem]) -> list[MemoryItem]:
        existing = self.load()
        merged = existing[:]
        for item in new_items:
            if not self._is_duplicate(item, merged):
                merged.append(item)
        self.save(merged)
        return merged

    @staticmethod
    def _is_duplicate(candidate: MemoryItem, existing: list[MemoryItem]) -> bool:
        normalized = candidate.content.strip().casefold()
        return any(item.type == candidate.type and item.content.strip().casefold() == normalized for item in existing)
