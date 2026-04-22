from __future__ import annotations

import re
from datetime import datetime, timezone

from app.memory.memory_store import MemoryStore
from app.memory.schemas import MemoryItem, MemoryType


TOKEN_RE = re.compile(r"[\wа-яА-ЯёЁ]{3,}", re.UNICODE)

SECTION_ORDER = ["project", "constraints", "preferences", "profile", "people", "plans"]
DEFAULT_SECTIONS = {"project", "constraints", "preferences"}
MAX_ITEMS_PER_SECTION = {
    "project": 3,
    "constraints": 3,
    "preferences": 2,
    "profile": 2,
    "people": 2,
    "plans": 2,
}
MAX_MEMORY_CONTEXT_CHARS = 1600
MAX_MEMORY_LINE_CHARS = 260

SECTION_KEYWORDS = {
    "project": {
        "mirabel",
        "project",
        "mvp",
        "app",
        "desktop",
        "cli",
        "backend",
        "provider",
        "model",
        "benchmark",
        "latency",
        "storage",
        "memory",
        "diary",
        "prompt",
        "проект",
        "мирабель",
        "модель",
        "бенчмарк",
        "память",
        "дневник",
        "ответ",
        "ответы",
        "качество",
        "задержка",
        "латентность",
    },
    "preferences": {
        "prefer",
        "preference",
        "style",
        "tone",
        "short",
        "practical",
        "нравится",
        "предпочитаю",
        "лучше",
        "коротко",
        "практично",
        "стиль",
        "тон",
    },
    "constraints": {
        "constraint",
        "scope",
        "avoid",
        "without",
        "postpone",
        "defer",
        "limit",
        "ограничение",
        "без",
        "нельзя",
        "отложить",
        "отложен",
        "пока",
        "голос",
        "telegram",
        "телеграм",
        "browser",
        "браузер",
    },
    "profile": {
        "about",
        "profile",
        "user",
        "personal",
        "обо",
        "профиль",
        "пользователь",
        "мне",
        "меня",
        "личное",
    },
    "people": {
        "person",
        "people",
        "friend",
        "team",
        "colleague",
        "family",
        "человек",
        "люди",
        "людей",
        "людях",
        "друг",
        "команда",
        "коллега",
        "коллеги",
        "семья",
    },
    "plans": {
        "plan",
        "task",
        "next",
        "todo",
        "step",
        "roadmap",
        "сделать",
        "план",
        "планы",
        "задача",
        "задачи",
        "следующий",
        "следующие",
        "дальше",
        "шаг",
        "шаги",
    },
}


TYPE_PRIORITY = {
    MemoryType.PROJECT: 1.35,
    MemoryType.PREFERENCE: 1.3,
    MemoryType.TASK: 1.05,
    MemoryType.PROFILE: 1.0,
    MemoryType.EPISODE: 0.75,
    MemoryType.REFLECTION: 0.35,
}

CONSTRAINT_TERMS = {
    "without",
    "no",
    "not",
    "postponed",
    "deferred",
    "later",
    "scope",
    "constraint",
    "avoid",
    "пока",
    "без",
    "не",
    "отлож",
    "позже",
    "огранич",
}

POSTPONED_DIRECTIONS = {
    "telegram",
    "voice",
    "screen",
    "vision",
    "vector",
    "database",
    "db",
    "agent",
    "agents",
    "tool",
    "tools",
    "integration",
    "integrations",
    "ui",
    "телеграм",
    "голос",
    "браузер",
    "агент",
    "интеграц",
}


class MemoryReader:
    def __init__(self, store: MemoryStore, max_items: int = 8) -> None:
        self.store = store
        self.max_items = max_items
        self.last_injected_categories: dict[str, list[dict[str, object]]] = {}
        self.last_selected_sections: list[str] = []
        self.last_budget: dict[str, object] = {}

    def retrieve(
        self,
        query: str,
        mode: str,
        sections: list[str] | None = None,
        max_items: int | None = None,
    ) -> list[MemoryItem]:
        query_tokens = self._tokens(query)
        selected_sections = set(sections) if sections is not None else self._route_sections(query_tokens, mode)
        self.last_selected_sections = [section for section in SECTION_ORDER if section in selected_sections]

        scored: list[tuple[float, MemoryItem]] = []
        for item in self.store.load():
            if item.type == MemoryType.REFLECTION:
                continue
            if self._is_expired(item) or item.confidence < 0.3:
                continue
            section = self._section_for_item(item)
            if section not in selected_sections:
                continue
            score = self._score(item, query_tokens, mode)
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return self._limit_by_section([item for _, item in scored], max_items=max_items)

    def format_for_prompt(self, items: list[MemoryItem]) -> str:
        categories = self._categorize(items)
        self.last_injected_categories = self._debug_categories(categories)
        self.last_budget = {
            "selected_sections": self.last_selected_sections,
            "max_items_per_section": MAX_ITEMS_PER_SECTION,
            "max_items": self.max_items,
            "max_total_chars": MAX_MEMORY_CONTEXT_CHARS,
        }
        if not items:
            return "No relevant stored memory."

        sections: list[str] = []
        self._append_section(
            sections,
            "User preferences - apply these when shaping the answer",
            categories["preferences"],
        )
        self._append_section(
            sections,
            "Current project state - treat as the current working context",
            categories["project"],
        )
        self._append_section(
            sections,
            "Constraints / postponed directions - do not recommend these as next steps unless the user asks",
            categories["constraints"],
        )
        self._append_section(
            sections,
            "User profile - use only when directly relevant",
            categories["profile"],
        )
        self._append_section(
            sections,
            "People context - use only when the user asks about these people",
            categories["people"],
        )
        self._append_section(
            sections,
            "Plans / confirmed tasks - prefer these over broad new directions",
            categories["plans"],
        )
        sections.append(
            "Memory application rule: use preferences and project constraints to shape the actual recommendation. "
            "If a direction is listed as postponed or out of scope, avoid suggesting it as the next step."
        )
        return self._fit_budget("\n\n".join(sections))

    def _categorize(self, items: list[MemoryItem]) -> dict[str, list[MemoryItem]]:
        categories: dict[str, list[MemoryItem]] = {section: [] for section in SECTION_ORDER}
        for item in items:
            categories[self._section_for_item(item)].append(item)
        return categories

    @staticmethod
    def _append_section(sections: list[str], title: str, items: list[MemoryItem]) -> None:
        if not items:
            return
        lines = [f"{title}:"]
        for item in items:
            content = MemoryReader._truncate(item.content, MAX_MEMORY_LINE_CHARS)
            lines.append(
                f"- ({item.type.value}, confidence={item.confidence:.2f}, id={item.id}) {content}"
            )
        sections.append("\n".join(lines))

    @staticmethod
    def _debug_categories(categories: dict[str, list[MemoryItem]]) -> dict[str, list[dict[str, object]]]:
        return {
            name: [
                {
                    "id": item.id,
                    "type": item.type.value,
                    "confidence": item.confidence,
                    "content": item.content[:160],
                }
                for item in items
            ]
            for name, items in categories.items()
            if items
        }

    def _score(self, item: MemoryItem, query_tokens: set[str], mode: str) -> float:
        item_tokens = self._tokens(" ".join([item.content, " ".join(item.tags)]))
        overlap = len(query_tokens & item_tokens)
        is_action_query = self._is_action_query(query_tokens)

        if not overlap and item.type not in {MemoryType.PREFERENCE, MemoryType.PROJECT, MemoryType.TASK}:
            return 0.0

        base = overlap * 2.0
        if item.type in {MemoryType.PREFERENCE, MemoryType.PROJECT}:
            base += 1.0
        if self._is_constraint(item):
            base += 2.0
        if mode in {"advice", "compare"} and item.type == MemoryType.PREFERENCE:
            base += 1.5
        if mode in {"coder", "planner"} and item.type in {MemoryType.PROJECT, MemoryType.TASK}:
            base += 1.8
        if is_action_query and item.type in {MemoryType.PROJECT, MemoryType.TASK, MemoryType.PREFERENCE}:
            base += 1.2
        return (base + item.confidence) * TYPE_PRIORITY[item.type]

    def _route_sections(self, query_tokens: set[str], mode: str) -> set[str]:
        selected = set(DEFAULT_SECTIONS)
        for section, keywords in SECTION_KEYWORDS.items():
            if query_tokens & keywords:
                selected.add(section)
        if mode in {"advice", "compare", "planner", "coder"}:
            selected.update({"project", "constraints", "preferences"})
        if mode in {"planner", "coder"}:
            selected.add("plans")
        if query_tokens & {"memory", "память", "diary", "дневник"}:
            selected.update({"project", "constraints", "plans"})
        return selected

    def _section_for_item(self, item: MemoryItem) -> str:
        text = " ".join([item.content, " ".join(item.tags)]).casefold()
        if self._is_constraint(item):
            return "constraints"
        if item.type == MemoryType.PREFERENCE:
            return "preferences"
        if item.type == MemoryType.PROJECT:
            return "project"
        if item.type == MemoryType.PROFILE:
            return "people" if self._looks_like_people_context(text) else "profile"
        if item.type == MemoryType.TASK:
            return "plans"
        if item.type == MemoryType.EPISODE:
            if self._looks_like_people_context(text):
                return "people"
            return "plans" if self._looks_like_plan_context(text) else "project"
        return "project"

    def _limit_by_section(self, items: list[MemoryItem], max_items: int | None = None) -> list[MemoryItem]:
        selected: list[MemoryItem] = []
        counts = {section: 0 for section in SECTION_ORDER}
        total_limit = self.max_items if max_items is None else max(0, max_items)
        for item in items:
            section = self._section_for_item(item)
            if counts[section] >= MAX_ITEMS_PER_SECTION[section]:
                continue
            selected.append(item)
            counts[section] += 1
            if len(selected) >= total_limit:
                break
        return selected

    @staticmethod
    def _fit_budget(text: str) -> str:
        if len(text) <= MAX_MEMORY_CONTEXT_CHARS:
            return text
        return text[: MAX_MEMORY_CONTEXT_CHARS - 120].rstrip() + "\n\n[Memory context truncated by prompt budget.]"

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {token.casefold() for token in TOKEN_RE.findall(text)}

    @staticmethod
    def _is_action_query(query_tokens: set[str]) -> bool:
        return bool(
            query_tokens
            & {
                "next",
                "should",
                "plan",
                "step",
                "steps",
                "what",
                "дальше",
                "следующий",
                "следующие",
                "план",
                "шаг",
                "шаги",
                "делать",
                "стоит",
            }
        )

    @staticmethod
    def _is_constraint(item: MemoryItem) -> bool:
        text = " ".join([item.content, " ".join(item.tags)]).casefold()
        has_constraint_term = any(term in text for term in CONSTRAINT_TERMS)
        has_postponed_direction = any(term in text for term in POSTPONED_DIRECTIONS)
        return item.type in {MemoryType.PROJECT, MemoryType.TASK, MemoryType.PREFERENCE} and (
            has_constraint_term and has_postponed_direction
        )

    @staticmethod
    def _is_expired(item: MemoryItem) -> bool:
        if not item.expires_at:
            return False
        try:
            return datetime.fromisoformat(item.expires_at) < datetime.now(timezone.utc)
        except ValueError:
            return False

    @staticmethod
    def _looks_like_people_context(text: str) -> bool:
        return any(
            marker in text
            for marker in {
                "person",
                "people",
                "friend",
                "colleague",
                "family",
                "человек",
                "люди",
                "друг",
                "коллег",
                "семь",
            }
        )

    @staticmethod
    def _looks_like_plan_context(text: str) -> bool:
        return any(
            marker in text
            for marker in {
                "task",
                "todo",
                "plan",
                "next",
                "step",
                "задач",
                "план",
                "следующ",
                "шаг",
            }
        )

    @staticmethod
    def _truncate(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 3)].rstrip() + "..."
