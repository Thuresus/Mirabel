from __future__ import annotations

import re
from dataclasses import dataclass

from app.utils.text_encoding import repair_mojibake_if_needed


@dataclass(frozen=True)
class ContextPolicy:
    intent: str
    memory_enabled: bool
    memory_sections: list[str]
    max_memory_items: int
    diary_enabled: bool
    max_diary_entries: int
    history_limit_messages: int
    preferred_guard_level: str
    groundedness_level: str
    reason: str


class ContextPolicyRouter:
    """Small deterministic router for runtime context budgeting."""

    def route(self, user_message: str, mode: str) -> ContextPolicy:
        text = self._normalize(user_message)
        tokens = self._tokens(text)

        if self._has_any(text, MEMORY_DISCLOSURE_TERMS):
            return ContextPolicy(
                intent="memory_disclosure",
                memory_enabled=True,
                memory_sections=["project", "constraints", "preferences", "profile", "people", "plans"],
                max_memory_items=12,
                diary_enabled=True,
                max_diary_entries=2,
                history_limit_messages=4,
                preferred_guard_level="short",
                groundedness_level="strict",
                reason="explicit_memory_disclosure_request",
            )

        if self._has_any(text, CONTINUITY_TERMS):
            return ContextPolicy(
                intent="continuity",
                memory_enabled=True,
                memory_sections=["project", "constraints"],
                max_memory_items=4,
                diary_enabled=True,
                max_diary_entries=1,
                history_limit_messages=6,
                preferred_guard_level="full",
                groundedness_level="strict",
                reason="continuity_signal",
            )

        if self._has_any(text, MAINTENANCE_DEBUG_TERMS):
            return ContextPolicy(
                intent="maintenance_debug",
                memory_enabled=True,
                memory_sections=["project", "constraints"],
                max_memory_items=4,
                diary_enabled=False,
                max_diary_entries=0,
                history_limit_messages=4,
                preferred_guard_level="full",
                groundedness_level="very_strict",
                reason="maintenance_debug_signal",
            )

        if mode in {"advice", "compare", "planner"} or self._has_any(text, DECISION_TERMS):
            return ContextPolicy(
                intent="decision_advice",
                memory_enabled=True,
                memory_sections=["project", "constraints", "preferences"],
                max_memory_items=5,
                diary_enabled=self._has_any(text, CONTINUITY_TERMS),
                max_diary_entries=1,
                history_limit_messages=6,
                preferred_guard_level="full",
                groundedness_level="strict",
                reason=f"mode_or_decision_signal:{mode}",
            )

        if self._has_any(text, PROJECT_TERMS):
            return ContextPolicy(
                intent="project_status",
                memory_enabled=True,
                memory_sections=["project", "constraints"],
                max_memory_items=4,
                diary_enabled=False,
                max_diary_entries=0,
                history_limit_messages=4,
                preferred_guard_level="full",
                groundedness_level="strict",
                reason="project_signal",
            )

        if self._is_factual(text, tokens, mode):
            return ContextPolicy(
                intent="factual",
                memory_enabled=False,
                memory_sections=[],
                max_memory_items=0,
                diary_enabled=False,
                max_diary_entries=0,
                history_limit_messages=2,
                preferred_guard_level="short",
                groundedness_level="normal",
                reason="short_factual_question",
            )

        return ContextPolicy(
            intent="simple_chat",
            memory_enabled=False,
            memory_sections=[],
            max_memory_items=0,
            diary_enabled=False,
            max_diary_entries=0,
            history_limit_messages=2,
            preferred_guard_level="short",
            groundedness_level="normal",
            reason="default_light_context",
        )

    @staticmethod
    def _normalize(text: str) -> str:
        repaired = repair_mojibake_if_needed(text)
        return " ".join(repaired.casefold().strip().lstrip("\ufeff").split())

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[\wа-яё]{2,}", text, flags=re.IGNORECASE | re.UNICODE))

    @staticmethod
    def _has_any(text: str, markers: set[str]) -> bool:
        return any(marker in text for marker in markers)

    @staticmethod
    def _is_factual(text: str, tokens: set[str], mode: str) -> bool:
        if mode == "explain":
            return True
        if len(tokens) > 8:
            return False
        factual_starts = (
            "что такое ",
            "кто такой ",
            "кто такая ",
            "как называется ",
            "сколько ",
            "когда ",
            "what is ",
            "who is ",
            "how many ",
            "when ",
        )
        return text.endswith("?") and text.startswith(factual_starts)


CONTINUITY_TERMS = {
    "что мы решили",
    "что мы уже решили",
    "как мы решили",
    "уже решили",
    "в прошлый раз",
    "прошлый раз",
    "раньше",
    "предыдущ",
    "помнишь",
    "обсуждали",
    "говорили",
    "diary",
    "дневник",
    "last time",
    "previously",
    "what did we decide",
}

MAINTENANCE_DEBUG_TERMS = {
    "debug",
    "ошибка",
    "лог",
    "логи",
    "config",
    "конфиг",
    "настройк",
    "storage",
    "хранилищ",
    "memory",
    "память",
    "diary",
    "дневник",
    "prompt",
    "промпт",
    "завис",
    "нестабиль",
    "не работает",
    "что проверить",
    "400",
    "context size",
    "mojibake",
    "encoding",
    "кодиров",
}

DECISION_TERMS = {
    "стоит ли",
    "что лучше",
    "что делать дальше",
    "следующий шаг",
    "посоветуй",
    "выбрать",
    "решить",
    "не уверен",
    "не уверена",
    "сомневаюсь",
    "should i",
    "what should",
    "next step",
    "not sure",
}

PROJECT_TERMS = {
    "mirabel",
    "мирабель",
    "проект",
    "модель",
    "benchmark",
    "бенчмарк",
    "editor",
    "редактор",
    "runtime",
    "streaming",
    "retrieval",
    "cli",
    "desktop",
    "llm",
    "lm studio",
    "ollama",
    "json memory",
}

MEMORY_DISCLOSURE_TERMS = {
    "что у тебя записано в памяти",
    "что у тебя сохранено",
    "что ты помнишь",
    "покажи память",
    "покажи durable memory",
    "покажи долговременную память",
    "что сохранено обо мне",
    "что сохранено о проекте",
    "что ты знаешь обо мне",
    "what do you remember",
    "show memory",
    "show your memory",
    "what is in memory",
    "what do you have saved",
}
