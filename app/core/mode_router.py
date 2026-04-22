from __future__ import annotations

from app.utils.text_encoding import repair_mojibake_if_needed


class ModeRouter:
    def select_mode(self, user_message: str) -> str:
        text = user_message.casefold()
        if self._has_any(text, ("стоит ли", "should i", "что лучше", "посоветуй")):
            return "advice"
        if self._has_any(text, ("сравни", "compare", "vs", "или")):
            return "compare"
        if self._has_any(text, ("объясни", "почему", "как работает", "explain")):
            return "explain"
        if self._has_any(text, ("план", "шаги", "roadmap", "что делать дальше")):
            return "planner"
        if self._has_any(text, ("код", "python", "ошибка", "debug", "рефактор")):
            return "coder"
        return "chat"

    @staticmethod
    def _has_any(text: str, markers: tuple[str, ...]) -> bool:
        return any(repair_mojibake_if_needed(marker).casefold() in text for marker in markers)
