from __future__ import annotations

from typing import Any


MOJIBAKE_MARKERS = ("Р", "С", "Ð", "Ñ", "╨", "╤", "В·", "СЊ", "СЏ", "Рё")


def repair_mojibake_if_needed(text: str) -> str:
    """Conservatively repair common UTF-8 text decoded as cp1251/cp866.

    This is intentionally narrow: it only changes strings with strong mojibake
    markers and only keeps a repair if the result has more Cyrillic and fewer
    mojibake markers than the original.
    """

    if not text or not any(marker in text for marker in MOJIBAKE_MARKERS):
        return text

    candidates = [text]
    for encoding in ("cp1251", "cp866", "latin1"):
        try:
            candidates.append(text.encode(encoding).decode("utf-8"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue

    best = max(candidates, key=_repair_score)
    return best if _repair_score(best) > _repair_score(text) else text


def repair_text_values(value: Any) -> Any:
    if isinstance(value, str):
        return repair_mojibake_if_needed(value)
    if isinstance(value, list):
        return [repair_text_values(item) for item in value]
    if isinstance(value, dict):
        return {key: repair_text_values(item) for key, item in value.items()}
    return value


def _repair_score(text: str) -> int:
    cyrillic = sum(1 for char in text if "а" <= char.casefold() <= "я" or char in "ёЁ")
    mojibake = sum(text.count(marker) for marker in MOJIBAKE_MARKERS)
    replacement = text.count("�")
    return cyrillic * 3 - mojibake * 8 - replacement * 20
