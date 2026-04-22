from __future__ import annotations

from dataclasses import dataclass

from app.memory.diary_store import DiaryEntry


ToneState = str


@dataclass(frozen=True)
class ToneRoute:
    state: ToneState
    signals: list[str]


CALM_SUPPORTIVE_SIGNALS = {
    "hard day": 2,
    "today was hard": 2,
    "tired": 2,
    "exhausted": 2,
    "overwhelmed": 2,
    "upset": 2,
    "frustrated": 2,
    "burned out": 2,
    "burnt out": 2,
    "сегодня был тяж": 2,
    "тяжелый день": 2,
    "тяжёлый день": 2,
    "устал": 2,
    "устала": 2,
    "измотан": 2,
    "измотана": 2,
    "вымотан": 2,
    "вымотана": 2,
    "перегруж": 2,
    "расстро": 2,
    "раздраж": 2,
    "выгорел": 2,
    "выгорела": 2,
}


LIGHT_POSITIVE_SIGNALS = {
    "good news": 2,
    "happy": 2,
    "glad": 2,
    "relieved": 2,
    "excited": 2,
    "it worked": 2,
    "i did it": 2,
    "worked": 1,
    "получилось": 2,
    "сработало": 2,
    "я рад": 2,
    "я рада": 2,
    "очень рад": 2,
    "очень рада": 2,
    "доволен": 2,
    "довольна": 2,
    "счастлив": 2,
    "счастлива": 2,
    "облегчение": 2,
}


GROUNDING_STRUCTURED_SIGNALS = {
    "not sure": 2,
    "confused": 2,
    "stuck": 2,
    "what should i do next": 2,
    "can't decide": 2,
    "cannot decide": 2,
    "too many options": 2,
    "overwhelmed with options": 2,
    "не уверен": 2,
    "не уверена": 2,
    "не знаю что делать": 2,
    "что делать дальше": 2,
    "что мне делать дальше": 2,
    "не могу решить": 2,
    "не могу выбрать": 2,
    "застрял": 2,
    "застряла": 2,
    "запутал": 2,
    "запуталась": 2,
    "непонятно": 1,
    "не ясно": 1,
    "неясно": 1,
}


def detect_tone_state(user_text: str, mode: str) -> ToneRoute:
    text = " ".join(user_text.casefold().strip().split())
    if not text:
        return ToneRoute(state="default", signals=[])

    scores = {
        "calm_supportive": _score(text, CALM_SUPPORTIVE_SIGNALS),
        "light_positive": _score(text, LIGHT_POSITIVE_SIGNALS),
        "grounding_structured": _score(text, GROUNDING_STRUCTURED_SIGNALS),
    }
    ranked = sorted(scores.items(), key=lambda item: item[1][0], reverse=True)
    best_state, (best_score, best_signals) = ranked[0]

    if best_score < 2:
        return ToneRoute(state="default", signals=[])

    if mode in {"explain", "coder"} and best_state == "light_positive":
        return ToneRoute(state="default", signals=[])

    return ToneRoute(state=best_state, signals=best_signals)


def detect_diary_tone_state(entries: list[DiaryEntry]) -> ToneRoute:
    if not entries:
        return ToneRoute(state="default", signals=[])
    text = " ".join(
        " ".join(
            [
                entry.summary,
                " ".join(entry.mattered),
                " ".join(entry.user_cared_about),
                " ".join(entry.unresolved),
                " ".join(entry.tags),
            ]
        )
        for entry in entries[:2]
    ).casefold()
    scores = {
        "calm_supportive": _score(text, CALM_SUPPORTIVE_SIGNALS),
        "light_positive": _score(text, LIGHT_POSITIVE_SIGNALS),
        "grounding_structured": _score(text, GROUNDING_STRUCTURED_SIGNALS),
    }
    ranked = sorted(scores.items(), key=lambda item: item[1][0], reverse=True)
    best_state, (best_score, best_signals) = ranked[0]
    if best_score < 2:
        return ToneRoute(state="default", signals=[])
    return ToneRoute(state=best_state, signals=[f"diary:{signal}" for signal in best_signals[:3]])


def _score(text: str, signals: dict[str, int]) -> tuple[int, list[str]]:
    matched: list[str] = []
    score = 0
    for signal, weight in signals.items():
        if signal in text:
            matched.append(signal)
            score += weight
    return score, matched[:4]
