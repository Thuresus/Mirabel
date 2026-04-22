from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from app.memory.memory_store import MemoryStore
from app.memory.schemas import Explicitness, MemoryItem, MemoryType
from app.models.llm_client import LLMClient
from app.core.groundedness import has_user_commitment, text_tokens


ASSISTANT_PLAN_PATTERNS = (
    re.compile(r"\bday\s*\d+\b", re.IGNORECASE),
    re.compile(r"\bphase\s*\d+\b", re.IGNORECASE),
    re.compile(r"\bweek\s*\d+\b", re.IGNORECASE),
    re.compile(r"\bstep\s*\d+\b", re.IGNORECASE),
    re.compile(r"\bnext step\b", re.IGNORECASE),
    re.compile(r"\brecommended\b", re.IGNORECASE),
    re.compile(r"\bsuggest(?:ed|ion)?\b", re.IGNORECASE),
    re.compile(r"\bimplement\b", re.IGNORECASE),
    re.compile(r"\btest\b", re.IGNORECASE),
    re.compile(r"\bvalidate\b", re.IGNORECASE),
    re.compile(r"\bfollow-?up\b", re.IGNORECASE),
    re.compile(r"\bпровер(?:ить|ка)\b", re.IGNORECASE),
    re.compile(r"\bследующ(?:ий|им|ие)\s+шаг\b", re.IGNORECASE),
    re.compile(r"\bя\s+бы\b", re.IGNORECASE),
    re.compile(r"\bлучше\s+(?:сначала|выбрать|сделать)\b", re.IGNORECASE),
)

USER_COMMITMENT_MARKERS = (
    "user confirmed",
    "user accepted",
    "user decided",
    "user committed",
    "explicitly agreed",
    "explicit user",
    "пользователь подтвердил",
    "пользователь решил",
    "пользователь согласился",
    "я сделаю",
    "давай сделаем",
    "запиши",
)


USER_COMMITMENT_MARKERS = USER_COMMITMENT_MARKERS + (
    "пользователь подтвердил",
    "пользователь решил",
    "пользователь согласился",
    "пользователь попросил",
    "пользователь явно",
    "я сделаю",
    "давай сделаем",
    "запиши",
    "сделай",
    "поставь",
    "отложи",
)

ASSISTANT_EVIDENCE_MARKERS = (
    "assistant:",
    "mirabel:",
    "assistant said",
    "assistant recommended",
    "mirabel suggested",
    "follow-up tasks",
    "summary:",
    "decisions:",
    "assistant confirms",
    "ассистент",
    "mirabel сказала",
    "mirabel предложила",
)

TEMPORARY_CONCLUSION_MARKERS = (
    "тестирование",
    "проверка",
    "проверить",
    "следующий шаг",
    "что править дальше",
    "выбор ollama",
    "выбрать ollama",
    "выбор lm studio",
    "temporary",
    "current test",
    "benchmark",
    "follow-up",
)

MIRABEL_PROFILE_MARKERS = (
    "mirabel is",
    "mirabel should",
    "mirabel designed",
    "mirabel помогает",
    "локальный помощник",
    "помощник для текстовых задач",
)


@dataclass(frozen=True)
class MemoryDecision:
    item: MemoryItem
    accepted: bool
    reason: str


class MemoryWriter:
    def __init__(self, llm: LLMClient, store: MemoryStore) -> None:
        self.llm = llm
        self.store = store
        self.logger = logging.getLogger("mirabel")
        self.last_decisions: list[MemoryDecision] = []
        self._current_transcript = ""
        self._current_user_lines: list[str] = []

    def extract_and_store(self, session_id: str, summary: str, transcript: str) -> list[MemoryItem]:
        self._current_transcript = transcript
        self._current_user_lines = self._extract_user_lines(transcript)
        prompt = self._build_prompt(summary, transcript)
        raw = self.llm.complete(
            [
                {"role": "system", "content": "You extract conservative structured memory as JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
        candidates = self._parse_candidates(raw, session_id)
        self.last_decisions = [self._evaluate_candidate(item) for item in candidates]
        accepted = [decision.item for decision in self.last_decisions if decision.accepted]
        self.store.add_many(accepted)
        self._log_decisions()
        return accepted

    @staticmethod
    def _build_prompt(summary: str, transcript: str) -> str:
        return f"""
Extract long-term memory candidates for Mirabel.

Return JSON array only. If nothing is safe to store, return [].

Allowed types:
- profile: stable user facts
- preference: stable/repeated user preferences
- project: stable current project facts or confirmed constraints
- episode: important user-confirmed decisions or milestones
- reflection: tentative interpretation only; never a fact
- task: only explicit user-owned or user-confirmed commitments

Critical memory hygiene rules:
- Assistant-generated plans, suggestions, recommendations, roadmaps, Day 1/Day 2 lists, and planner outputs are NOT memory by default.
- Do NOT store tasks proposed by Mirabel unless the user clearly accepted, confirmed, or committed to them.
- Do NOT store assistant-proposed next steps as project facts.
- Do NOT store temporary conclusions from a benchmark, comparison, diary, summary, or planning answer as durable memory.
- Do NOT store anything whose only evidence comes from the assistant, session summary, diary, or follow-up task list.
- Do NOT store Mirabel's self-description as user profile memory.
- Do NOT store reflections here. Session reflections belong in diary entries, not durable memory.
- Project memory should prefer stable facts over transient plans.
- A task must be grounded in user words, not assistant advice.
- If the evidence is only in an assistant message, omit it.
- If the user did not clearly confirm a suggestion, omit it.
- Reflections are not facts. Return no durable item for a tentative interpretation.
- Memory is not truth.
- Be very selective; prefer 0-2 memory items total.

Each item must include:
{{
  "type": "profile | preference | project | episode | reflection | task",
  "content": "...",
  "confidence": 0.0,
  "explicitness": "explicit | repeated_pattern | inferred | reflective",
  "evidence": "brief quote/paraphrase from USER message only",
  "accepted_reason": "why this is safe long-term memory",
  "verified": false,
  "expires_at": null,
  "tags": []
}}

Session summary:
{summary}

Important: the session summary is orientation only. It is not evidence for durable memory.

Transcript:
{transcript}
""".strip()

    @staticmethod
    def _parse_candidates(raw: str, session_id: str) -> list[MemoryItem]:
        try:
            start = raw.index("[")
            end = raw.rindex("]") + 1
            data: Any = json.loads(raw[start:end])
        except (ValueError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []

        items: list[MemoryItem] = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            try:
                tags = list(entry.get("tags", []))
                evidence = str(entry.get("evidence", "")).strip()
                accepted_reason = str(entry.get("accepted_reason", "")).strip()
                if evidence:
                    tags.append(f"evidence:{evidence[:120]}")
                if accepted_reason:
                    tags.append(f"accepted_reason:{accepted_reason[:120]}")
                items.append(
                    MemoryItem(
                        type=MemoryType(entry["type"]),
                        content=str(entry["content"]).strip(),
                        source=session_id,
                        confidence=float(entry.get("confidence", 0.5)),
                        explicitness=Explicitness(entry.get("explicitness", Explicitness.INFERRED)),
                        verified=bool(entry.get("verified", False)),
                        expires_at=entry.get("expires_at"),
                        tags=tags,
                    )
                )
            except (KeyError, ValueError, TypeError):
                continue
        return items

    def _evaluate_candidate(self, item: MemoryItem) -> MemoryDecision:
        if not item.content:
            return MemoryDecision(item, False, "empty content")
        if item.confidence < 0.45:
            return MemoryDecision(item, False, "confidence below write threshold")
        if len(item.content) > 260:
            return MemoryDecision(item, False, "content too long")

        text = item.content.casefold()
        evidence = self._evidence_text(item)
        if self._contains_blocked_phrase(text):
            return MemoryDecision(item, False, "blocked poetic/inflated phrase")
        if item.type == MemoryType.REFLECTION:
            return MemoryDecision(item, False, "reflections belong in diary, not durable memory")
        if item.type == MemoryType.REFLECTION and item.explicitness != Explicitness.REFLECTIVE:
            item.explicitness = Explicitness.REFLECTIVE
        if item.explicitness == Explicitness.REFLECTIVE and item.type != MemoryType.REFLECTION:
            return MemoryDecision(item, False, "reflective explicitness cannot be stored as fact")
        if item.type in {MemoryType.PREFERENCE, MemoryType.PROJECT, MemoryType.EPISODE, MemoryType.TASK} and not evidence:
            return MemoryDecision(item, False, "missing user-message evidence")
        if evidence and self._looks_like_assistant_evidence(evidence):
            return MemoryDecision(item, False, "evidence appears to come from assistant/summary, not user")
        if item.type == MemoryType.PROFILE and self._looks_like_mirabel_profile(item):
            return MemoryDecision(item, False, "Mirabel self-description is not user profile memory")
        if item.type in {MemoryType.PROJECT, MemoryType.EPISODE} and self._looks_like_temporary_conclusion(item):
            return MemoryDecision(item, False, "temporary conclusion should stay in diary, not durable memory")
        if item.type == MemoryType.TASK and not self._has_user_commitment_evidence(item):
            return MemoryDecision(item, False, "task lacks explicit user confirmation")
        if item.type == MemoryType.TASK and not self._has_task_commitment_in_transcript(item):
            return MemoryDecision(item, False, "task evidence is not an explicit user-side commitment")
        if item.type in {MemoryType.TASK, MemoryType.PROJECT, MemoryType.EPISODE} and self._looks_like_assistant_plan(item):
            return MemoryDecision(item, False, "looks like assistant-generated plan or recommendation")
        if item.type == MemoryType.PROJECT and self._looks_transient_plan(item):
            return MemoryDecision(item, False, "project memory looks like transient planning detail")
        return MemoryDecision(item, True, self._accept_reason(item))

    @staticmethod
    def _contains_blocked_phrase(text: str) -> bool:
        blocked_phrases = (
            "deeply",
            "soul",
            "bond",
            "transformed",
            "everything changed",
            "profound",
        )
        return any(phrase in text for phrase in blocked_phrases)

    @staticmethod
    def _has_user_commitment_evidence(item: MemoryItem) -> bool:
        joined = " ".join(item.tags).casefold()
        return any(marker in joined for marker in USER_COMMITMENT_MARKERS)

    def _has_task_commitment_in_transcript(self, item: MemoryItem) -> bool:
        evidence = self._evidence_text(item)
        content_tokens = text_tokens(item.content)
        evidence_tokens = text_tokens(evidence)
        if not content_tokens:
            return False
        for line in self._current_user_lines:
            line_tokens = text_tokens(line)
            if not has_user_commitment(line):
                continue
            has_content_overlap = len(content_tokens & line_tokens) >= min(2, len(content_tokens))
            has_evidence_overlap = bool(evidence_tokens & line_tokens) if evidence_tokens else True
            if has_content_overlap and has_evidence_overlap:
                return True
        return False

    @staticmethod
    def _evidence_text(item: MemoryItem) -> str:
        for tag in item.tags:
            if tag.startswith("evidence:"):
                return tag.removeprefix("evidence:").strip().casefold()
        return ""

    @staticmethod
    def _looks_like_assistant_evidence(evidence: str) -> bool:
        return any(marker in evidence for marker in ASSISTANT_EVIDENCE_MARKERS)

    @staticmethod
    def _looks_like_mirabel_profile(item: MemoryItem) -> bool:
        joined = " ".join([item.content, " ".join(item.tags)]).casefold()
        return any(marker in joined for marker in MIRABEL_PROFILE_MARKERS)

    @staticmethod
    def _looks_like_temporary_conclusion(item: MemoryItem) -> bool:
        joined = " ".join([item.content, " ".join(item.tags)]).casefold()
        return any(marker in joined for marker in TEMPORARY_CONCLUSION_MARKERS) and not MemoryWriter._has_user_commitment_evidence(item)

    @staticmethod
    def _looks_like_assistant_plan(item: MemoryItem) -> bool:
        joined = " ".join([item.content, " ".join(item.tags)]).casefold()
        return any(pattern.search(joined) for pattern in ASSISTANT_PLAN_PATTERNS) and not MemoryWriter._has_user_commitment_evidence(item)

    @staticmethod
    def _looks_transient_plan(item: MemoryItem) -> bool:
        text = item.content.casefold()
        transient_terms = ("day ", "phase ", "step ", "next step", "todo", "roadmap", "план", "шаг")
        return any(term in text for term in transient_terms)

    @staticmethod
    def _accept_reason(item: MemoryItem) -> str:
        if item.type == MemoryType.PREFERENCE:
            return "accepted preference: stable or repeated user preference"
        if item.type == MemoryType.PROJECT:
            return "accepted project memory: stable project fact or constraint"
        if item.type == MemoryType.TASK:
            return "accepted task: explicit user-owned commitment"
        if item.type == MemoryType.REFLECTION:
            return "accepted reflection: marked reflective, not factual"
        return f"accepted {item.type.value}: passed conservative write filters"

    def _log_decisions(self) -> None:
        for decision in self.last_decisions:
            if decision.accepted:
                self.logger.debug("memory_write_candidate_accepted_with_evidence=True content=%s", decision.item.content[:120])
            else:
                self.logger.debug(
                    "memory_write_candidate_rejected_reason=%s content=%s",
                    decision.reason,
                    decision.item.content[:120],
                )
        self.logger.debug(
            "memory_write_decisions=%s",
            [
                {
                    "accepted": decision.accepted,
                    "reason": decision.reason,
                    "type": decision.item.type.value,
                    "confidence": decision.item.confidence,
                    "content": decision.item.content[:160],
                }
                for decision in self.last_decisions
            ],
        )

    @staticmethod
    def _extract_user_lines(transcript: str) -> list[str]:
        lines: list[str] = []
        for line in transcript.splitlines():
            if line.casefold().startswith("user:"):
                lines.append(line.split(":", 1)[1].strip())
        return lines
