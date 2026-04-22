from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.core.groundedness import unsupported_suspicion_count
from app.memory.diary_store import DiaryEntry, DiaryStore
from app.memory.schemas import ChatMessage
from app.models.llm_client import LLMClient


QUESTION_MARKERS = ("?", "что", "как", "почему", "зачем", "стоит ли", "можно ли", "what", "how", "why", "should")
CONSTRAINT_MARKERS = (
    "text-first",
    "локаль",
    "local",
    "без telegram",
    "telegram",
    "voice",
    "голос",
    "не добав",
    "out of scope",
    "не нужно",
    "пока не",
)
TAG_KEYWORDS = {
    "memory": ("memory", "память", "diary", "дневник"),
    "ui": ("ui", "интерфейс", "окно", "кноп", "desktop", "tkinter"),
    "prompt": ("prompt", "persona", "тон", "ответ", "стиль"),
    "ollama": ("ollama", "qwen", "model", "модель"),
    "project": ("mirabel", "проект", "core", "архитект"),
}

VALIDATION_TOKEN_RE = re.compile(r"[\w\u0430-\u044f\u0410-\u042f\u0451\u0401]{3,}", re.UNICODE)
UNSUPPORTED_EVENT_TERMS = {
    "meeting",
    "meetings",
    "presentation",
    "presentations",
    "call",
    "calls",
    "client",
    "report",
    "reports",
    "\u0432\u0441\u0442\u0440\u0435\u0447\u0430",
    "\u0432\u0441\u0442\u0440\u0435\u0447\u0438",
    "\u043a\u043b\u0438\u0435\u043d\u0442",
    "\u043a\u043b\u0438\u0435\u043d\u0442\u043e\u043c",
    "\u043f\u0440\u0435\u0437\u0435\u043d\u0442\u0430\u0446\u0438\u044f",
    "\u043f\u0440\u0435\u0437\u0435\u043d\u0442\u0430\u0446\u0438\u0438",
    "\u0437\u0432\u043e\u043d\u043e\u043a",
    "\u043e\u0442\u0447\u0435\u0442",
    "\u043e\u0442\u0447\u0435\u0442\u044b",
}
ASSISTANT_PLAN_MARKERS = {
    "assistant suggests",
    "mirabel suggests",
    "mirabel recommends",
    "should",
    "next step",
    "\u0441\u043b\u0435\u0434\u0443\u044e\u0449\u0438\u0439 \u0448\u0430\u0433",
    "\u0441\u043e\u0432\u0435\u0442",
    "\u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434",
    "\u043d\u0443\u0436\u043d\u043e",
}
UNSUPPORTED_TOOL_TERMS = {
    "ollama",
    "llama",
    "llama3",
    "qwen",
    "lm studio",
    "config",
    "\u043a\u043e\u043d\u0444\u0438\u0433",
    "\u043d\u0430\u0441\u0442\u0440\u043e\u0439",
}
CONFIRMATION_MARKERS = {
    "i decided",
    "we decided",
    "confirmed",
    "accepted",
    "\u044f \u0440\u0435\u0448\u0438\u043b",
    "\u044f \u0440\u0435\u0448\u0438\u043b\u0430",
    "\u043c\u044b \u0440\u0435\u0448\u0438\u043b\u0438",
    "\u043f\u043e\u0434\u0442\u0432\u0435\u0440\u0434",
    "\u0441\u043e\u0433\u043b\u0430\u0441",
    "\u0434\u0430\u0432\u0430\u0439",
}


class DiaryWriter:
    def __init__(self, llm: LLMClient, store: DiaryStore) -> None:
        self.llm = llm
        self.store = store
        self.logger = logging.getLogger("mirabel")

    def write(self, session_id: str, summary: str, messages: list[ChatMessage]) -> DiaryEntry:
        fallback = FallbackDiaryBuilder.build(session_id, summary, messages)
        fallback_path = self.store.save(fallback)
        self.logger.debug("saved_diary_fallback_path=%s", fallback_path)

        transcript = "\n".join(f"{message.role}: {message.content}" for message in messages)
        prompt = self._build_prompt(summary, transcript)
        try:
            raw = self.llm.complete(
                [
                    {"role": "system", "content": "You write compact, practical diary entries as JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )
            entry = self._parse_entry(raw, session_id)
        except Exception as exc:
            self.logger.debug("diary_generation_failed=%s", exc)
            return fallback
        entry = self._validate_entry(entry, fallback, messages, transcript)
        path = self.store.save(entry)
        self.logger.debug("saved_diary_entry_path=%s", path)
        return entry

    @staticmethod
    def _build_prompt(summary: str, transcript: str) -> str:
        return f"""
Create one concise diary entry for Mirabel.

This is NOT durable long-term memory.
It is session-level context for future sleep/consolidation.

Return JSON object only:
{{
  "summary": "1-3 concise sentences",
  "mattered": [],
  "user_cared_about": [],
  "constraints_reaffirmed": [],
  "changed": [],
  "unresolved": [],
  "tags": []
}}

Rules:
- Be practical, not poetic.
- Do not invent commitments.
- Ground every field only in the Transcript. Ignore plausible but unstated events.
- Do not invent meetings, presentations, calls, reports, clients, tasks, decisions, or user concerns.
- Do not turn assistant suggestions into facts.
- Keep user-confirmed facts separate from assistant suggestions.
- If evidence is weak, prefer empty arrays and a minimal summary.
- "changed" means something the user confirmed changed, not advice Mirabel gave.
- "constraints_reaffirmed" only includes constraints explicitly stated or accepted by the user in this transcript.
- "unresolved" only includes issues clearly raised by the user and not clearly resolved in the transcript.
- If a point is only Mirabel's suggestion, put it in "mattered" only when it shaped the session; do not phrase it as a decision.
- Capture what mattered, what changed, and what remains unresolved.
- Keep each list short: 0-4 items.

Session summary:
{summary}

Transcript:
{transcript}
""".strip()

    @staticmethod
    def _parse_entry(raw: str, session_id: str) -> DiaryEntry:
        try:
            start = raw.index("{")
            end = raw.rindex("}") + 1
            data: Any = json.loads(raw[start:end])
        except (ValueError, json.JSONDecodeError):
            return DiaryEntry(session_id=session_id, summary=raw[:500], tags=["parse_fallback"])
        if not isinstance(data, dict):
            return DiaryEntry(session_id=session_id, summary=raw[:500], tags=["parse_fallback"])
        return DiaryEntry(
            session_id=session_id,
            summary=str(data.get("summary") or "").strip()[:500],
            mattered=list(data.get("mattered", []))[:4],
            user_cared_about=list(data.get("user_cared_about", []))[:4],
            constraints_reaffirmed=list(data.get("constraints_reaffirmed", []))[:4],
            changed=list(data.get("changed", []))[:4],
            unresolved=list(data.get("unresolved", []))[:4],
            tags=list(data.get("tags", []))[:8],
        )

    def _validate_entry(
        self,
        entry: DiaryEntry,
        fallback: DiaryEntry,
        messages: list[ChatMessage],
        transcript: str,
    ) -> DiaryEntry:
        self.logger.debug("diary_validation_started")
        transcript_text = transcript.casefold()
        user_text = "\n".join(message.content for message in messages if message.role == "user").casefold()
        transcript_tokens = self._tokens(transcript_text)
        user_tokens = self._tokens(user_text)

        dropped_fields: dict[str, int] = {}
        suspicious_count = 0

        summary_suspicious = self._is_suspicious_text(entry.summary, transcript_text, transcript_tokens)
        summary_suspicious = summary_suspicious or unsupported_suspicion_count(entry.summary, transcript) > 0
        if summary_suspicious:
            suspicious_count += 1
            entry.summary = fallback.summary
            dropped_fields["summary"] = 1

        for field_name in (
            "mattered",
            "user_cared_about",
            "constraints_reaffirmed",
            "changed",
            "unresolved",
        ):
            values = list(getattr(entry, field_name))
            kept: list[str] = []
            dropped = 0
            for value in values:
                text = str(value).strip()
                if not text:
                    dropped += 1
                    continue
                if self._is_suspicious_text(text, transcript_text, transcript_tokens):
                    dropped += 1
                    continue
                if unsupported_suspicion_count(text, transcript) > 0:
                    dropped += 1
                    continue
                if field_name in {"constraints_reaffirmed", "changed"} and not self._has_user_confirmation(
                    text,
                    user_text,
                    user_tokens,
                ):
                    dropped += 1
                    continue
                if field_name == "unresolved" and not self._has_user_support(text, user_tokens):
                    dropped += 1
                    continue
                kept.append(text[:180])
            setattr(entry, field_name, kept[:4])
            if dropped:
                dropped_fields[field_name] = dropped
                suspicious_count += dropped

        entry.tags = [
            tag
            for tag in (str(tag).strip() for tag in entry.tags)
            if tag and self._tag_is_supported(tag, transcript_tokens)
        ][:8]

        rich_fields_count = sum(
            len(getattr(entry, field_name))
            for field_name in (
                "mattered",
                "user_cared_about",
                "constraints_reaffirmed",
                "changed",
                "unresolved",
            )
        )
        minimized = False
        if suspicious_count >= 2 and rich_fields_count <= 1:
            entry = DiaryEntry(
                session_id=entry.session_id,
                summary=fallback.summary,
                mattered=fallback.mattered[:1] if not self._is_suspicious_text(" ".join(fallback.mattered), transcript_text, transcript_tokens) else [],
                constraints_reaffirmed=[],
                changed=[],
                unresolved=[],
                tags=["validated_minimal"],
            )
            minimized = True

        self.logger.debug("diary_validation_dropped_fields=%s", dropped_fields)
        self.logger.debug("diary_validation_suspicious_count=%s", suspicious_count)
        self.logger.debug("diary_saved_minimized=%s", minimized)
        return entry

    @classmethod
    def _is_suspicious_text(cls, text: str, transcript_text: str, transcript_tokens: set[str]) -> bool:
        lower = text.casefold()
        tokens = cls._tokens(lower)
        if not text.strip():
            return True
        if any(term in lower and term not in transcript_text for term in UNSUPPORTED_EVENT_TERMS):
            return True
        if any(term in lower and term not in transcript_text for term in UNSUPPORTED_TOOL_TERMS):
            return True
        if lower.strip().rstrip(":") in {"summary", "decisions", "follow-up tasks", "open questions"}:
            return True
        if cls._has_any(lower, ASSISTANT_PLAN_MARKERS) and not cls._has_token_overlap(tokens, transcript_tokens):
            return True
        if len(tokens) >= 5 and len(tokens & transcript_tokens) < 2:
            return True
        return False

    @classmethod
    def _has_user_confirmation(cls, text: str, user_text: str, user_tokens: set[str]) -> bool:
        lower = text.casefold()
        tokens = cls._tokens(lower)
        if not cls._has_user_support(text, user_tokens):
            return False
        return cls._has_any(user_text, CONFIRMATION_MARKERS) or cls._has_any(lower, CONFIRMATION_MARKERS)

    @classmethod
    def _has_user_support(cls, text: str, user_tokens: set[str]) -> bool:
        tokens = cls._tokens(text)
        if not tokens:
            return False
        return len(tokens & user_tokens) >= min(2, len(tokens))

    @classmethod
    def _tag_is_supported(cls, tag: str, transcript_tokens: set[str]) -> bool:
        tag_tokens = cls._tokens(tag)
        return not tag_tokens or bool(tag_tokens & transcript_tokens)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {token.casefold() for token in VALIDATION_TOKEN_RE.findall(text)}

    @staticmethod
    def _has_token_overlap(tokens: set[str], source_tokens: set[str]) -> bool:
        return bool(tokens & source_tokens)

    @staticmethod
    def _has_any(text: str, markers: set[str]) -> bool:
        return any(marker in text for marker in markers)


class FallbackDiaryBuilder:
    @classmethod
    def build(cls, session_id: str, summary: str, messages: list[ChatMessage]) -> DiaryEntry:
        user_messages = [
            message.content.strip()
            for message in messages
            if message.role == "user" and cls._is_meaningful_user_message(message.content)
        ]
        assistant_messages = [
            message.content.strip() for message in messages if message.role == "assistant" and message.content.strip()
        ]
        latest_user = user_messages[-1] if user_messages else ""
        earlier_user = user_messages[-2] if len(user_messages) > 1 else ""
        context = "\n".join([earlier_user, latest_user]).strip()

        summary_text = cls._summary(summary, latest_user, context)
        mattered = cls._mattered(context, latest_user)
        unresolved = cls._unresolved(user_messages, assistant_messages)
        constraints = cls._constraints(context)
        tags = cls._tags(context, summary)

        return DiaryEntry(
            session_id=session_id,
            summary=summary_text,
            mattered=mattered,
            constraints_reaffirmed=constraints,
            unresolved=unresolved,
            tags=tags,
        )

    @staticmethod
    def _summary(summary: str, latest_user: str, context: str) -> str:
        if summary and not summary.lower().startswith("fallback diary entry"):
            first_line = next((line.strip("- * ") for line in summary.splitlines() if line.strip()), "")
            lower_line = first_line.casefold().strip().rstrip(":")
            context_lower = context.casefold()
            unsupported_tool = any(term in lower_line and term not in context_lower for term in UNSUPPORTED_TOOL_TERMS)
            heading_only = lower_line in {"summary", "decisions", "follow-up tasks", "open questions"}
            if first_line and not unsupported_tool and not heading_only:
                return FallbackDiaryBuilder._clean_sentence(first_line, 220)
        if latest_user:
            topic = FallbackDiaryBuilder._clean_sentence(latest_user, 180)
            return f"Session focused on: {topic}"
        if context:
            return f"Session focused on: {FallbackDiaryBuilder._clean_sentence(context, 180)}"
        return "Session had no clear user focus."

    @staticmethod
    def _mattered(context: str, latest_user: str) -> list[str]:
        source = latest_user or context
        if not source:
            return []
        cleaned = FallbackDiaryBuilder._clean_sentence(source, 180)
        if cleaned.lower().startswith(("please ", "сделай ", "добавь ")):
            return [cleaned]
        return [f"User focus: {cleaned}"]

    @staticmethod
    def _unresolved(user_messages: list[str], assistant_messages: list[str]) -> list[str]:
        if not user_messages:
            return []
        latest = user_messages[-1].strip()
        lower = latest.casefold()
        has_question = "?" in latest or any(marker in lower for marker in QUESTION_MARKERS)
        assistant_replied = bool(assistant_messages)
        if has_question and not assistant_replied:
            return [FallbackDiaryBuilder._clean_sentence(latest, 180)]
        if any(marker in lower for marker in ("проверь", "нужно", "please inspect", "fix", "почини")):
            return [f"Verify whether this was fully resolved: {FallbackDiaryBuilder._clean_sentence(latest, 150)}"]
        return []

    @staticmethod
    def _constraints(context: str) -> list[str]:
        lower = context.casefold()
        constraints: list[str] = []
        if "text-first" in lower or "текст" in lower:
            constraints.append("Project remains text-first.")
        if "telegram" in lower and any(marker in lower for marker in ("не", "без", "out of scope", "do not")):
            constraints.append("Telegram remains out of current scope.")
        if ("voice" in lower or "голос" in lower) and any(marker in lower for marker in ("не", "без", "out of scope", "do not")):
            constraints.append("Voice remains out of current scope.")
        if "local" in lower or "локаль" in lower:
            constraints.append("Project remains local-first.")
        return constraints[:4]

    @staticmethod
    def _tags(context: str, summary: str) -> list[str]:
        text = f"{context}\n{summary}".casefold()
        tags = [tag for tag, keywords in TAG_KEYWORDS.items() if any(keyword in text for keyword in keywords)]
        if not tags:
            tags = ["session"]
        if "fallback" not in tags:
            tags.append("fallback")
        return tags[:3]

    @staticmethod
    def _clean_sentence(text: str, limit: int) -> str:
        compact = re.sub(r"\s+", " ", text).strip()
        compact = compact.strip("-* ")
        if len(compact) <= limit:
            return compact
        return compact[: max(0, limit - 3)].rstrip() + "..."

    @staticmethod
    def _is_meaningful_user_message(text: str) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return False
        if cleaned in {"/exit", "/quit", "/demo"}:
            return False
        return True
