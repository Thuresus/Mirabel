from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Callable
from uuid import uuid4

from app.config import Settings
from app.core.context_policy import ContextPolicyRouter
from app.core.groundedness import should_apply_runtime_groundedness, soften_runtime_reply, unsupported_suspicion_count
from app.core.mode_router import ModeRouter
from app.core.prompt_builder import PromptBuilder
from app.core.tone_router import detect_diary_tone_state, detect_tone_state
from app.memory.diary_store import DiaryStore
from app.memory.diary_writer import DiaryWriter
from app.memory.memory_reader import MemoryReader
from app.memory.memory_store import MemoryStore
from app.memory.memory_writer import MemoryWriter
from app.memory.schemas import ChatMessage
from app.models.llm_client import LLMClient
from app.models.summarizer import Summarizer
from app.storage.session_store import SessionStore


MAX_DIARY_SNIPPETS = 1
MIN_MESSAGES_FOR_SLOW_CLOSE = 4
MIN_USER_TEXT_CHARS_FOR_SLOW_CLOSE = 80
ENABLE_SUMMARY_ON_CLOSE = True
ENABLE_DIARY_ON_CLOSE = True
ENABLE_MEMORY_WRITE_ON_CLOSE = True
MAX_SUMMARY_TRANSCRIPT_CHARS = 3200
MAX_DIARY_TRANSCRIPT_CHARS = 2400
MAX_MEMORY_WRITE_TRANSCRIPT_CHARS = 2800

SIMPLE_STANDALONE_MESSAGES = {
    "привет",
    "здравствуй",
    "здравствуйте",
    "доброе утро",
    "добрый день",
    "добрый вечер",
    "ок",
    "okay",
    "ok",
    "спасибо",
    "спс",
    "понял",
    "поняла",
    "ясно",
    "хорошо",
    "как дела",
    "что ты умеешь",
    "кто ты",
}

MEMORY_TRIGGER_TERMS = {
    "mirabel",
    "мирабель",
    "проект",
    "roadmap",
    "роадмап",
    "план",
    "планы",
    "дальше",
    "следующий",
    "шаг",
    "шаги",
    "решили",
    "решение",
    "прошлый",
    "предыдущий",
    "раньше",
    "память",
    "memory",
    "дневник",
    "diary",
    "редактор",
    "storage",
    "prompt",
    "summary",
    "benchmark",
    "бенчмарк",
    "latency",
    "модель",
    "provider",
    "lm studio",
    "ollama",
    "qwen",
    "gigachat",
    "не уверен",
    "не уверена",
    "сомневаюсь",
    "что править",
    "куда двигаться",
}

DIARY_TRIGGER_TERMS = {
    "прошлый",
    "предыдущий",
    "раньше",
    "в прошлый раз",
    "как мы решили",
    "мы решили",
    "обсуждали",
    "говорили",
    "помнишь",
    "дневник",
    "diary",
    "не уверен",
    "не уверена",
    "сомневаюсь",
    "пока не решил",
    "пока не решила",
    "что править дальше",
    "куда двигаться",
    "что делать дальше",
}

SLOW_CLOSE_TRIGGER_TERMS = MEMORY_TRIGGER_TERMS | DIARY_TRIGGER_TERMS | {
    "решение",
    "решить",
    "выбрать",
    "выбор",
    "лучше",
    "стоит ли",
    "посоветуй",
    "предпочитаю",
    "нравится",
    "не нравится",
    "важно",
    "зафиксируй",
    "запомни",
    "refactor",
    "рефактор",
    "default",
    "по умолчанию",
}

SHORT_ONE_SHOT_QUESTION_STARTS = (
    "что такое ",
    "кто такой ",
    "кто такая ",
    "как называется ",
    "сколько ",
    "когда ",
)


class ChatEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.logger = logging.getLogger("mirabel")
        self.session_id = f"session_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}"
        self.history: list[ChatMessage] = []
        self.mode_router = ModeRouter()
        self.context_policy_router = ContextPolicyRouter()
        self.memory_store = MemoryStore(settings.memory_path)
        self.memory_reader = MemoryReader(self.memory_store, max_items=settings.max_memory_items)
        self.diary_store = DiaryStore(settings.diary_dir)
        self.session_store = SessionStore(settings.conversations_dir, settings.summaries_dir)
        self.llm = LLMClient(
            provider=settings.llm_provider,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout=settings.request_timeout,
            ollama_num_ctx=settings.ollama_num_ctx,
        )
        self.prompt_builder = PromptBuilder(settings.prompts_dir)
        self.summarizer = Summarizer(self.llm)
        self.memory_writer = MemoryWriter(self.llm, self.memory_store)
        self.diary_writer = DiaryWriter(self.llm, self.diary_store)

    def reply(self, user_message: str, on_chunk: Callable[[str], None] | None = None) -> str:
        turn_started = time.perf_counter()
        self.logger.debug("timing stage=turn_start session_id=%s input_chars=%s", self.session_id, len(user_message))
        stage_started = time.perf_counter()
        mode = self.mode_router.select_mode(user_message)
        mode_ms = self._elapsed_ms(stage_started)
        tone_route = detect_tone_state(user_message, mode)
        context_policy = self.context_policy_router.route(user_message, mode)
        self._log_context_policy(context_policy)
        if context_policy.intent == "memory_disclosure":
            return self._reply_with_memory_disclosure(user_message, mode, tone_route.state, tone_route.signals, turn_started, mode_ms)
        stage_started = time.perf_counter()
        memory_skipped = not context_policy.memory_enabled
        memory_route_reason = context_policy.reason if memory_skipped else f"context_policy:{context_policy.intent}"
        if memory_skipped:
            relevant_memory = []
            self.memory_reader.last_selected_sections = []
            self.memory_reader.last_injected_categories = {}
            self.memory_reader.last_budget = {}
            memory_context = self.memory_reader.format_for_prompt(relevant_memory)
        else:
            relevant_memory = self.memory_reader.retrieve(
                user_message,
                mode,
                sections=context_policy.memory_sections,
                max_items=context_policy.max_memory_items,
            )
            memory_context = self.memory_reader.format_for_prompt(relevant_memory)
        memory_ms = self._elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        diary_skipped = not context_policy.diary_enabled
        diary_route_reason = context_policy.reason if diary_skipped else f"context_policy:{context_policy.intent}"
        if diary_skipped:
            diary_entries = []
            diary_context = self.diary_store.format_for_prompt(diary_entries)
        else:
            diary_entries = self.diary_store.retrieve(user_message, limit=context_policy.max_diary_entries)
            diary_context = self.diary_store.format_for_prompt(diary_entries)
        if tone_route.state == "default" and diary_entries:
            diary_tone_route = detect_diary_tone_state(diary_entries)
            if diary_tone_route.state != "default":
                tone_route = diary_tone_route
                self.logger.debug("diary_tone_influence_applied=True")
            else:
                self.logger.debug("diary_tone_influence_applied=False")
        else:
            self.logger.debug("diary_tone_influence_applied=False")
        diary_ms = self._elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        history_limit = min(self.settings.max_history_messages, context_policy.history_limit_messages)
        recent_history = self.history[-history_limit:] if history_limit > 0 else []
        messages = self.prompt_builder.build(
            mode,
            memory_context,
            diary_context,
            recent_history,
            user_message,
            tone_state=tone_route.state,
            tone_signals=tone_route.signals,
            preferred_guard_level=context_policy.preferred_guard_level,
        )
        prompt_ms = self._elapsed_ms(stage_started)
        self._log_prompt_debug(
            mode,
            relevant_memory,
            diary_entries,
            messages,
            memory_skipped,
            memory_route_reason,
            diary_skipped,
            diary_route_reason,
            tone_route.state,
            tone_route.signals,
        )
        stage_started = time.perf_counter()
        self.logger.debug("timing stage=llm_request_start session_id=%s", self.session_id)
        streaming_requested = on_chunk is not None
        streaming_supported = self.llm.streaming_supported()
        streaming_enabled = streaming_requested and self.settings.real_streaming_enabled and streaming_supported
        groundedness_support_text = "\n".join(
            [
                "\n".join(f"{message.role}: {message.content}" for message in recent_history),
                memory_context,
                diary_context,
            ]
        )
        # Project/debug advice needs a post-generation groundedness pass. Keep that
        # path non-streaming so unsupported text is not visibly emitted before it
        # can be softened.
        requires_groundedness = (
            context_policy.groundedness_level in {"strict", "very_strict"}
            or should_apply_runtime_groundedness(user_message, mode)
        )
        if requires_groundedness:
            streaming_enabled = False
        streaming_mode = "real" if streaming_enabled else "disabled"
        self.logger.debug("streaming_requested=%s", streaming_requested)
        self.logger.debug("streaming_supported=%s", streaming_supported)
        self.logger.debug("streaming_enabled=%s", streaming_enabled)
        self.logger.debug("streaming_mode=%s", streaming_mode)
        self.logger.debug("callback_present=%s", on_chunk is not None)
        self.logger.debug("stream_path_selected=%s", streaming_enabled)
        stream_started = False
        forwarded_chunk_count = 0
        try:
            if streaming_enabled:
                def _on_stream_chunk(chunk: str) -> None:
                    nonlocal stream_started, forwarded_chunk_count
                    if chunk:
                        stream_started = True
                        forwarded_chunk_count += 1
                        if forwarded_chunk_count == 1:
                            self.logger.debug("first_chunk_received=True")
                        on_chunk(chunk)

                assistant_reply = self.llm.complete_stream(messages, _on_stream_chunk)
                self.logger.debug("streaming_fallback_used=False")
            else:
                self.logger.debug("fallback_non_streaming_used=True")
                assistant_reply = self.llm.complete(messages)
        except RuntimeError as exc:
            self.logger.debug("streaming_error_class=%s", exc.__class__.__name__)
            if streaming_enabled and not stream_started:
                self.logger.debug("streaming_fallback_used=True")
                self.logger.debug("fallback_non_streaming_used=True")
                assistant_reply = self.llm.complete(messages)
            elif streaming_enabled and stream_started:
                self.logger.debug("streaming_completed=False")
                raise RuntimeError(
                    "Streaming interrupted after partial output. Reply was not saved; please retry."
                ) from exc
            else:
                if "Context size has been exceeded" not in str(exc):
                    raise
                self.logger.debug("runtime_context_overflow_retry=True")
                messages = self.prompt_builder.build_runtime_fallback(recent_history, user_message)
                self._log_prompt_debug(
                    mode,
                    [],
                    [],
                    messages,
                    True,
                    "runtime_fallback_after_context_error",
                    True,
                    "runtime_fallback_after_context_error",
                    tone_route.state,
                    tone_route.signals,
                )
                assistant_reply = self.llm.complete(messages)
        else:
            if streaming_enabled:
                self.logger.debug("streaming_completed=True")
        if streaming_enabled:
            self.logger.debug("chunk_forwarded_to_ui_count=%s", forwarded_chunk_count)
        llm_ms = self._elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        grounded = soften_runtime_reply(
            assistant_reply,
            user_message=user_message,
            mode=mode,
            support_text=groundedness_support_text,
            force=requires_groundedness,
        )
        assistant_reply = grounded.text
        assistant_reply = self._remove_markdown_emphasis(assistant_reply)
        self.logger.debug("runtime_groundedness_pass_applied=%s", grounded.applied)
        self.logger.debug("runtime_groundedness_softened_count=%s", grounded.softened_count)
        self.logger.debug("runtime_groundedness_flag_types=%s", grounded.flag_types)
        self.history.append(ChatMessage(role="user", content=user_message))
        self.history.append(ChatMessage(role="assistant", content=assistant_reply))
        postprocess_ms = self._elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        path = self.session_store.save_conversation(self.session_id, self.history)
        save_ms = self._elapsed_ms(stage_started)
        self.logger.debug("saved_session_path=%s", path)
        total_ms = self._elapsed_ms(turn_started)
        self.logger.debug(
            "timing_summary turn session_id=%s mode=%s mode_ms=%.1f memory_ms=%.1f diary_ms=%.1f prompt_ms=%.1f llm_ms=%.1f postprocess_ms=%.1f save_ms=%.1f total_ms=%.1f prompt_chars=%s reply_chars=%s",
            self.session_id,
            mode,
            mode_ms,
            memory_ms,
            diary_ms,
            prompt_ms,
            llm_ms,
            postprocess_ms,
            save_ms,
            total_ms,
            sum(len(message.get("content", "")) for message in messages),
            len(assistant_reply),
        )
        return assistant_reply

    def _reply_with_memory_disclosure(
        self,
        user_message: str,
        mode: str,
        tone_state: str,
        tone_signals: list[str],
        turn_started: float,
        mode_ms: float,
    ) -> str:
        stage_started = time.perf_counter()
        memory_items = self.memory_store.load()
        diary_entries = self.diary_store.load_all()[:2]
        memory_ms = self._elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        assistant_reply = self._format_memory_disclosure(memory_items, diary_entries)
        assistant_reply = self._remove_markdown_emphasis(assistant_reply)
        prompt_ms = self._elapsed_ms(stage_started)
        self.history.append(ChatMessage(role="user", content=user_message))
        self.history.append(ChatMessage(role="assistant", content=assistant_reply))
        stage_started = time.perf_counter()
        path = self.session_store.save_conversation(self.session_id, self.history)
        save_ms = self._elapsed_ms(stage_started)
        total_ms = self._elapsed_ms(turn_started)
        self.logger.debug("memory_disclosure_path=True")
        self.logger.debug("memory_disclosure_durable_count=%s", len(memory_items))
        self.logger.debug("memory_disclosure_diary_count=%s", len(diary_entries))
        self.logger.debug("saved_session_path=%s", path)
        self.logger.debug("selected_mode=%s", mode)
        self.logger.debug("detected_tone_state=%s", tone_state)
        self.logger.debug("tone_signals=%s", tone_signals)
        self.logger.debug(
            "timing_summary turn session_id=%s mode=%s mode_ms=%.1f memory_ms=%.1f diary_ms=0.0 prompt_ms=%.1f llm_ms=0.0 postprocess_ms=0.0 save_ms=%.1f total_ms=%.1f prompt_chars=0 reply_chars=%s",
            self.session_id,
            mode,
            mode_ms,
            memory_ms,
            prompt_ms,
            save_ms,
            total_ms,
            len(assistant_reply),
        )
        return assistant_reply

    def _format_memory_disclosure(self, memory_items: list, diary_entries: list) -> str:
        lines: list[str] = []
        if memory_items:
            lines.append("В durable memory сейчас записано вот что:")
            grouped: dict[str, list] = {}
            for item in memory_items:
                grouped.setdefault(item.type.value, []).append(item)
            labels = {
                "profile": "профиль",
                "preference": "предпочтения",
                "project": "проект",
                "episode": "эпизоды",
                "reflection": "рефлексии",
                "task": "задачи",
            }
            for memory_type in ["profile", "preference", "project", "task", "episode", "reflection"]:
                items = grouped.get(memory_type, [])
                if not items:
                    continue
                lines.append(f"\n{labels.get(memory_type, memory_type)}:")
                for item in items[:8]:
                    confidence = f"{item.confidence:.2f}"
                    lines.append(f"- {item.content} (id={item.id}, confidence={confidence})")
        else:
            lines.append("В durable memory сейчас ничего не записано.")

        if self.history:
            recent_user = [message.content for message in self.history[-6:] if message.role == "user"]
            if recent_user:
                lines.append("\nТекущий чат отдельно от памяти: я вижу последние реплики этой сессии, например: " + "; ".join(recent_user[-2:]))
            else:
                lines.append("\nТекущий чат отдельно от памяти: в этой сессии пока нет пользовательских реплик.")
        else:
            lines.append("\nТекущий чат отдельно от памяти: текущая сессия почти пустая.")

        if diary_entries:
            lines.append("\nDiary отдельно от durable memory. Это мягкий контекст прошлых сессий, не факты:")
            for entry in diary_entries:
                summary = " ".join(entry.summary.split())
                if summary:
                    lines.append(f"- {summary[:220]}")
        else:
            lines.append("\nDiary: свежих записей для показа нет.")
        return "\n".join(lines)

    def close_session(self) -> None:
        if not self.history:
            return
        close_started = time.perf_counter()
        self.logger.debug("close_session_fast_tier_started session_id=%s message_count=%s", self.session_id, len(self.history))
        fast_tier_started = time.perf_counter()
        path = self.session_store.save_conversation(self.session_id, self.history)
        fast_tier_ms = self._elapsed_ms(fast_tier_started)
        self.logger.debug("close_session_fast_tier_saved_conversation_path=%s", path)
        self.logger.debug("timing stage=close_session_fast_tier elapsed_ms=%.1f", fast_tier_ms)
        slow_tier_enabled, slow_tier_skip_reason = self._should_run_slow_close()
        self.logger.debug("close_session_slow_tier_enabled=%s", slow_tier_enabled)
        self.logger.debug("slow_tier_skip_reason=%s", slow_tier_skip_reason)
        summary_enabled = slow_tier_enabled and ENABLE_SUMMARY_ON_CLOSE
        diary_enabled = slow_tier_enabled and ENABLE_DIARY_ON_CLOSE
        memory_write_enabled = slow_tier_enabled and ENABLE_MEMORY_WRITE_ON_CLOSE
        self.logger.debug("summary_enabled=%s", summary_enabled)
        self.logger.debug("diary_enabled=%s", diary_enabled)
        self.logger.debug("memory_write_enabled=%s", memory_write_enabled)

        if not slow_tier_enabled:
            total_ms = self._elapsed_ms(close_started)
            self.logger.debug(
                "timing_summary close_session session_id=%s summary_ms=0.0 summary_save_ms=0.0 diary_ms=0.0 memory_write_ms=0.0 total_ms=%.1f",
                self.session_id,
                total_ms,
            )
            self.logger.debug("close_session_finished session_id=%s", self.session_id)
            return

        self.logger.debug("close_session_started session_id=%s message_count=%s", self.session_id, len(self.history))
        summary_messages, summary_transcript, summary_budget = self._select_slow_close_messages(MAX_SUMMARY_TRANSCRIPT_CHARS)
        diary_messages, diary_transcript, diary_budget = self._select_slow_close_messages(MAX_DIARY_TRANSCRIPT_CHARS)
        memory_messages, memory_transcript, memory_budget = self._select_slow_close_messages(MAX_MEMORY_WRITE_TRANSCRIPT_CHARS)
        stage_started = time.perf_counter()
        if summary_enabled:
            try:
                self._log_slow_close_budget("summary", summary_budget, summary_transcript)
                summary = self.summarizer.summarize(summary_messages)
            except Exception as exc:
                self.logger.debug("summary_generation_failed=%s", exc)
                summary = self._fallback_summary()
        else:
            summary = self._fallback_summary()
        summary_suspicious = unsupported_suspicion_count(summary, summary_transcript)
        summary_minimal_fallback = False
        if summary_suspicious >= 1 or self._summary_has_unsupported_decision_shape(summary, summary_transcript):
            summary = self._fallback_summary()
            summary_minimal_fallback = True
        self.logger.debug("slow_close_groundedness_suspicious_count=%s", summary_suspicious)
        self.logger.debug("slow_close_minimal_fallback_used=%s", summary_minimal_fallback)
        summary_ms = self._elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        if summary_enabled:
            summary_path = self.session_store.save_summary(self.session_id, summary)
            self.logger.debug("saved_summary_path=%s", summary_path)
        summary_save_ms = self._elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        if diary_enabled:
            try:
                self._log_slow_close_budget("diary", diary_budget, diary_transcript)
                diary_entry = self.diary_writer.write(self.session_id, summary, diary_messages)
                self.logger.debug("saved_diary_entry=%s", diary_entry.to_dict())
            except Exception as exc:
                self.logger.debug("diary_write_failed=%s", exc)
        diary_ms = self._elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        if memory_write_enabled:
            try:
                self._log_slow_close_budget("memory_write", memory_budget, memory_transcript)
                accepted = self.memory_writer.extract_and_store(self.session_id, summary, memory_transcript)
            except Exception as exc:
                self.logger.debug("memory_write_failed=%s", exc)
                accepted = []
        else:
            accepted = []
        memory_write_ms = self._elapsed_ms(stage_started)
        self.logger.debug("stored_memory_count=%s", len(accepted))
        self.logger.debug(
            "accepted_memory_items=%s",
            [
                {
                    "id": item.id,
                    "type": item.type.value,
                    "confidence": item.confidence,
                    "content": item.content[:160],
                }
                for item in accepted
            ],
        )
        total_ms = self._elapsed_ms(close_started)
        self.logger.debug(
            "timing_summary close_session session_id=%s summary_ms=%.1f summary_save_ms=%.1f diary_ms=%.1f memory_write_ms=%.1f total_ms=%.1f",
            self.session_id,
            summary_ms,
            summary_save_ms,
            diary_ms,
            memory_write_ms,
            total_ms,
        )
        self.logger.debug("close_session_finished session_id=%s", self.session_id)

    def _should_run_slow_close(self) -> tuple[bool, str]:
        user_texts = [message.content for message in self.history if message.role == "user"]
        assistant_texts = [message.content for message in self.history if message.role == "assistant"]
        combined_user_text = " ".join(user_texts)
        normalized = self._normalize(combined_user_text)
        user_chars = len(combined_user_text.strip())
        message_count = len(self.history)

        if not user_texts:
            return False, "no_user_messages"
        if message_count < MIN_MESSAGES_FOR_SLOW_CLOSE and user_chars < MIN_USER_TEXT_CHARS_FOR_SLOW_CLOSE:
            if all(self._normalize(text) in SIMPLE_STANDALONE_MESSAGES for text in user_texts):
                return False, "trivial_short_session"
            if not self._has_any(normalized, SLOW_CLOSE_TRIGGER_TERMS):
                return False, "short_session_without_project_signal"
        if user_chars < MIN_USER_TEXT_CHARS_FOR_SLOW_CLOSE and not self._has_any(normalized, SLOW_CLOSE_TRIGGER_TERMS):
            return False, "low_information_session"
        if self._has_any(normalized, SLOW_CLOSE_TRIGGER_TERMS):
            return True, "slow_close_trigger_term"
        if len(user_texts) >= 2 and user_chars >= MIN_USER_TEXT_CHARS_FOR_SLOW_CLOSE:
            return True, "multi_turn_with_enough_user_text"
        if any(len(text.strip()) > 240 for text in assistant_texts):
            return True, "substantial_assistant_response"
        return False, "no_new_project_or_context_signal"

    def _fallback_summary(self) -> str:
        user_messages = [message.content for message in self.history if message.role == "user"]
        assistant_messages = [message.content for message in self.history if message.role == "assistant"]
        first_user = user_messages[0] if user_messages else "No user message."
        last_user = user_messages[-1] if user_messages else first_user
        return (
            "Fallback summary\n\n"
            f"- First user message: {first_user[:240]}\n"
            f"- Last user message: {last_user[:240]}\n"
            f"- Message count: {len(self.history)}\n"
            f"- Assistant replies: {len(assistant_messages)}\n"
        )

    @staticmethod
    def _summary_has_unsupported_decision_shape(summary: str, transcript: str) -> bool:
        lower = summary.casefold()
        transcript_lower = transcript.casefold()
        suspicious_sections = ("**decisions", "decisions:", "**follow-up", "follow-up tasks:")
        tool_terms = ("ollama", "llama", "mirabel.env", ".env", "model_path", "vs code")
        has_decision_section = any(section in lower for section in suspicious_sections)
        unsupported_tool = any(term in lower and term not in transcript_lower for term in tool_terms)
        user_lines = [
            line.split(":", 1)[1].strip()
            for line in transcript.splitlines()
            if line.casefold().startswith("user:")
        ]
        user_committed = any(ChatEngine._has_strict_user_decision_marker(line) for line in user_lines)
        return (has_decision_section and not user_committed) or (has_decision_section and unsupported_tool)

    @staticmethod
    def _remove_markdown_emphasis(text: str) -> str:
        text = re.sub(r"\*\*([^*\n][^*\n]*?)\*\*", r"\1", text)
        text = re.sub(r"(?<!\*)\*([^*\n][^*\n]*?)\*(?!\*)", r"\1", text)
        return text

    @staticmethod
    def _has_strict_user_decision_marker(text: str) -> bool:
        lower = text.casefold()
        markers = (
            "i will",
            "i'll",
            "i am going to",
            "let's",
            "we decided",
            "i decided",
            "\u044f \u0441\u0434\u0435\u043b\u0430\u044e",
            "\u044f \u043f\u0440\u043e\u0432\u0435\u0440\u044e",
            "\u044f \u0440\u0435\u0448\u0438\u043b",
            "\u044f \u0440\u0435\u0448\u0438\u043b\u0430",
            "\u043c\u044b \u0440\u0435\u0448\u0438\u043b\u0438",
            "\u0434\u0430\u0432\u0430\u0439",
        )
        return any(marker in lower for marker in markers)

    def _select_slow_close_messages(self, max_chars: int) -> tuple[list[ChatMessage], str, dict[str, object]]:
        original_transcript = "\n".join(f"{message.role}: {message.content}" for message in self.history)
        original_chars = len(original_transcript)
        if original_chars <= max_chars:
            return self.history[:], original_transcript, {
                "original_chars": original_chars,
                "budget_chars": max_chars,
                "selected_messages": len(self.history),
                "truncated": False,
            }

        selected_indices: list[int] = []
        used_chars = 0

        # Keep recent turns first, with user turns weighted higher by adding them before nearby assistant turns.
        for index in range(len(self.history) - 1, -1, -1):
            message = self.history[index]
            rendered = f"{message.role}: {message.content}"
            message_cost = len(rendered) + 1
            must_keep = (
                message.role == "user"
                or self._has_any(self._normalize(message.content), SLOW_CLOSE_TRIGGER_TERMS)
                or len(message.content.strip()) > 180
            )
            if must_keep and used_chars + message_cost <= max_chars:
                selected_indices.append(index)
                used_chars += message_cost

        for index in range(len(self.history) - 1, -1, -1):
            if index in selected_indices:
                continue
            message = self.history[index]
            rendered = f"{message.role}: {message.content}"
            message_cost = len(rendered) + 1
            if used_chars + message_cost > max_chars:
                continue
            selected_indices.append(index)
            used_chars += message_cost
            if used_chars >= max_chars:
                break

        selected_indices.sort()
        selected_messages = [self.history[index] for index in selected_indices]
        transcript = "\n".join(f"{message.role}: {message.content}" for message in selected_messages)
        return selected_messages, transcript, {
            "original_chars": original_chars,
            "budget_chars": max_chars,
            "selected_messages": len(selected_messages),
            "truncated": True,
        }

    def _log_slow_close_budget(self, stage: str, budget: dict[str, object], transcript: str) -> None:
        self.logger.debug("slow_close_transcript_original_chars=%s stage=%s", budget["original_chars"], stage)
        self.logger.debug("slow_close_transcript_budget_chars=%s stage=%s", budget["budget_chars"], stage)
        self.logger.debug("slow_close_transcript_selected_messages=%s stage=%s", budget["selected_messages"], stage)
        self.logger.debug("slow_close_truncated=%s stage=%s", budget["truncated"], stage)
        self.logger.debug("%s_prompt_chars=%s", stage, len(transcript))

    def _log_prompt_debug(
        self,
        mode: str,
        relevant_memory: list,
        diary_entries: list,
        messages: list[dict[str, str]],
        memory_skipped: bool,
        memory_route_reason: str,
        diary_skipped: bool,
        diary_route_reason: str,
        tone_state: str,
        tone_signals: list[str],
    ) -> None:
        prompt_chars = sum(len(message.get("content", "")) for message in messages)
        self.logger.debug("selected_mode=%s", mode)
        self.logger.debug("loaded_prompt_files=%s", self.prompt_builder.last_loaded_files)
        self.logger.debug("prompt_guard_level=%s", self.prompt_builder.last_guard_level)
        self.logger.debug("runtime_guard_level=%s", self.prompt_builder.last_guard_level)
        self.logger.debug("personality_core_chars=%s", self.prompt_builder.last_personality_core_chars)
        self.logger.debug("full_system_prompt_chars=%s", self.prompt_builder.last_full_system_prompt_chars)
        self.logger.debug("memory_context_chars=%s", self.prompt_builder.last_memory_context_chars)
        self.logger.debug("diary_context_chars=%s", self.prompt_builder.last_diary_context_chars)
        self.logger.debug("prompt_component_sizes=%s", self.prompt_builder.last_prompt_component_sizes)
        self.logger.debug("runtime_prompt_original_chars=%s", self.prompt_builder.last_runtime_original_chars)
        self.logger.debug("runtime_prompt_final_chars=%s", self.prompt_builder.last_runtime_final_chars)
        self.logger.debug("runtime_budget_applied=%s", self.prompt_builder.last_runtime_budget_applied)
        self.logger.debug("runtime_trimmed_components=%s", self.prompt_builder.last_runtime_trimmed_components)
        self.logger.debug("runtime_history_selected_messages=%s", self.prompt_builder.last_runtime_history_selected_messages)
        self.logger.debug("runtime_memory_kept=%s", self.prompt_builder.last_runtime_memory_kept)
        self.logger.debug("runtime_diary_kept=%s", self.prompt_builder.last_runtime_diary_kept)
        self.logger.debug("detected_tone_state=%s", tone_state)
        self.logger.debug("tone_signals=%s", tone_signals)
        self.logger.debug("tone_prompt_chars=%s", self.prompt_builder.last_tone_prompt_chars)
        self.logger.debug("memory_skipped=%s reason=%s", memory_skipped, memory_route_reason)
        self.logger.debug("selected_memory_sections=%s", self.memory_reader.last_selected_sections)
        self.logger.debug("memory_prompt_budget=%s", self.memory_reader.last_budget)
        self.logger.debug("injected_memory_categories=%s", self.memory_reader.last_injected_categories)
        self.logger.debug("diary_skipped=%s reason=%s", diary_skipped, diary_route_reason)
        self.logger.debug("diary_prompt_budget={'max_snippets': %s, 'priority': 'low'}", MAX_DIARY_SNIPPETS)
        self.logger.debug(
            "injected_diary_entries=%s",
            [
                {
                    "id": entry.id,
                    "session_id": entry.session_id,
                    "summary": entry.summary[:160],
                }
                for entry in diary_entries
            ],
        )
        self.logger.debug(
            "retrieved_memory_items=%s",
            [
                {
                    "id": item.id,
                    "type": item.type.value,
                    "confidence": item.confidence,
                    "content": item.content[:140],
                }
                for item in relevant_memory
            ],
        )
        self.logger.debug("final_prompt_size_chars=%s", prompt_chars)

    def _log_context_policy(self, context_policy) -> None:
        self.logger.debug("context_policy_intent=%s", context_policy.intent)
        self.logger.debug("context_policy_memory_enabled=%s", context_policy.memory_enabled)
        self.logger.debug("context_policy_memory_sections=%s", context_policy.memory_sections)
        self.logger.debug("context_policy_max_memory_items=%s", context_policy.max_memory_items)
        self.logger.debug("context_policy_diary_enabled=%s", context_policy.diary_enabled)
        self.logger.debug("context_policy_max_diary_entries=%s", context_policy.max_diary_entries)
        self.logger.debug("context_policy_history_limit_messages=%s", context_policy.history_limit_messages)
        self.logger.debug("context_policy_guard_level=%s", context_policy.preferred_guard_level)
        self.logger.debug("context_policy_groundedness_level=%s", context_policy.groundedness_level)
        self.logger.debug("context_policy_reason=%s", context_policy.reason)

    @classmethod
    def _should_skip_memory(cls, user_message: str, mode: str) -> tuple[bool, str]:
        text = cls._normalize(user_message)
        tokens = cls._tokens(text)
        if not text:
            return True, "empty_message"
        if text in SIMPLE_STANDALONE_MESSAGES:
            return True, "simple_standalone_message"
        if cls._has_any(text, MEMORY_TRIGGER_TERMS):
            return False, "memory_trigger_term"
        if mode in {"advice", "compare", "planner", "coder"}:
            return False, f"mode_requires_context:{mode}"
        if len(tokens) <= 2:
            return True, "very_short_no_context_signal"
        if text.endswith("?") and len(tokens) <= 5 and text.startswith(SHORT_ONE_SHOT_QUESTION_STARTS):
            return True, "short_one_shot_question"
        if len(tokens) <= 4 and not cls._has_context_pointer(tokens):
            return True, "short_message_no_context_signal"
        return False, "default_minimal_memory"

    @classmethod
    def _should_skip_diary(cls, user_message: str, mode: str) -> tuple[bool, str]:
        text = cls._normalize(user_message)
        tokens = cls._tokens(text)
        if cls._has_any(text, DIARY_TRIGGER_TERMS):
            return False, "continuity_or_reflection_signal"
        if mode == "planner" and cls._has_context_pointer(tokens):
            return False, "planner_with_context_pointer"
        return True, "no_diary_continuity_signal"

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.casefold().strip().split())

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[\wа-яА-ЯёЁ]{2,}", text, flags=re.UNICODE))

    @staticmethod
    def _has_any(text: str, markers: set[str]) -> bool:
        return any(marker in text for marker in markers)

    @staticmethod
    def _has_context_pointer(tokens: set[str]) -> bool:
        return bool(
            tokens
            & {
                "это",
                "этот",
                "эта",
                "эти",
                "так",
                "тогда",
                "теперь",
                "сейчас",
                "дальше",
                "потом",
                "решили",
                "обсуждали",
                "previous",
                "that",
                "this",
                "next",
            }
        )

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return (time.perf_counter() - started_at) * 1000
