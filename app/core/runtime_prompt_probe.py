from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.core.chat_engine import ChatEngine
from app.core.mode_router import ModeRouter
from app.core.prompt_builder import PromptBuilder
from app.memory.diary_store import DiaryEntry, DiaryStore
from app.memory.memory_reader import MemoryReader
from app.memory.memory_store import MemoryStore
from app.memory.schemas import ChatMessage
from app.models.llm_client import LLMClient
from app.utils.text_encoding import repair_mojibake_if_needed


MOJIBAKE_RE = re.compile(r"(Р.|Г.|в.|п»ї|�)")
STATUS_RE = re.compile(r"Status:\s*(\d+)")


@dataclass(frozen=True)
class RuntimeProbeCase:
    name: str
    category: str
    user_message: str
    history: list[ChatMessage]


@dataclass(frozen=True)
class RuntimeProbeResult:
    name: str
    category: str
    input_text: str
    language: str
    selected_mode: str
    memory_skipped: bool
    memory_skip_reason: str
    diary_skipped: bool
    diary_skip_reason: str
    selected_memory_sections: list[str]
    prompt_guard_level_before_budgeting: str
    system_prompt_chars_before_budgeting: int
    system_prompt_chars_after_budgeting: int
    runtime_prompt_original_chars: int
    runtime_prompt_final_chars: int
    runtime_budget_applied: bool
    runtime_trimmed_components: dict[str, object]
    final_runtime_guard_level: str
    full_to_short_degraded: bool
    short_to_fallback_degraded: bool
    history_selected_messages: int
    memory_kept_count: int
    diary_kept_count: int
    fallback_system_prompt_used: bool
    overflow_retry_used: bool
    first_request_http_status_before_retry: int | None
    first_request_failure_text_before_retry: str | None
    first_request_error_class_before_retry: str | None
    first_request_elapsed_ms: float
    first_request_system_prompt_chars: int
    first_request_history_chars: int
    first_request_memory_chars: int
    first_request_diary_chars: int
    first_request_user_chars: int
    first_request_total_message_count: int
    first_request_used_fallback_system_prompt: bool
    retry_request_http_status: int | None
    retry_request_system_prompt_chars: int
    retry_request_total_message_count: int
    final_message_role_breakdown: dict[str, int]
    http_status: int | None
    success: bool
    response_chars: int
    failure_text: str | None
    error_class: str | None
    elapsed_ms: float


@dataclass(frozen=True)
class RuntimeProbeRunResult:
    report: dict
    output_path: Path


class RuntimePromptProbeService:
    def __init__(
        self,
        llm: LLMClient,
        prompt_builder: PromptBuilder,
        mode_router: ModeRouter,
        memory_reader: MemoryReader,
        diary_store: DiaryStore,
        reports_dir: Path,
    ) -> None:
        self.llm = llm
        self.prompt_builder = prompt_builder
        self.mode_router = mode_router
        self.memory_reader = memory_reader
        self.diary_store = diary_store
        self.reports_dir = reports_dir
        self.logger = logging.getLogger("mirabel")

    def run(self) -> RuntimeProbeRunResult:
        started = time.perf_counter()
        cases = self._build_cases()
        self.logger.debug("runtime_probe_started case_count=%s", len(cases))
        results = [self._run_case(case) for case in cases]
        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema": "mirabel_runtime_prompt_probe_v1",
            "provider": self.llm.provider,
            "model": self.llm.model,
            "base_url": self.llm.base_url,
            "summary": self._build_summary(results),
            "comparisons": self._build_comparisons(results),
            "cases": [asdict(result) for result in results],
        }
        output_path = self.reports_dir / f"runtime_prompt_probe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        self.logger.debug("runtime_probe_output_path=%s", output_path)
        self.logger.debug("timing stage=runtime_prompt_probe elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)
        return RuntimeProbeRunResult(report=report, output_path=output_path)

    def _run_case(self, case: RuntimeProbeCase) -> RuntimeProbeResult:
        self.logger.debug("runtime_probe_case=%s", case.name)
        started = time.perf_counter()
        user_message = repair_mojibake_if_needed(case.user_message)
        mode = self.mode_router.select_mode(user_message)
        self.logger.debug("runtime_probe_selected_mode=%s", mode)

        memory_skipped, memory_reason = ChatEngine._should_skip_memory(user_message, mode)
        self.logger.debug("runtime_probe_memory_skipped=%s reason=%s", memory_skipped, memory_reason)
        if memory_skipped:
            relevant_memory = []
            self.memory_reader.last_selected_sections = []
            self.memory_reader.last_injected_categories = {}
            self.memory_reader.last_budget = {}
            memory_context = self.memory_reader.format_for_prompt(relevant_memory)
        else:
            relevant_memory = self.memory_reader.retrieve(user_message, mode)
            memory_context = self.memory_reader.format_for_prompt(relevant_memory)

        diary_skipped, diary_reason = ChatEngine._should_skip_diary(user_message, mode)
        self.logger.debug("runtime_probe_diary_skipped=%s reason=%s", diary_skipped, diary_reason)
        if diary_skipped:
            diary_entries: list[DiaryEntry] = []
            diary_context = self.diary_store.format_for_prompt(diary_entries)
        else:
            diary_entries = self.diary_store.retrieve(user_message, limit=1)
            diary_context = self.diary_store.format_for_prompt(diary_entries)

        pre_budget_system_prompt = self.prompt_builder._load_system_prompt(mode, memory_context, diary_context, user_message)
        system_prompt_chars_before_budgeting = len(pre_budget_system_prompt)
        messages = self.prompt_builder.build(mode, memory_context, diary_context, case.history, user_message)
        guard_before = self.prompt_builder.last_guard_level
        self.logger.debug("runtime_probe_guard_before=%s", guard_before)
        overflow_retry_used = False
        response_chars = 0
        failure_text: str | None = None
        error_class: str | None = None
        status: int | None = None
        success = False
        first_request_http_status_before_retry: int | None = None
        first_request_failure_text_before_retry: str | None = None
        first_request_error_class_before_retry: str | None = None
        first_request_elapsed_ms = 0.0
        retry_request_http_status: int | None = None
        retry_request_system_prompt_chars = 0
        retry_request_total_message_count = 0

        first_request_system_prompt_chars = len(messages[0]["content"]) if messages else 0
        first_request_history_chars = sum(len(message.get("content", "")) for message in messages[1:-1])
        first_request_memory_chars = 0 if memory_context == "No relevant stored memory." else len(memory_context)
        first_request_diary_chars = 0 if diary_context == "No relevant diary context." else len(diary_context)
        first_request_user_chars = len(user_message)
        first_request_total_message_count = len(messages)
        first_request_used_fallback_system_prompt = bool(
            self.prompt_builder.last_runtime_trimmed_components.get("minimal_fallback_used")
        )

        try:
            request_started = time.perf_counter()
            reply = self.llm.complete(messages)
            first_request_elapsed_ms = (time.perf_counter() - request_started) * 1000
            response_chars = len(reply)
            status = 200
            success = True
        except RuntimeError as exc:
            first_request_elapsed_ms = (time.perf_counter() - request_started) * 1000
            failure_text = repair_mojibake_if_needed(str(exc))
            status = self._extract_status(failure_text)
            first_request_http_status_before_retry = status
            first_request_failure_text_before_retry = failure_text
            first_request_error_class_before_retry = self._classify_failure(
                failure_text,
                self.prompt_builder.last_runtime_final_chars,
                any(ord(char) > 127 for char in user_message),
                False,
            )
            if "Context size has been exceeded" in failure_text:
                overflow_retry_used = True
                self.logger.debug("runtime_probe_overflow_retry=True")
                messages = self.prompt_builder.build_runtime_fallback(case.history, user_message)
                retry_request_system_prompt_chars = len(messages[0]["content"]) if messages else 0
                retry_request_total_message_count = len(messages)
                try:
                    retry_started = time.perf_counter()
                    reply = self.llm.complete(messages)
                    _ = (time.perf_counter() - retry_started) * 1000
                    response_chars = len(reply)
                    status = 200
                    retry_request_http_status = 200
                    success = True
                    failure_text = None
                except RuntimeError as retry_exc:
                    failure_text = repair_mojibake_if_needed(str(retry_exc))
                    status = self._extract_status(failure_text)
                    retry_request_http_status = status
            if not success and failure_text:
                error_class = self._classify_failure(
                    failure_text,
                    self.prompt_builder.last_runtime_final_chars,
                    any(ord(char) > 127 for char in user_message),
                    overflow_retry_used,
                )
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.logger.debug("runtime_probe_original_chars=%s", self.prompt_builder.last_runtime_original_chars)
        self.logger.debug("runtime_probe_final_chars=%s", self.prompt_builder.last_runtime_final_chars)
        self.logger.debug("runtime_probe_budget_applied=%s", self.prompt_builder.last_runtime_budget_applied)
        self.logger.debug("runtime_probe_trimmed_components=%s", self.prompt_builder.last_runtime_trimmed_components)
        self.logger.debug(
            "runtime_probe_used_fallback=%s",
            bool(self.prompt_builder.last_runtime_trimmed_components.get("minimal_fallback_used")),
        )
        self.logger.debug("runtime_probe_status=%s", status)
        self.logger.debug("runtime_probe_error_class=%s", error_class)

        return RuntimeProbeResult(
            name=case.name,
            category=case.category,
            input_text=user_message,
            language="russian" if any("а" <= ch.casefold() <= "я" or ch in "ёЁ" for ch in user_message) else "english",
            selected_mode=mode,
            memory_skipped=memory_skipped,
            memory_skip_reason=memory_reason,
            diary_skipped=diary_skipped,
            diary_skip_reason=diary_reason,
            selected_memory_sections=list(self.memory_reader.last_selected_sections),
            prompt_guard_level_before_budgeting=guard_before,
            system_prompt_chars_before_budgeting=system_prompt_chars_before_budgeting,
            system_prompt_chars_after_budgeting=len(messages[0]["content"]) if messages else 0,
            runtime_prompt_original_chars=self.prompt_builder.last_runtime_original_chars,
            runtime_prompt_final_chars=self.prompt_builder.last_runtime_final_chars,
            runtime_budget_applied=self.prompt_builder.last_runtime_budget_applied,
            runtime_trimmed_components=dict(self.prompt_builder.last_runtime_trimmed_components),
            final_runtime_guard_level=self.prompt_builder.last_guard_level,
            full_to_short_degraded=guard_before == "full" and self.prompt_builder.last_guard_level == "short",
            short_to_fallback_degraded=guard_before in {"short", "simple"} and self.prompt_builder.last_guard_level == "fallback",
            history_selected_messages=self.prompt_builder.last_runtime_history_selected_messages,
            memory_kept_count=self.prompt_builder.last_runtime_memory_kept,
            diary_kept_count=self.prompt_builder.last_runtime_diary_kept,
            fallback_system_prompt_used=bool(self.prompt_builder.last_runtime_trimmed_components.get("minimal_fallback_used")),
            overflow_retry_used=overflow_retry_used,
            first_request_http_status_before_retry=first_request_http_status_before_retry,
            first_request_failure_text_before_retry=first_request_failure_text_before_retry,
            first_request_error_class_before_retry=first_request_error_class_before_retry,
            first_request_elapsed_ms=first_request_elapsed_ms,
            first_request_system_prompt_chars=first_request_system_prompt_chars,
            first_request_history_chars=first_request_history_chars,
            first_request_memory_chars=first_request_memory_chars,
            first_request_diary_chars=first_request_diary_chars,
            first_request_user_chars=first_request_user_chars,
            first_request_total_message_count=first_request_total_message_count,
            first_request_used_fallback_system_prompt=first_request_used_fallback_system_prompt,
            retry_request_http_status=retry_request_http_status,
            retry_request_system_prompt_chars=retry_request_system_prompt_chars,
            retry_request_total_message_count=retry_request_total_message_count,
            final_message_role_breakdown=self._role_breakdown(messages),
            http_status=status,
            success=success,
            response_chars=response_chars,
            failure_text=failure_text,
            error_class=error_class,
            elapsed_ms=elapsed_ms,
        )

    @staticmethod
    def _role_breakdown(messages: list[dict[str, str]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for message in messages:
            role = message.get("role", "unknown")
            counts[role] = counts.get(role, 0) + 1
        return counts

    @staticmethod
    def _extract_status(failure_text: str) -> int | None:
        match = STATUS_RE.search(failure_text)
        if not match:
            return None
        try:
            return int(match.group(1))
        except ValueError:
            return None

    @staticmethod
    def _classify_failure(
        failure_text: str,
        final_prompt_chars: int,
        has_non_ascii: bool,
        overflow_retry_used: bool,
    ) -> str:
        lower = failure_text.casefold()
        if "context size has been exceeded" in lower:
            if overflow_retry_used and final_prompt_chars <= 600:
                return "likely_runtime_prompt_shape_issue"
            return "likely_context_overflow"
        if "timed out" in lower or "socket timeout" in lower or "network error" in lower or "os/network error" in lower:
            return "likely_backend_instability"
        if has_non_ascii and MOJIBAKE_RE.search(failure_text):
            return "likely_encoding_boundary_issue"
        return "likely_unknown_provider_error"

    @staticmethod
    def _build_cases() -> list[RuntimeProbeCase]:
        return [
            RuntimeProbeCase("greeting_ru", "greeting", "Привет", []),
            RuntimeProbeCase("factual_ru", "factual", "Что такое JSON?", []),
            RuntimeProbeCase("project_debug_ru", "project_debug", "Стоит ли сейчас делать редактор памяти?", []),
            RuntimeProbeCase(
                "memory_related_ru",
                "memory_related",
                "У меня ощущение, что память начинает повторять собственные советы Mirabel. Что проверить первым?",
                [],
            ),
            RuntimeProbeCase("continuity_ru", "continuity", "Как мы решили в прошлый раз?", []),
            RuntimeProbeCase("factual_en", "factual", "What is JSON?", []),
            RuntimeProbeCase("bom_like_ru", "cli_boundary", "\ufeffПривет", []),
        ]

    @staticmethod
    def _build_summary(results: list[RuntimeProbeResult]) -> dict[str, object]:
        success_count = sum(1 for result in results if result.success)
        failure_count = len(results) - success_count
        failures_by_class: dict[str, int] = {}
        budget_applied_count = sum(1 for result in results if result.runtime_budget_applied)
        guard_degraded_count = sum(
            1
            for result in results
            if result.prompt_guard_level_before_budgeting != result.final_runtime_guard_level
        )
        fallback_used_count = sum(1 for result in results if result.fallback_system_prompt_used)
        overflow_retry_count = sum(1 for result in results if result.overflow_retry_used)
        for result in results:
            if result.error_class:
                failures_by_class[result.error_class] = failures_by_class.get(result.error_class, 0) + 1
        return {
            "case_count": len(results),
            "success_count": success_count,
            "failure_count": failure_count,
            "failures_by_class": failures_by_class,
            "average_original_prompt_chars": round(sum(r.runtime_prompt_original_chars for r in results) / len(results), 1),
            "average_final_prompt_chars": round(sum(r.runtime_prompt_final_chars for r in results) / len(results), 1),
            "budget_applied_count": budget_applied_count,
            "guard_degraded_count": guard_degraded_count,
            "fallback_used_count": fallback_used_count,
            "overflow_retry_count": overflow_retry_count,
        }

    @staticmethod
    def _build_comparisons(results: list[RuntimeProbeResult]) -> dict[str, object]:
        def summarize(items: list[RuntimeProbeResult]) -> dict[str, object]:
            if not items:
                return {"count": 0, "success_count": 0, "failure_count": 0}
            return {
                "count": len(items),
                "success_count": sum(1 for item in items if item.success),
                "failure_count": sum(1 for item in items if not item.success),
                "average_final_prompt_chars": round(sum(item.runtime_prompt_final_chars for item in items) / len(items), 1),
            }

        by_category: dict[str, list[RuntimeProbeResult]] = {}
        by_language: dict[str, list[RuntimeProbeResult]] = {"english": [], "russian": []}
        by_guard: dict[str, list[RuntimeProbeResult]] = {"simple": [], "short": [], "full": [], "fallback": []}
        by_memory_path: dict[str, list[RuntimeProbeResult]] = {"memory_or_diary": [], "no_memory_no_diary": []}
        for result in results:
            by_category.setdefault(result.category, []).append(result)
            by_language[result.language].append(result)
            by_guard.setdefault(result.prompt_guard_level_before_budgeting, []).append(result)
            key = "memory_or_diary" if (not result.memory_skipped or not result.diary_skipped) else "no_memory_no_diary"
            by_memory_path[key].append(result)
        return {
            "by_category": {key: summarize(value) for key, value in by_category.items()},
            "by_language": {key: summarize(value) for key, value in by_language.items()},
            "by_guard_before_budgeting": {key: summarize(value) for key, value in by_guard.items()},
            "by_memory_diary_path": {key: summarize(value) for key, value in by_memory_path.items()},
            "simple_turn_focus": {
                result.name: {
                    "original_chars": result.runtime_prompt_original_chars,
                    "final_chars": result.runtime_prompt_final_chars,
                    "guard_before": result.prompt_guard_level_before_budgeting,
                    "final_guard": result.final_runtime_guard_level,
                    "system_chars_before_budgeting": result.system_prompt_chars_before_budgeting,
                    "system_chars_after_budgeting": result.system_prompt_chars_after_budgeting,
                    "first_request_system_prompt_chars": result.first_request_system_prompt_chars,
                    "history_chars": result.first_request_history_chars,
                    "memory_chars": result.first_request_memory_chars,
                    "diary_chars": result.first_request_diary_chars,
                    "first_request_status": result.first_request_http_status_before_retry or result.http_status,
                    "retry_used": result.overflow_retry_used,
                }
                for result in results
                if result.name in {"greeting_ru", "bom_like_ru", "factual_ru", "factual_en"}
            },
        }


def print_runtime_probe(report: dict, output_path: Path) -> None:
    print("Runtime prompt probe complete.")
    print(f"Provider: {report['provider']}")
    print(f"Model: {report['model']}")
    print(f"Base URL: {report['base_url']}")
    summary = report["summary"]
    print(f"Cases: {summary['case_count']}")
    print(f"Success: {summary['success_count']}")
    print(f"Failures: {summary['failure_count']}")
    print(f"Failures by class: {summary['failures_by_class']}")
    print(f"Average original prompt chars: {summary['average_original_prompt_chars']}")
    print(f"Average final prompt chars: {summary['average_final_prompt_chars']}")
    print(f"Budget applied: {summary['budget_applied_count']}")
    print(f"Guard degraded: {summary['guard_degraded_count']}")
    print(f"Fallback used: {summary['fallback_used_count']}")
    print(f"Overflow retry used: {summary['overflow_retry_count']}")
    print()
    for case in report["cases"]:
        outcome = "OK" if case["success"] else f"FAIL ({case['error_class']})"
        status = case["http_status"] if case["http_status"] is not None else "-"
        print(
            f"- {case['name']}: {outcome}, mode={case['selected_mode']}, status={status}, "
            f"guard={case['final_runtime_guard_level']}, chars={case['runtime_prompt_final_chars']}, "
            f"memory={not case['memory_skipped']}, diary={not case['diary_skipped']}"
        )
        if case["failure_text"]:
            print(f"  error: {case['failure_text'][:220]}")
    print()
    print(f"Output: {output_path}")
