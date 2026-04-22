from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.models.llm_client import LLMClient
from app.utils.text_encoding import repair_mojibake_if_needed


CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
MOJIBAKE_RE = re.compile(r"(Р.|Г.|в.)")
STATUS_RE = re.compile(r"Status:\s*(\d+)")


@dataclass(frozen=True)
class ProbeCase:
    name: str
    messages: list[dict[str, str]]


@dataclass(frozen=True)
class ProbeResult:
    name: str
    request_chars: int
    message_count: int
    has_cyrillic: bool
    http_status: int | None
    success: bool
    response_chars: int
    elapsed_ms: float
    failure_text: str | None
    error_class: str | None


@dataclass(frozen=True)
class ProbeRunResult:
    report: dict
    output_path: Path


class LLMProbeService:
    def __init__(self, client: LLMClient, reports_dir: Path) -> None:
        self.client = client
        self.reports_dir = reports_dir
        self.logger = logging.getLogger("mirabel")

    def run(self) -> ProbeRunResult:
        started = time.perf_counter()
        cases = self._build_cases()
        self.logger.debug("llm_probe_started case_count=%s", len(cases))
        results = [self._run_case(case) for case in cases]
        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema": "mirabel_llm_probe_v1",
            "provider": self.client.provider,
            "model": self.client.model,
            "base_url": self.client.base_url,
            "summary": self._build_summary(results),
            "cases": [asdict(result) for result in results],
        }
        output_path = self.reports_dir / f"llm_probe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        self.logger.debug("llm_probe_output_path=%s", output_path)
        self.logger.debug("timing stage=llm_probe elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)
        return ProbeRunResult(report=report, output_path=output_path)

    def _run_case(self, case: ProbeCase) -> ProbeResult:
        request_chars = sum(len(message.get("content", "")) for message in case.messages)
        joined = "\n".join(message.get("content", "") for message in case.messages)
        has_cyrillic = bool(CYRILLIC_RE.search(joined))
        self.logger.debug("llm_probe_case=%s", case.name)
        self.logger.debug("llm_probe_request_chars=%s", request_chars)
        self.logger.debug("llm_probe_has_cyrillic=%s", has_cyrillic)
        started = time.perf_counter()
        try:
            response = self.client.complete(case.messages, temperature=0.0)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self.logger.debug("llm_probe_status=%s", 200)
            self.logger.debug("llm_probe_error_class=%s", None)
            return ProbeResult(
                name=case.name,
                request_chars=request_chars,
                message_count=len(case.messages),
                has_cyrillic=has_cyrillic,
                http_status=200,
                success=True,
                response_chars=len(response),
                elapsed_ms=elapsed_ms,
                failure_text=None,
                error_class=None,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000
            failure_text = repair_mojibake_if_needed(str(exc))
            status = self._extract_status(failure_text)
            error_class = self._classify_failure(failure_text, request_chars, has_cyrillic)
            self.logger.debug("llm_probe_status=%s", status)
            self.logger.debug("llm_probe_error_class=%s", error_class)
            return ProbeResult(
                name=case.name,
                request_chars=request_chars,
                message_count=len(case.messages),
                has_cyrillic=has_cyrillic,
                http_status=status,
                success=False,
                response_chars=0,
                elapsed_ms=elapsed_ms,
                failure_text=failure_text,
                error_class=error_class,
            )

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
    def _classify_failure(failure_text: str, request_chars: int, has_cyrillic: bool) -> str:
        lower = failure_text.casefold()
        if "context size has been exceeded" in lower:
            if request_chars <= 600:
                return "likely_backend_instability"
            return "likely_context_overflow"
        if "timed out" in lower or "socket timeout" in lower or "network error" in lower or "os/network error" in lower:
            return "likely_backend_instability"
        if has_cyrillic and (MOJIBAKE_RE.search(failure_text) or "п»ї" in lower or "�" in failure_text):
            return "likely_encoding_boundary_issue"
        return "likely_unknown_provider_error"

    @staticmethod
    def _build_cases() -> list[ProbeCase]:
        return [
            ProbeCase(name="ultra_short_english", messages=[{"role": "user", "content": "hi"}]),
            ProbeCase(name="ultra_short_russian", messages=[{"role": "user", "content": "привет"}]),
            ProbeCase(name="short_ascii_question", messages=[{"role": "user", "content": "What is JSON?"}]),
            ProbeCase(name="short_cyrillic_question", messages=[{"role": "user", "content": "Что такое JSON?"}]),
            ProbeCase(
                name="system_plus_user_ascii",
                messages=[
                    {"role": "system", "content": "Answer in one sentence."},
                    {"role": "user", "content": "hi"},
                ],
            ),
            ProbeCase(
                name="system_plus_user_cyrillic",
                messages=[
                    {"role": "system", "content": "Отвечай кратко."},
                    {"role": "user", "content": "привет"},
                ],
            ),
            ProbeCase(
                name="tiny_history_english",
                messages=[
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "what is json?"},
                ],
            ),
            ProbeCase(
                name="tiny_history_russian",
                messages=[
                    {"role": "user", "content": "привет"},
                    {"role": "assistant", "content": "привет"},
                    {"role": "user", "content": "что такое json?"},
                ],
            ),
        ]

    def _build_summary(self, results: list[ProbeResult]) -> dict[str, object]:
        success_count = sum(1 for result in results if result.success)
        failure_count = len(results) - success_count
        failures_by_class: dict[str, int] = {}
        english_failures = 0
        cyrillic_failures = 0
        min_failed_chars: int | None = None
        for result in results:
            if result.success:
                continue
            if result.error_class:
                failures_by_class[result.error_class] = failures_by_class.get(result.error_class, 0) + 1
            if result.has_cyrillic:
                cyrillic_failures += 1
            else:
                english_failures += 1
            min_failed_chars = result.request_chars if min_failed_chars is None else min(min_failed_chars, result.request_chars)
        return {
            "case_count": len(results),
            "success_count": success_count,
            "failure_count": failure_count,
            "failures_by_class": failures_by_class,
            "english_failures": english_failures,
            "cyrillic_failures": cyrillic_failures,
            "smallest_failed_request_chars": min_failed_chars,
        }


def print_llm_probe(report: dict, output_path: Path) -> None:
    print("LLM probe complete.")
    print(f"Provider: {report['provider']}")
    print(f"Model: {report['model']}")
    print(f"Base URL: {report['base_url']}")
    summary = report["summary"]
    print(f"Cases: {summary['case_count']}")
    print(f"Success: {summary['success_count']}")
    print(f"Failures: {summary['failure_count']}")
    print(f"Failures by class: {summary['failures_by_class']}")
    print(f"English failures: {summary['english_failures']}")
    print(f"Cyrillic failures: {summary['cyrillic_failures']}")
    print(f"Smallest failed request chars: {summary['smallest_failed_request_chars']}")
    print()
    for case in report["cases"]:
        status = case["http_status"] if case["http_status"] is not None else "-"
        outcome = "OK" if case["success"] else f"FAIL ({case['error_class']})"
        print(
            f"- {case['name']}: {outcome}, status={status}, chars={case['request_chars']}, "
            f"messages={case['message_count']}, cyrillic={case['has_cyrillic']}, elapsed_ms={case['elapsed_ms']:.1f}"
        )
        if case["failure_text"]:
            print(f"  error: {case['failure_text'][:220]}")
    print()
    print(f"Output: {output_path}")
