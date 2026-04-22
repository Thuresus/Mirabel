from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from app.memory.memory_reader import MemoryReader, SECTION_ORDER
from app.memory.memory_store import MemoryStore
from app.memory.schemas import Explicitness, MemoryItem, MemoryType


TOKEN_RE = re.compile(r"[\w\u0430-\u044f\u0410-\u042f\u0451\u0401]{3,}", re.UNICODE)
TASK_FILE_ARTIFACT_RE = re.compile(
    r"(`[^`]*(?:[/\\]|\.(?:json|txt|md|py|yaml|yml|toml|ini|log|env|cfg|conf))[^`]*`|"
    r"\b(?:file|document|settings|session|memory-summary|next_steps|"
    r"\u0444\u0430\u0439\u043b|\u0434\u043e\u043a\u0443\u043c\u0435\u043d\u0442|\u043d\u0430\u0441\u0442\u0440\u043e\u0439|\u0441\u0435\u0441\u0441\u0438)\b)",
    re.IGNORECASE,
)

GENERIC_PHRASES = {
    "current project",
    "project scope",
    "next step",
    "text-first",
    "basic questions",
    "\u0441\u043b\u0435\u0434\u0443\u044e\u0449\u0438\u0439 \u0448\u0430\u0433",
    "\u0431\u0430\u0437\u043e\u0432\u044b\u0445 \u0432\u043e\u043f\u0440\u043e\u0441",
}

ASSISTANT_SOUNDED_PHRASES = {
    "assistant",
    "mirabel says",
    "mirabel confirms",
    "mirabel recommends",
    "should",
    "focus on",
    "not needed now",
    "\u0430\u0441\u0441\u0438\u0441\u0442\u0435\u043d\u0442",
    "\u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434",
    "\u043f\u043e\u0441\u043e\u0432\u0435\u0442",
    "\u0441\u0442\u043e\u0438\u0442",
    "\u043d\u0443\u0436\u043d\u043e",
    "\u043d\u0435 \u0441\u0442\u043e\u0438\u0442",
}

TASK_FROM_SUGGESTION_PHRASES = {
    "follow-up",
    "complete",
    "check",
    "test",
    "next step",
    "roadmap",
    "\u043f\u0440\u043e\u0432\u0435\u0440\u0438\u0442\u044c",
    "\u0441\u0434\u0435\u043b\u0430\u0442\u044c",
    "\u0448\u0430\u0433",
    "\u043f\u043b\u0430\u043d",
}

REFLECTION_PHRASES = {
    "user is unsure",
    "user feels",
    "seems",
    "tentative",
    "uncertain",
    "\u043d\u0435 \u0443\u0432\u0435\u0440\u0435\u043d",
    "\u043a\u0430\u0436\u0435\u0442\u0441\u044f",
    "\u043e\u0449\u0443\u0449\u0435\u043d\u0438\u0435",
    "\u0432\u0435\u0440\u043e\u044f\u0442\u043d\u043e",
}


@dataclass(frozen=True)
class MemoryReportResult:
    report: dict[str, Any]
    output_path: Path


class MemoryInspectionReporter:
    def __init__(self, store: MemoryStore, reports_dir: Path) -> None:
        self.store = store
        self.reports_dir = reports_dir
        self.logger = logging.getLogger(__name__)

    def run(self) -> MemoryReportResult:
        started = perf_counter()
        items = self.store.load()
        self.logger.debug("memory_report_started item_count=%s", len(items))

        reader = MemoryReader(self.store)
        duplicate_ids = self._find_duplicate_ids(items)
        item_reports = [
            self._analyze_item(item, reader, duplicate_ids)
            for item in items
        ]

        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema": "mirabel_memory_inspection_report_v1",
            "summary": self._build_summary(item_reports),
            "items": item_reports,
        }
        output_path = self._save(report)
        elapsed_ms = (perf_counter() - started) * 1000
        flagged_count = report["summary"]["flagged_items_count"]
        self.logger.debug("memory_report_flagged_count=%s", flagged_count)
        self.logger.debug("memory_report_output_path=%s", output_path)
        self.logger.debug("timing stage=memory_report elapsed_ms=%.1f", elapsed_ms)
        return MemoryReportResult(report=report, output_path=output_path)

    def _analyze_item(
        self,
        item: MemoryItem,
        reader: MemoryReader,
        duplicate_ids: set[str],
    ) -> dict[str, Any]:
        section = reader._section_for_item(item)
        content = item.content.strip()
        lowered = content.casefold()
        tokens = self._tokens(content)
        flags: list[str] = []
        reasons: list[str] = []

        if item.id in duplicate_ids:
            flags.append("duplicate_or_near_duplicate")
            reasons.append("similar content appears in another durable memory item")

        short_or_thin = len(content) < 36 or len(tokens) <= 4
        generic_without_detail = self._has_phrase(lowered, GENERIC_PHRASES) and len(content) < 60
        if short_or_thin or generic_without_detail:
            flags.append("too_generic")
            reasons.append("content is short or broadly phrased")

        assistant_sounding = self._has_phrase(lowered, ASSISTANT_SOUNDED_PHRASES)
        if assistant_sounding:
            flags.append("assistant_sounding")
            reasons.append("phrasing sounds like assistant advice or narration")

        if self._looks_like_assistant_task(item, section, lowered, assistant_sounding):
            flags.append("likely_task_from_assistant_suggestion")
            reasons.append("task/plan phrasing lacks a strong user-confirmed signal")

        if item.type == MemoryType.REFLECTION or self._has_phrase(lowered, REFLECTION_PHRASES):
            flags.append("reflection_like_in_durable_memory")
            reasons.append("looks reflective or tentative rather than durable fact")

        if item.confidence < 0.75 or item.explicitness in {Explicitness.INFERRED, Explicitness.REFLECTIVE}:
            flags.append("weak_evidence_or_low_confidence")
            reasons.append("confidence or explicitness is weak for durable memory")

        if self._possible_wrong_section(item, section):
            flags.append("possible_wrong_section")
            reasons.append(f"type={item.type.value} maps unexpectedly to section={section}")

        if len(content) > 180:
            flags.append("long_or_prompt_bloat_risk")
            reasons.append("content is long enough to add prompt bloat")

        return {
            "id": item.id,
            "type": item.type.value,
            "content": content,
            "confidence": item.confidence,
            "explicitness": item.explicitness.value,
            "verified": item.verified,
            "computed_section": section,
            "triggered_flags": flags,
            "short_reason": "; ".join(reasons) if reasons else "no obvious heuristic risk",
            "estimated_prompt_cost_chars": len(content),
        }

    def _build_summary(self, item_reports: list[dict[str, Any]]) -> dict[str, Any]:
        items_by_type = Counter(str(item["type"]) for item in item_reports)
        items_by_section = Counter(str(item["computed_section"]) for item in item_reports)
        flagged_by_category: Counter[str] = Counter()
        for item in item_reports:
            flagged_by_category.update(item["triggered_flags"])
        bloat_items = sorted(
            item_reports,
            key=lambda item: int(item["estimated_prompt_cost_chars"]),
            reverse=True,
        )[:5]
        return {
            "total_items": len(item_reports),
            "items_by_type": dict(sorted(items_by_type.items())),
            "items_by_section": {
                section: items_by_section.get(section, 0)
                for section in SECTION_ORDER
                if items_by_section.get(section, 0)
            },
            "flagged_items_count": sum(1 for item in item_reports if item["triggered_flags"]),
            "flagged_by_category": dict(sorted(flagged_by_category.items())),
            "estimated_total_prompt_chars": sum(
                int(item["estimated_prompt_cost_chars"]) for item in item_reports
            ),
            "top_bloat_items": [
                {
                    "id": item["id"],
                    "estimated_prompt_cost_chars": item["estimated_prompt_cost_chars"],
                    "content_preview": str(item["content"])[:140],
                }
                for item in bloat_items
            ],
        }

    def _save(self, report: dict[str, Any]) -> Path:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = self.reports_dir / f"memory_report_{timestamp}.json"
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path

    @staticmethod
    def _find_duplicate_ids(items: list[MemoryItem]) -> set[str]:
        duplicate_ids: set[str] = set()
        normalized = [(item, MemoryInspectionReporter._normalized_tokens(item.content)) for item in items]
        for index, (left_item, left_tokens) in enumerate(normalized):
            left_text = MemoryInspectionReporter._normalize_text(left_item.content)
            if not left_text:
                continue
            for right_item, right_tokens in normalized[index + 1 :]:
                right_text = MemoryInspectionReporter._normalize_text(right_item.content)
                if not right_text:
                    continue
                if left_text in right_text or right_text in left_text:
                    duplicate_ids.update({left_item.id, right_item.id})
                    continue
                if MemoryInspectionReporter._jaccard(left_tokens, right_tokens) >= 0.82:
                    duplicate_ids.update({left_item.id, right_item.id})
        return duplicate_ids

    @staticmethod
    def _looks_like_assistant_task(
        item: MemoryItem,
        section: str,
        lowered: str,
        assistant_sounding: bool,
    ) -> bool:
        is_planish = item.type == MemoryType.TASK or section == "plans"
        has_task_phrase = MemoryInspectionReporter._has_phrase(lowered, TASK_FROM_SUGGESTION_PHRASES)
        user_confirmed = item.verified or item.explicitness == Explicitness.EXPLICIT
        if is_planish and item.explicitness in {Explicitness.INFERRED, Explicitness.REFLECTIVE}:
            return True
        if is_planish and TASK_FILE_ARTIFACT_RE.search(lowered):
            return True
        return is_planish and has_task_phrase and (assistant_sounding or not user_confirmed)

    @staticmethod
    def _possible_wrong_section(item: MemoryItem, section: str) -> bool:
        expected = {
            MemoryType.PROFILE: {"profile", "people"},
            MemoryType.PREFERENCE: {"preferences", "constraints"},
            MemoryType.PROJECT: {"project", "constraints"},
            MemoryType.EPISODE: {"project", "plans", "people"},
            MemoryType.TASK: {"plans", "constraints"},
            MemoryType.REFLECTION: set(),
        }
        return section not in expected[item.type]

    @staticmethod
    def _has_phrase(text: str, phrases: set[str]) -> bool:
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {token.casefold() for token in TOKEN_RE.findall(text)}

    @staticmethod
    def _normalized_tokens(text: str) -> set[str]:
        return MemoryInspectionReporter._tokens(MemoryInspectionReporter._normalize_text(text))

    @staticmethod
    def _normalize_text(text: str) -> str:
        tokens = [token.casefold() for token in TOKEN_RE.findall(text)]
        return " ".join(tokens)

    @staticmethod
    def _jaccard(left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)


def print_memory_report(report: dict[str, Any], output_path: Path) -> None:
    summary = report["summary"]
    print("Memory inspection report")
    print(f"Total items: {summary['total_items']}")
    print(f"Flagged items: {summary['flagged_items_count']}")
    print(f"Estimated total prompt chars: {summary['estimated_total_prompt_chars']}")
    print(f"Items by type: {summary['items_by_type']}")
    print(f"Items by section: {summary['items_by_section']}")
    print(f"Flagged by category: {summary['flagged_by_category']}")
    print()
    print("Flagged items:")
    flagged = [item for item in report["items"] if item["triggered_flags"]]
    for item in flagged[:20]:
        preview = str(item["content"]).replace("\n", " ")[:120]
        print(
            f"- {item['id']} [{item['type']} -> {item['computed_section']}]: "
            f"{', '.join(item['triggered_flags'])}"
        )
        print(f"  {item['short_reason']}")
        print(f"  {preview}")
    if len(flagged) > 20:
        print(f"... {len(flagged) - 20} more flagged items in JSON report.")
    print()
    print(f"Saved JSON report: {output_path}")
