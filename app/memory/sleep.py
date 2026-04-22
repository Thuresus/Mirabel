from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.groundedness import has_user_commitment, text_tokens, unsupported_suspicion_count
from app.memory.diary_store import DiaryEntry, DiaryStore
from app.memory.memory_cleanup import MemoryCleanupService
from app.memory.memory_report import MemoryInspectionReporter
from app.memory.memory_store import MemoryStore
from app.memory.memory_writer import MemoryWriter
from app.memory.schemas import Explicitness, MemoryItem, MemoryType
from app.models.llm_client import LLMClient


TOKEN_RE = re.compile(r"[\wа-яА-ЯёЁ]{3,}", re.UNICODE)
MAX_DIARY_SLEEP_ENTRIES = 30
MIN_GROUP_SIZE = 2
SIMILARITY_THRESHOLD = 0.34
SLEEP_PREVIEW_SCHEMA = "mirabel_sleep_processing_preview_v1"


@dataclass(frozen=True)
class SleepPlan:
    diary_entries_seen: int
    durable_memories_seen: int
    suggested_actions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DiarySleepResult:
    entries_seen: int
    group_count: int
    kept_count: int
    dropped_count: int
    output_path: Path


@dataclass(frozen=True)
class SleepProcessingPreviewResult:
    preview: dict[str, Any]
    output_path: Path


@dataclass(frozen=True)
class SleepProcessingApplyResult:
    backup_path: Path
    approved_memory_added: int
    cleanup_removed: int
    diary_consolidations_saved: int
    changed_count: int


class SleepConsolidationService:
    """Small manual sleep/consolidation service.

    The first implementation is preview-first: it writes consolidated diary output
    separately and does not mutate original diary files or durable memory.
    """

    def __init__(self, diary_store: DiaryStore, memory_store: MemoryStore) -> None:
        self.diary_store = diary_store
        self.memory_store = memory_store
        self.logger = logging.getLogger("mirabel")

    def inspect(self) -> SleepPlan:
        diary_entries = self.diary_store.load_all()
        durable_memories = self.memory_store.load()
        actions: list[str] = []
        if len(diary_entries) >= 5:
            actions.append("Review diary entries for repeated stable preferences.")
        if durable_memories:
            actions.append("Check durable memory for duplicates or outdated constraints.")
        if self._has_unresolved_items(diary_entries):
            actions.append("Cluster unresolved diary items before promoting anything.")
        return SleepPlan(
            diary_entries_seen=len(diary_entries),
            durable_memories_seen=len(durable_memories),
            suggested_actions=actions,
        )

    def run_diary_sleep(
        self,
        llm: LLMClient,
        limit: int = MAX_DIARY_SLEEP_ENTRIES,
        dry_run: bool = True,
    ) -> DiarySleepResult:
        started = time.perf_counter()
        entries = self.diary_store.load_all()[:limit]
        self.logger.debug("diary_sleep_started entries=%s dry_run=%s", len(entries), dry_run)
        groups = self._group_similar_entries(entries)
        self.logger.debug("diary_sleep_group_count=%s", len(groups))

        grouped_ids = {entry.id for group in groups for entry in group}
        passthrough = [entry for entry in entries if entry.id not in grouped_ids and not self._is_weak(entry)]
        weak = [entry for entry in entries if entry.id not in grouped_ids and self._is_weak(entry)]
        consolidated: list[DiaryEntry] = []

        for group in groups:
            consolidated.append(self._consolidate_group(llm, group))

        kept_entries = [entry.to_dict() for entry in passthrough + consolidated]
        dropped_entries = [
            {
                "id": entry.id,
                "session_id": entry.session_id,
                "reason": "weak_or_duplicate_diary_entry",
                "summary": entry.summary[:180],
            }
            for entry in weak
        ]
        for group in groups:
            for entry in group[1:]:
                dropped_entries.append(
                    {
                        "id": entry.id,
                        "session_id": entry.session_id,
                        "reason": "consolidated_into_group_preview",
                        "summary": entry.summary[:180],
                    }
                )

        output_path = self._write_diary_sleep_output(kept_entries, dropped_entries, dry_run)
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.logger.debug("diary_sleep_kept=%s dropped=%s", len(kept_entries), len(dropped_entries))
        self.logger.debug("diary_sleep_output_path=%s", output_path)
        self.logger.debug("timing stage=diary_sleep elapsed_ms=%.1f", elapsed_ms)
        return DiarySleepResult(
            entries_seen=len(entries),
            group_count=len(groups),
            kept_count=len(kept_entries),
            dropped_count=len(dropped_entries),
            output_path=output_path,
        )

    def _group_similar_entries(self, entries: list[DiaryEntry]) -> list[list[DiaryEntry]]:
        groups: list[list[DiaryEntry]] = []
        used: set[str] = set()
        for entry in entries:
            if entry.id in used or self._is_weak(entry):
                continue
            group = [entry]
            used.add(entry.id)
            entry_tokens = self._entry_tokens(entry)
            for other in entries:
                if other.id in used or other.id == entry.id or self._is_weak(other):
                    continue
                similarity = self._jaccard(entry_tokens, self._entry_tokens(other))
                if similarity >= SIMILARITY_THRESHOLD:
                    group.append(other)
                    used.add(other.id)
            if len(group) >= MIN_GROUP_SIZE:
                groups.append(group)
        return groups

    def _consolidate_group(self, llm: LLMClient, group: list[DiaryEntry]) -> DiaryEntry:
        prompt = self._build_diary_sleep_prompt(group)
        try:
            raw = llm.complete(
                [
                    {"role": "system", "content": "You consolidate Mirabel diary entries as JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )
            data = self._parse_json_object(raw)
            entry = DiaryEntry.from_dict(
                {
                    **data,
                    "id": f"diary_sleep_{uuid4().hex[:12]}",
                    "session_id": "diary_sleep_consolidated",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "tags": sorted(set(list(data.get("tags", [])) + ["diary_sleep_preview"])),
                }
            )
        except Exception as exc:
            self.logger.debug("diary_sleep_group_llm_failed=%s", exc)
            entry = self._fallback_consolidation(group)
        return entry

    @staticmethod
    def _build_diary_sleep_prompt(group: list[DiaryEntry]) -> str:
        payload = [entry.to_dict() for entry in group]
        return f"""
Consolidate these similar Mirabel diary entries into one compact diary entry.

This is diary/session context only, NOT durable memory.
Return one JSON object only with the existing diary schema:
{{
  "summary": "1-3 concise sentences",
  "mattered": [],
  "user_cared_about": [],
  "constraints_reaffirmed": [],
  "changed": [],
  "unresolved": [],
  "tags": []
}}

Safety rules:
- Do not turn diary into durable memory.
- Do not convert assistant suggestions into confirmed user facts.
- Do not invent commitments.
- Do not strengthen speculative interpretations.
- Do not create user tasks unless explicitly confirmed by the user.
- Preserve uncertainty as uncertainty.
- Keep lists short: 0-4 items each.

Entries:
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()

    def _write_diary_sleep_output(
        self,
        kept_entries: list[dict[str, object]],
        dropped_entries: list[dict[str, object]],
        dry_run: bool,
    ) -> Path:
        output_dir = self.diary_store.diary_dir / "_sleep"
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = output_dir / f"diary_sleep_{timestamp}.json"
        payload = {
            "dry_run": dry_run,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema": "diary_sleep_preview_v1",
            "kept_entries": kept_entries,
            "dropped_entries": dropped_entries,
            "note": "Preview only. Original diary files were not changed. Durable memory was not changed.",
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def _fallback_consolidation(cls, group: list[DiaryEntry]) -> DiaryEntry:
        primary = group[0]
        tags = sorted(set(primary.tags + ["diary_sleep_preview", "fallback_consolidation"]))
        return DiaryEntry(
            id=f"diary_sleep_{uuid4().hex[:12]}",
            session_id="diary_sleep_consolidated",
            timestamp=datetime.now(timezone.utc).isoformat(),
            summary=primary.summary,
            mattered=cls._dedupe_flatten(entry.mattered for entry in group),
            user_cared_about=cls._dedupe_flatten(entry.user_cared_about for entry in group),
            constraints_reaffirmed=cls._dedupe_flatten(entry.constraints_reaffirmed for entry in group),
            changed=cls._dedupe_flatten(entry.changed for entry in group),
            unresolved=cls._dedupe_flatten(entry.unresolved for entry in group),
            tags=tags,
        )

    @staticmethod
    def _dedupe_flatten(values: object) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for group in values:
            for value in group:
                text = str(value).strip()
                key = text.casefold()
                if text and key not in seen:
                    result.append(text)
                    seen.add(key)
        return result[:4]

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, object]:
        text = raw.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.casefold().startswith("json"):
                text = text[4:].strip()
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("diary sleep LLM response was not a JSON object")
        return data

    @classmethod
    def _entry_tokens(cls, entry: DiaryEntry) -> set[str]:
        text = " ".join(
            [
                entry.summary,
                " ".join(entry.mattered),
                " ".join(entry.user_cared_about),
                " ".join(entry.constraints_reaffirmed),
                " ".join(entry.changed),
                " ".join(entry.unresolved),
                " ".join(entry.tags),
            ]
        )
        return {token.casefold() for token in TOKEN_RE.findall(text)}

    @staticmethod
    def _jaccard(left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)

    @staticmethod
    def _is_weak(entry: DiaryEntry) -> bool:
        tags = {tag.casefold() for tag in entry.tags}
        signal_count = sum(
            len(values)
            for values in [
                entry.mattered,
                entry.user_cared_about,
                entry.constraints_reaffirmed,
                entry.changed,
                entry.unresolved,
            ]
        )
        return (not entry.summary.strip() and signal_count == 0) or "parse_fallback" in tags

    @staticmethod
    def _has_unresolved_items(entries: list[DiaryEntry]) -> bool:
        return any(entry.unresolved for entry in entries)


class SleepProcessingService:
    """Two-stage sleep processing: fast draft, main-model approval, apply later.

    Stage A output is always untrusted proposal material. Stage B may approve,
    reject, or rewrite proposals, and apply only persists approved decisions.
    """

    def __init__(
        self,
        diary_store: DiaryStore,
        memory_store: MemoryStore,
        reports_dir: Path,
        backups_dir: Path,
        draft_llm: LLMClient,
        approval_llm: LLMClient,
    ) -> None:
        self.diary_store = diary_store
        self.memory_store = memory_store
        self.reports_dir = reports_dir
        self.backups_dir = backups_dir
        self.draft_llm = draft_llm
        self.approval_llm = approval_llm
        self.logger = logging.getLogger("mirabel")

    def preview(self, diary_limit: int = 3) -> SleepProcessingPreviewResult:
        started = time.perf_counter()
        diary_entries = self.diary_store.load_all()[:diary_limit]
        memories = self.memory_store.load()
        memory_report = MemoryInspectionReporter(self.memory_store, self.reports_dir).run().report
        cleanup_preview = MemoryCleanupService(self.memory_store, self.reports_dir, self.backups_dir).preview().preview

        self.logger.debug("sleep_draft_model=%s", self.draft_llm.model)
        self.logger.debug("sleep_approval_model=%s", self.approval_llm.model)

        draft = self._draft(diary_entries, memories, memory_report, cleanup_preview)
        draft_candidates = list(draft.get("memory_candidates", []))
        draft_cleanup = list(draft.get("cleanup_suggestions", []))
        self.logger.debug("sleep_draft_candidates_count=%s", len(draft_candidates))

        approval = self._approve(draft, diary_entries, memories)
        approved_items = list(approval.get("approved_memory_items", []))
        rejected = list(approval.get("rejected", []))
        rewritten = [item for item in approved_items if item.get("approval_action") == "approve_with_rewrite"]
        self.logger.debug("sleep_approved_count=%s", len(approved_items))
        self.logger.debug("sleep_rejected_count=%s", len(rejected))
        self.logger.debug("sleep_rewritten_count=%s", len(rewritten))

        preview = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema": SLEEP_PREVIEW_SCHEMA,
            "draft_model": self.draft_llm.model,
            "approval_model": self.approval_llm.model,
            "source": {
                "diary_entries_seen": len(diary_entries),
                "durable_memories_seen": len(memories),
            },
            "stage_a_draft": draft,
            "stage_b_approval": approval,
            "apply_policy": "Only approved_memory_items and approved cleanup drop actions may be applied. Draft data is never applied directly.",
        }
        output_path = self._save_preview(preview)
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.logger.debug("sleep_preview_output_path=%s", output_path)
        self.logger.debug("timing stage=sleep_processing_preview elapsed_ms=%.1f", elapsed_ms)
        return SleepProcessingPreviewResult(preview=preview, output_path=output_path)

    def apply(self, preview_path: Path) -> SleepProcessingApplyResult:
        started = time.perf_counter()
        preview = self._load_preview(preview_path)
        approval = preview.get("stage_b_approval", {})
        if not isinstance(approval, dict):
            raise ValueError("Sleep preview is missing approval block.")

        original = self.memory_store.load()
        backup_path = self._backup(original)
        writer = MemoryWriter(self.approval_llm, self.memory_store)

        approved_memory = list(approval.get("approved_memory_items", []))
        new_items: list[MemoryItem] = []
        for raw in approved_memory:
            item = self._memory_item_from_approval(raw, str(preview_path))
            writer._current_transcript = str(raw.get("evidence", ""))
            writer._current_user_lines = [str(raw.get("evidence", ""))]
            decision = writer._evaluate_candidate(item)
            if decision.accepted:
                new_items.append(item)
            else:
                self.logger.debug("sleep_apply_approved_item_rejected_by_final_filter=%s", decision.reason)

        cleanup_ids = self._approved_cleanup_drop_ids(approval)
        existing_by_id = {item.id: item for item in original}
        missing_cleanup_ids = [item_id for item_id in cleanup_ids if item_id not in existing_by_id]
        if missing_cleanup_ids:
            raise ValueError(f"Sleep preview cleanup references missing memory ids: {missing_cleanup_ids}")

        kept = [item for item in original if item.id not in cleanup_ids]
        self.memory_store.save(kept + new_items)
        diary_saved = self._save_approved_diary_consolidation(approval)

        changed = len(cleanup_ids) + len(new_items) + diary_saved
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.logger.debug("sleep_apply_backup_path=%s", backup_path)
        self.logger.debug("sleep_apply_changed_count=%s", changed)
        self.logger.debug("timing stage=sleep_processing_apply elapsed_ms=%.1f", elapsed_ms)
        return SleepProcessingApplyResult(
            backup_path=backup_path,
            approved_memory_added=len(new_items),
            cleanup_removed=len(cleanup_ids),
            diary_consolidations_saved=diary_saved,
            changed_count=changed,
        )

    def _draft(
        self,
        diary_entries: list[DiaryEntry],
        memories: list[MemoryItem],
        memory_report: dict[str, Any],
        cleanup_preview: dict[str, Any],
    ) -> dict[str, Any]:
        prompt = self._draft_prompt(diary_entries, memories, memory_report, cleanup_preview)
        self.logger.debug("sleep_draft_prompt_chars=%s", len(prompt))
        try:
            raw = self.draft_llm.complete(
                [
                    {"role": "system", "content": "You draft Mirabel sleep-processing proposals as JSON only. Drafts are untrusted."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )
            data = self._parse_json_object(raw)
        except Exception as exc:
            self.logger.debug("sleep_draft_failed=%s", exc)
            data = self._deterministic_draft(memory_report, cleanup_preview)
        return self._normalize_draft(data)

    def _approve(
        self,
        draft: dict[str, Any],
        diary_entries: list[DiaryEntry],
        memories: list[MemoryItem],
    ) -> dict[str, Any]:
        prompt = self._approval_prompt(draft, diary_entries, memories)
        self.logger.debug("sleep_approval_prompt_chars=%s", len(prompt))
        try:
            raw = self.approval_llm.complete(
                [
                    {"role": "system", "content": "You approve or reject Mirabel sleep proposals as JSON only. Be conservative."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            data = self._parse_json_object(raw)
        except Exception as exc:
            self.logger.debug("sleep_approval_failed=%s", exc)
            data = {"approved_memory_items": [], "approved_cleanup_actions": [], "rejected": [{"reason": "approval_llm_failed"}]}
        return self._finalize_approval(data, draft, diary_entries)

    @staticmethod
    def _draft_prompt(
        diary_entries: list[DiaryEntry],
        memories: list[MemoryItem],
        memory_report: dict[str, Any],
        cleanup_preview: dict[str, Any],
    ) -> str:
        diary_payload = [SleepProcessingService._compact_diary_entry(entry) for entry in diary_entries[:3]]
        memory_payload = [SleepProcessingService._compact_memory_item(item) for item in memories[:8]]
        cleanup_actions = [
            {
                "id": action.get("id"),
                "action": action.get("proposed_action"),
                "reason": action.get("reason"),
            }
            for action in cleanup_preview.get("actions", [])
            if action.get("proposed_action") != "keep"
        ][:8]
        return f"""
Draft sleep proposals for Mirabel.

IMPORTANT:
- This is Stage A only. You cannot approve or save anything.
- Produce proposals only.
- Do not present assistant suggestions as user-confirmed facts.
- Prefer no durable memory candidate when evidence is weak.

Return JSON object only:
{{
  "diary_consolidation": {{"summary": "", "mattered": [], "unresolved": [], "tags": []}},
  "memory_candidates": [
    {{"type": "project|preference|profile|episode|task", "content": "", "confidence": 0.0, "evidence": "", "reason": ""}}
  ],
  "cleanup_suggestions": [
    {{"id": "", "action": "drop|merge|rewrite_candidate|keep", "reason": ""}}
  ]
}}

Diary evidence:
{json.dumps(diary_payload, ensure_ascii=False, separators=(",", ":"))[:1200]}

Durable memory snapshot:
{json.dumps(memory_payload, ensure_ascii=False, separators=(",", ":"))[:1200]}

Memory report:
{json.dumps(memory_report.get("summary", {}), ensure_ascii=False, separators=(",", ":"))[:500]}

Cleanup candidates:
{json.dumps(cleanup_actions, ensure_ascii=False, separators=(",", ":"))[:700]}
""".strip()

    @staticmethod
    def _approval_prompt(draft: dict[str, Any], diary_entries: list[DiaryEntry], memories: list[MemoryItem]) -> str:
        diary_payload = [SleepProcessingService._compact_diary_entry(entry) for entry in diary_entries[:3]]
        memory_payload = [SleepProcessingService._compact_memory_item(item) for item in memories[:8]]
        return f"""
Review Stage A sleep proposals for Mirabel.

Stage A is untrusted. Approve only if grounded in diary/user evidence and durable.

Approval rules:
- Reject assistant advice, speculative interpretations, and temporary mood/state.
- Reject task memory unless evidence clearly says the user committed: "I will", "I'll", "I want to", "let's", "я проверю", "я сделаю", "давай".
- Reject project facts not supported by diary/transcript evidence.
- If uncertain, reject or keep unchanged.
- Cleanup drops require a clear low-quality durable-memory reason.
- You may approve_with_rewrite only to make content more precise without adding facts.

Return JSON object only:
{{
  "approved_memory_items": [
    {{"approval_action": "approve|approve_with_rewrite", "type": "", "content": "", "confidence": 0.0, "evidence": "", "reason": ""}}
  ],
  "approved_cleanup_actions": [
    {{"id": "", "action": "drop", "reason": ""}}
  ],
  "rejected": [
    {{"source": "memory_candidate|cleanup_suggestion|diary_consolidation", "content_or_id": "", "reason": ""}}
  ],
  "diary_consolidation": {{"approved": false, "summary": "", "mattered": [], "unresolved": [], "reason": ""}}
}}

Stage A draft:
{json.dumps(draft, ensure_ascii=False, separators=(",", ":"))[:2500]}

Diary evidence:
{json.dumps(diary_payload, ensure_ascii=False, separators=(",", ":"))[:1200]}

Existing durable memory:
{json.dumps(memory_payload, ensure_ascii=False, separators=(",", ":"))[:1200]}
""".strip()

    @staticmethod
    def _compact_diary_entry(entry: DiaryEntry) -> dict[str, Any]:
        return {
            "id": entry.id,
            "session_id": entry.session_id,
            "summary": entry.summary[:220],
            "mattered": [value[:120] for value in entry.mattered[:1]],
            "unresolved": [value[:120] for value in entry.unresolved[:1]],
            "tags": entry.tags[:4],
        }

    @staticmethod
    def _compact_memory_item(item: MemoryItem) -> dict[str, Any]:
        return {
            "id": item.id,
            "type": item.type.value,
            "content": item.content[:160],
            "confidence": item.confidence,
            "explicitness": item.explicitness.value,
        }

    def _deterministic_draft(self, memory_report: dict[str, Any], cleanup_preview: dict[str, Any]) -> dict[str, Any]:
        cleanup = []
        for action in cleanup_preview.get("actions", []):
            proposed = str(action.get("proposed_action", ""))
            if proposed == "drop":
                cleanup.append({"id": action.get("id"), "action": "drop", "reason": action.get("reason", "")})
        return {"diary_consolidation": {}, "memory_candidates": [], "cleanup_suggestions": cleanup}

    def _finalize_approval(
        self,
        data: dict[str, Any],
        draft: dict[str, Any],
        diary_entries: list[DiaryEntry],
    ) -> dict[str, Any]:
        transcript = "\n".join(json.dumps(entry.to_dict(), ensure_ascii=False) for entry in diary_entries)
        approved_items: list[dict[str, Any]] = []
        rejected = list(data.get("rejected", [])) if isinstance(data.get("rejected", []), list) else []
        for raw in data.get("approved_memory_items", []):
            if not isinstance(raw, dict):
                continue
            content = str(raw.get("content", "")).strip()
            evidence = str(raw.get("evidence", "")).strip()
            mem_type = str(raw.get("type", "")).strip()
            reason = ""
            if not content or not evidence:
                reason = "missing content or evidence"
            elif unsupported_suspicion_count(content, transcript) > 0:
                reason = "contains unsupported concrete claim"
            elif mem_type == "task" and not has_user_commitment(evidence):
                reason = "task lacks explicit user commitment evidence"
            elif len(text_tokens(content) & text_tokens(transcript)) < min(2, len(text_tokens(content))):
                reason = "content has weak evidence overlap"
            if reason:
                rejected.append({"source": "memory_candidate", "content_or_id": content[:140], "reason": reason})
                continue
            approved_items.append(raw)

        approved_cleanup = []
        draft_cleanup_by_id = {
            str(item.get("id")): item for item in draft.get("cleanup_suggestions", []) if isinstance(item, dict)
        }
        for raw in data.get("approved_cleanup_actions", []):
            if not isinstance(raw, dict) or raw.get("action") != "drop":
                continue
            item_id = str(raw.get("id", ""))
            if draft_cleanup_by_id.get(item_id, {}).get("action") == "drop":
                approved_cleanup.append(raw)
            else:
                rejected.append({"source": "cleanup_suggestion", "content_or_id": item_id, "reason": "cleanup drop not present in draft"})

        diary = data.get("diary_consolidation", {})
        if not isinstance(diary, dict):
            diary = {"approved": False, "reason": "invalid diary consolidation"}
        if diary.get("approved") and self._diary_consolidation_is_unsupported(diary, transcript):
            diary = {"approved": False, "summary": "", "mattered": [], "unresolved": [], "reason": "unsupported diary consolidation"}

        return {
            "approved_memory_items": approved_items,
            "approved_cleanup_actions": approved_cleanup,
            "rejected": rejected,
            "diary_consolidation": diary,
        }

    @staticmethod
    def _diary_consolidation_is_unsupported(diary: dict[str, Any], transcript: str) -> bool:
        transcript_lower = transcript.casefold()
        text = " ".join(
            [
                str(diary.get("summary", "")),
                " ".join(str(value) for value in diary.get("mattered", []) if value),
                " ".join(str(value) for value in diary.get("unresolved", []) if value),
            ]
        )
        lower = text.casefold()
        unsupported_terms = (
            "meeting",
            "presentation",
            "client",
            "call",
            "report",
            "\u0432\u0441\u0442\u0440\u0435\u0447",
            "\u043f\u0440\u0435\u0437\u0435\u043d\u0442",
            "\u043a\u043b\u0438\u0435\u043d\u0442",
            "\u0437\u0432\u043e\u043d\u043e\u043a",
            "\u043e\u0442\u0447\u0435\u0442",
        )
        if unsupported_suspicion_count(text, transcript) > 0:
            return True
        return any(term in lower and term not in transcript_lower for term in unsupported_terms)

    @staticmethod
    def _normalize_draft(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "diary_consolidation": data.get("diary_consolidation", {}) if isinstance(data.get("diary_consolidation", {}), dict) else {},
            "memory_candidates": list(data.get("memory_candidates", []))[:12] if isinstance(data.get("memory_candidates", []), list) else [],
            "cleanup_suggestions": list(data.get("cleanup_suggestions", []))[:30] if isinstance(data.get("cleanup_suggestions", []), list) else [],
        }

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, Any]:
        text = raw.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.casefold().startswith("json"):
                text = text[4:].strip()
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("sleep LLM response was not a JSON object")
        return data

    def _save_preview(self, preview: dict[str, Any]) -> Path:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = self.reports_dir / f"sleep_processing_preview_{timestamp}.json"
        path.write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @staticmethod
    def _load_preview(preview_path: Path) -> dict[str, Any]:
        if not preview_path.exists():
            raise FileNotFoundError(preview_path)
        data = json.loads(preview_path.read_text(encoding="utf-8"))
        if data.get("schema") != SLEEP_PREVIEW_SCHEMA:
            raise ValueError(f"Unsupported sleep preview schema: {data.get('schema')}")
        return data

    def _backup(self, items: list[MemoryItem]) -> Path:
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = self.backups_dir / f"memory_before_sleep_apply_{timestamp}.json"
        path.write_text(json.dumps([item.to_dict() for item in items], ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @staticmethod
    def _memory_item_from_approval(raw: dict[str, Any], source: str) -> MemoryItem:
        mem_type = MemoryType(str(raw.get("type", "project")))
        explicitness = Explicitness.EXPLICIT
        tags = [
            "sleep_approved",
            f"evidence:{str(raw.get('evidence', ''))[:120]}",
            f"accepted_reason:{str(raw.get('reason', ''))[:120]}",
        ]
        return MemoryItem(
            type=mem_type,
            content=str(raw.get("content", "")).strip(),
            source=source,
            confidence=float(raw.get("confidence", 0.75)),
            explicitness=explicitness,
            verified=False,
            tags=tags,
        )

    @staticmethod
    def _approved_cleanup_drop_ids(approval: dict[str, Any]) -> list[str]:
        ids: list[str] = []
        for action in approval.get("approved_cleanup_actions", []):
            if isinstance(action, dict) and action.get("action") == "drop" and action.get("id"):
                ids.append(str(action["id"]))
        return sorted(set(ids))

    def _save_approved_diary_consolidation(self, approval: dict[str, Any]) -> int:
        diary = approval.get("diary_consolidation", {})
        if not isinstance(diary, dict) or not diary.get("approved"):
            return 0
        entry = {
            "id": f"diary_sleep_approved_{uuid4().hex[:12]}",
            "session_id": "sleep_processing_approved",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": str(diary.get("summary", "")).strip()[:500],
            "mattered": list(diary.get("mattered", []))[:4],
            "user_cared_about": [],
            "constraints_reaffirmed": [],
            "changed": [],
            "unresolved": list(diary.get("unresolved", []))[:4],
            "tags": ["sleep_approved", "sleep_processing"],
        }
        output_dir = self.diary_store.diary_dir / "_sleep"
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = output_dir / f"approved_diary_consolidation_{timestamp}.json"
        path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        self.logger.debug("sleep_apply_diary_consolidation_path=%s", path)
        return 1


def print_sleep_processing_preview(preview: dict[str, Any], output_path: Path) -> None:
    approval = preview.get("stage_b_approval", {})
    approved_memory = approval.get("approved_memory_items", []) if isinstance(approval, dict) else []
    approved_cleanup = approval.get("approved_cleanup_actions", []) if isinstance(approval, dict) else []
    rejected = approval.get("rejected", []) if isinstance(approval, dict) else []
    print("Sleep processing preview complete.")
    print(f"Draft model: {preview.get('draft_model')}")
    print(f"Approval model: {preview.get('approval_model')}")
    print(f"Approved memory items: {len(approved_memory)}")
    print(f"Approved cleanup actions: {len(approved_cleanup)}")
    print(f"Rejected proposals: {len(rejected)}")
    print(f"Output: {output_path}")


def print_sleep_processing_apply(result: SleepProcessingApplyResult) -> None:
    print("Sleep processing apply complete.")
    print(f"Approved memory added: {result.approved_memory_added}")
    print(f"Cleanup removed: {result.cleanup_removed}")
    print(f"Diary consolidations saved: {result.diary_consolidations_saved}")
    print(f"Changed count: {result.changed_count}")
    print(f"Backup: {result.backup_path}")
