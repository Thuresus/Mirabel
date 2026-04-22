from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from app.memory.memory_report import MemoryInspectionReporter
from app.memory.memory_store import MemoryStore
from app.memory.schemas import MemoryItem


CLEANUP_SCHEMA = "mirabel_memory_cleanup_preview_v1"


@dataclass(frozen=True)
class MemoryCleanupPreviewResult:
    preview: dict[str, Any]
    output_path: Path


@dataclass(frozen=True)
class MemoryCleanupApplyResult:
    backup_path: Path
    removed_ids: list[str]
    kept_count: int
    original_count: int


@dataclass(frozen=True)
class MemoryRewriteResult:
    backup_path: Path
    changed_ids: list[str]
    item_count: int


class MemoryCleanupService:
    def __init__(self, store: MemoryStore, reports_dir: Path, backups_dir: Path) -> None:
        self.store = store
        self.reports_dir = reports_dir
        self.backups_dir = backups_dir
        self.logger = logging.getLogger(__name__)

    def preview(self) -> MemoryCleanupPreviewResult:
        started = perf_counter()
        items = self.store.load()
        self.logger.debug("memory_cleanup_preview_started item_count=%s", len(items))

        reporter = MemoryInspectionReporter(self.store, self.reports_dir)
        report_result = reporter.run()
        report = report_result.report
        item_reports = list(report["items"])
        actions = self._build_actions(item_reports)
        preview = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema": CLEANUP_SCHEMA,
            "source_report_path": str(report_result.output_path),
            "summary": self._summarize_actions(actions),
            "actions": actions,
        }
        output_path = self._save_preview(preview)
        elapsed_ms = (perf_counter() - started) * 1000
        self.logger.debug("memory_cleanup_preview_output_path=%s", output_path)
        self.logger.debug("timing stage=memory_cleanup_preview elapsed_ms=%.1f", elapsed_ms)
        return MemoryCleanupPreviewResult(preview=preview, output_path=output_path)

    def apply(self, preview_path: Path) -> MemoryCleanupApplyResult:
        started = perf_counter()
        self.logger.debug("memory_cleanup_apply_started preview_path=%s", preview_path)
        preview = self._load_preview(preview_path)
        removed_ids = self._ids_to_remove(preview)

        original_items = self.store.load()
        original_by_id = {item.id: item for item in original_items}
        unknown_ids = sorted(item_id for item_id in removed_ids if item_id not in original_by_id)
        if unknown_ids:
            raise ValueError(f"Preview references missing memory ids: {unknown_ids}")

        backup_path = self._backup(original_items)
        kept_items = [item for item in original_items if item.id not in removed_ids]
        self.store.save(kept_items)

        elapsed_ms = (perf_counter() - started) * 1000
        self.logger.debug("memory_cleanup_backup_path=%s", backup_path)
        self.logger.debug("memory_cleanup_apply_changed_count=%s", len(removed_ids))
        self.logger.debug("timing stage=memory_cleanup_apply elapsed_ms=%.1f", elapsed_ms)
        return MemoryCleanupApplyResult(
            backup_path=backup_path,
            removed_ids=removed_ids,
            kept_count=len(kept_items),
            original_count=len(original_items),
        )

    def rewrite(self, rewrite_path: Path) -> MemoryRewriteResult:
        started = perf_counter()
        self.logger.debug("memory_rewrite_started rewrite_path=%s", rewrite_path)
        rewrite_map = self._load_rewrite_map(rewrite_path)
        items = self.store.load()
        by_id = {item.id: item for item in items}

        missing_ids = sorted(item_id for item_id in rewrite_map if item_id not in by_id)
        if missing_ids:
            raise ValueError(f"Rewrite map references missing memory ids: {missing_ids}")

        for item_id, replacement in rewrite_map.items():
            if not replacement.strip():
                raise ValueError(f"Replacement content for {item_id} is empty.")

        backup_path = self._backup(items)
        changed_ids: list[str] = []
        for item in items:
            replacement = rewrite_map.get(item.id)
            if replacement is None:
                continue
            replacement = replacement.strip()
            if item.content != replacement:
                item.content = replacement
                changed_ids.append(item.id)

        self.store.save(items)

        elapsed_ms = (perf_counter() - started) * 1000
        self.logger.debug("memory_rewrite_backup_path=%s", backup_path)
        self.logger.debug("memory_rewrite_changed_count=%s", len(changed_ids))
        self.logger.debug("memory_rewrite_output_path=%s", self.store.path)
        self.logger.debug("timing stage=memory_rewrite elapsed_ms=%.1f", elapsed_ms)
        return MemoryRewriteResult(
            backup_path=backup_path,
            changed_ids=changed_ids,
            item_count=len(items),
        )

    def _build_actions(self, item_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
        canonical_by_duplicate_id = self._choose_duplicate_canonicals(item_reports)
        actions: list[dict[str, Any]] = []
        for item in item_reports:
            flags = list(item["triggered_flags"])
            item_id = str(item["id"])
            action = "keep"
            reason = "No cleanup action proposed."

            if item_id in canonical_by_duplicate_id:
                target_id = canonical_by_duplicate_id[item_id]
                action = f"merge_into:{target_id}"
                reason = "Lower-priority duplicate of a stronger durable memory item."
            elif self._should_drop(flags):
                action = "drop"
                reason = "Likely not safe as durable memory."
            elif self._should_rewrite(flags):
                action = "rewrite_candidate"
                reason = "Worth reviewing for specificity or prompt cost; apply mode leaves it unchanged."

            actions.append(
                {
                    "id": item_id,
                    "type": item["type"],
                    "content": item["content"],
                    "confidence": item["confidence"],
                    "computed_section": item["computed_section"],
                    "triggered_flags": flags,
                    "proposed_action": action,
                    "reason": reason,
                }
            )
        return actions

    @staticmethod
    def _should_drop(flags: list[str]) -> bool:
        flag_set = set(flags)
        if flag_set & {"reflection_like_in_durable_memory", "likely_task_from_assistant_suggestion"}:
            return True
        return {"assistant_sounding", "weak_evidence_or_low_confidence"} <= flag_set

    @staticmethod
    def _should_rewrite(flags: list[str]) -> bool:
        return bool(set(flags) & {"too_generic", "long_or_prompt_bloat_risk"})

    def _choose_duplicate_canonicals(self, item_reports: list[dict[str, Any]]) -> dict[str, str]:
        duplicate_items = [
            item for item in item_reports if "duplicate_or_near_duplicate" in item["triggered_flags"]
        ]
        groups = self._duplicate_groups(duplicate_items)
        merge_targets: dict[str, str] = {}
        for group in groups:
            if len(group) < 2:
                continue
            canonical = max(group, key=self._canonical_score)
            for item in group:
                if item["id"] != canonical["id"]:
                    merge_targets[str(item["id"])] = str(canonical["id"])
        return merge_targets

    @staticmethod
    def _duplicate_groups(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        if not items:
            return []
        parent = {str(item["id"]): str(item["id"]) for item in items}
        by_id = {str(item["id"]): item for item in items}

        def find(item_id: str) -> str:
            while parent[item_id] != item_id:
                parent[item_id] = parent[parent[item_id]]
                item_id = parent[item_id]
            return item_id

        def union(left: str, right: str) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        for index, left in enumerate(items):
            left_id = str(left["id"])
            left_text = MemoryCleanupService._normalize(str(left["content"]))
            left_tokens = set(left_text.split())
            for right in items[index + 1 :]:
                right_id = str(right["id"])
                right_text = MemoryCleanupService._normalize(str(right["content"]))
                right_tokens = set(right_text.split())
                if left_text in right_text or right_text in left_text:
                    union(left_id, right_id)
                elif MemoryCleanupService._jaccard(left_tokens, right_tokens) >= 0.82:
                    union(left_id, right_id)

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item_id, item in by_id.items():
            grouped[find(item_id)].append(item)
        return list(grouped.values())

    @staticmethod
    def _canonical_score(item: dict[str, Any]) -> tuple[float, int, int]:
        content = str(item["content"])
        confidence = float(item.get("confidence", 0.0))
        specificity = len(content)
        constraint_bonus = 1 if item.get("computed_section") == "constraints" else 0
        return (confidence, specificity, constraint_bonus)

    @staticmethod
    def _summarize_actions(actions: list[dict[str, Any]]) -> dict[str, Any]:
        counts = Counter(MemoryCleanupService._action_kind(action["proposed_action"]) for action in actions)
        return {
            "total_items": len(actions),
            "keep_count": counts.get("keep", 0),
            "drop_count": counts.get("drop", 0),
            "merge_count": counts.get("merge_into", 0),
            "rewrite_candidate_count": counts.get("rewrite_candidate", 0),
        }

    @staticmethod
    def _action_kind(action: str) -> str:
        return "merge_into" if action.startswith("merge_into:") else action

    def _save_preview(self, preview: dict[str, Any]) -> Path:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = self.reports_dir / f"memory_cleanup_preview_{timestamp}.json"
        output_path.write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8")
        return output_path

    @staticmethod
    def _load_preview(preview_path: Path) -> dict[str, Any]:
        if not preview_path.exists():
            raise FileNotFoundError(preview_path)
        preview = json.loads(preview_path.read_text(encoding="utf-8"))
        if preview.get("schema") != CLEANUP_SCHEMA:
            raise ValueError(f"Unsupported cleanup preview schema: {preview.get('schema')}")
        if not isinstance(preview.get("actions"), list):
            raise ValueError("Cleanup preview is missing actions list.")
        return preview

    @staticmethod
    def _load_rewrite_map(rewrite_path: Path) -> dict[str, str]:
        if not rewrite_path.exists():
            raise FileNotFoundError(rewrite_path)
        raw = json.loads(rewrite_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Memory rewrite file must be a JSON object mapping id to replacement content.")
        rewrite_map: dict[str, str] = {}
        for item_id, replacement in raw.items():
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError("Memory rewrite file contains an invalid id.")
            if not isinstance(replacement, str):
                raise ValueError(f"Replacement content for {item_id} must be a string.")
            rewrite_map[item_id.strip()] = replacement
        if not rewrite_map:
            raise ValueError("Memory rewrite file is empty.")
        return rewrite_map

    @staticmethod
    def _ids_to_remove(preview: dict[str, Any]) -> list[str]:
        removed: list[str] = []
        for action in preview["actions"]:
            proposed = str(action.get("proposed_action", ""))
            if proposed == "drop" or proposed.startswith("merge_into:"):
                item_id = str(action.get("id") or "")
                if not item_id:
                    raise ValueError("Cleanup action without id.")
                removed.append(item_id)
        return sorted(set(removed))

    def _backup(self, items: list[MemoryItem]) -> Path:
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_path = self.backups_dir / f"memory_before_cleanup_{timestamp}.json"
        payload = [item.to_dict() for item in items]
        backup_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return backup_path

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.casefold().split())

    @staticmethod
    def _jaccard(left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)


def print_cleanup_preview(preview: dict[str, Any], output_path: Path) -> None:
    summary = preview["summary"]
    print("Memory cleanup preview")
    print(f"Total items: {summary['total_items']}")
    print(
        "Actions: "
        f"keep={summary['keep_count']}, "
        f"drop={summary['drop_count']}, "
        f"merge={summary['merge_count']}, "
        f"rewrite_candidate={summary['rewrite_candidate_count']}"
    )
    print()
    _print_action_group(preview, "Drop candidates", "drop")
    _print_action_group(preview, "Merge candidates", "merge_into")
    _print_action_group(preview, "Rewrite candidates", "rewrite_candidate")
    print(f"Saved cleanup preview: {output_path}")


def print_cleanup_apply(result: MemoryCleanupApplyResult) -> None:
    print("Memory cleanup applied")
    print(f"Original items: {result.original_count}")
    print(f"Removed items: {len(result.removed_ids)}")
    print(f"Kept items: {result.kept_count}")
    print(f"Backup: {result.backup_path}")
    if result.removed_ids:
        print(f"Removed ids: {', '.join(result.removed_ids)}")


def print_memory_rewrite(result: MemoryRewriteResult) -> None:
    print("Memory rewrite applied")
    print(f"Items checked: {result.item_count}")
    print(f"Changed items: {len(result.changed_ids)}")
    print(f"Backup: {result.backup_path}")
    if result.changed_ids:
        print(f"Changed ids: {', '.join(result.changed_ids)}")


def _print_action_group(preview: dict[str, Any], title: str, action_kind: str) -> None:
    items = [
        item
        for item in preview["actions"]
        if MemoryCleanupService._action_kind(str(item["proposed_action"])) == action_kind
    ]
    if not items:
        return
    print(f"{title}:")
    for item in items[:10]:
        preview_text = str(item["content"]).replace("\n", " ")[:110]
        print(f"- {item['id']} -> {item['proposed_action']}: {item['reason']}")
        print(f"  {preview_text}")
    if len(items) > 10:
        print(f"... {len(items) - 10} more in JSON preview.")
    print()
