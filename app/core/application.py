from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from app.config import Settings
from app.core.app_state import ApplicationState
from app.core.chat_engine import ChatEngine
from app.memory.diary_store import DiaryEntry
from app.memory.diary_writer import FallbackDiaryBuilder
from app.memory.schemas import ChatMessage
from app.storage.session_store import SessionInfo


class MirabelApplication:
    """UI-facing application boundary.

    The UI talks to this facade instead of reaching into prompt, memory, or LLM modules.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.logger = logging.getLogger("mirabel")
        self.engine = ChatEngine(settings)
        self.state = ApplicationState(
            active_session_id=self.engine.session_id,
            debug_enabled=settings.debug,
            metadata={
                "provider": settings.llm_provider,
                "model": settings.llm_model,
                "base_url": settings.llm_base_url,
            },
        )

    @property
    def history(self) -> list[ChatMessage]:
        return self.engine.history

    def send_message(self, text: str, on_chunk: Callable[[str], None] | None = None) -> str:
        self.state.is_busy = True
        self.state.status = "Mirabel is thinking..."
        self.state.last_error = None
        try:
            reply = self.engine.reply(text, on_chunk=on_chunk)
            self.state.status = "Ready"
            return reply
        except Exception as exc:
            self.state.last_error = str(exc)
            self.state.status = "Error"
            raise
        finally:
            self.state.is_busy = False

    def close_session(self) -> None:
        started = time.perf_counter()
        self.state.status = "Saving session..."
        try:
            self.engine.close_session()
        finally:
            self.state.status = "Ready"
            self.logger.debug("timing stage=application_close_session elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)

    def start_new_session(self) -> None:
        old_engine = self.engine
        self.engine = ChatEngine(self.settings)
        self.state.active_session_id = self.engine.session_id
        self.state.last_error = None
        self.state.status = "Ready"
        if old_engine.history:
            worker = threading.Thread(
                target=self._finalize_detached_session,
                args=(old_engine,),
                daemon=True,
            )
            worker.start()

    def _finalize_detached_session(self, engine: ChatEngine) -> None:
        started = time.perf_counter()
        try:
            self.logger.debug("background_session_finalize_started session_id=%s", engine.session_id)
            engine.close_session()
            self.logger.debug("background_session_finalize_finished session_id=%s", engine.session_id)
        except Exception as exc:
            self.logger.debug("background_session_finalize_failed session_id=%s error=%s", engine.session_id, exc)
        finally:
            self.logger.debug(
                "timing stage=background_session_finalize session_id=%s elapsed_ms=%.1f",
                engine.session_id,
                (time.perf_counter() - started) * 1000,
            )

    def list_sessions(self) -> list[SessionInfo]:
        return self.engine.session_store.list_sessions()

    def load_session_messages(self, session_id: str) -> list[ChatMessage]:
        return self.engine.session_store.load_messages(session_id)

    def delete_session(self, session_id: str) -> dict[str, object]:
        if session_id == self.state.active_session_id:
            raise RuntimeError("Cannot delete the active chat. Start a new chat first.")
        removed = self.engine.session_store.delete_session(session_id, diary_dir=self.settings.diary_dir)
        return {
            "session_id": session_id,
            "removed": {kind: str(path) for kind, path in removed.items()},
        }

    def get_memory_inspector_data(self, diary_limit: int = 20) -> dict[str, object]:
        self._backfill_missing_diary_entries()
        durable_groups: dict[str, list[dict[str, object]]] = {
            "profile": [],
            "preferences": [],
            "project facts / constraints": [],
            "confirmed tasks": [],
            "episodes": [],
            "reflections": [],
            "other": [],
        }
        group_names = {
            "profile": "profile",
            "preference": "preferences",
            "project": "project facts / constraints",
            "task": "confirmed tasks",
            "episode": "episodes",
            "reflection": "reflections",
        }
        for item in self.engine.memory_store.load():
            group = group_names.get(item.type.value, "other")
            durable_groups[group].append(
                {
                    "id": item.id,
                    "type": item.type.value,
                    "content": item.content,
                    "source": item.source,
                    "timestamp": item.timestamp,
                    "confidence": item.confidence,
                    "explicitness": item.explicitness.value,
                    "tags": item.tags,
                }
            )

        diary_entries = []
        for entry in self.engine.diary_store.load_all()[:diary_limit]:
            diary_entries.append(
                {
                    "id": entry.id,
                    "session_id": entry.session_id,
                    "timestamp": entry.timestamp,
                    "summary": entry.summary,
                    "mattered": entry.mattered,
                    "user_cared_about": entry.user_cared_about,
                    "constraints_reaffirmed": entry.constraints_reaffirmed,
                    "changed": entry.changed,
                    "unresolved": entry.unresolved,
                    "tags": entry.tags,
                }
            )

        return {"durable_memory": durable_groups, "diary_entries": diary_entries}

    def _backfill_missing_diary_entries(self) -> None:
        existing_entries = {entry.session_id: entry for entry in self.engine.diary_store.load_all()}
        for session in self.engine.session_store.list_sessions(limit=50):
            if session.message_count == 0:
                continue
            existing = existing_entries.get(session.session_id)
            if existing and not self._is_raw_fallback_diary(existing):
                continue
            summary_path = self.settings.summaries_dir / f"{session.session_id}.md"
            if summary_path.exists():
                try:
                    summary = summary_path.read_text(encoding="utf-8").strip()
                except OSError:
                    summary = ""
            else:
                summary = ""
            if not summary:
                summary = ""
            messages = self.engine.session_store.load_messages(session.session_id)
            entry = FallbackDiaryBuilder.build(session.session_id, summary, messages)
            if "backfilled" not in entry.tags:
                entry.tags.append("backfilled")
            self.engine.diary_store.save(entry)
            existing_entries[session.session_id] = entry

    @staticmethod
    def _is_raw_fallback_diary(entry: DiaryEntry) -> bool:
        summary = entry.summary.casefold()
        tags = {tag.casefold() for tag in entry.tags}
        return (
            summary.startswith("fallback diary entry for session preview")
            or summary.startswith("session focused on: /exit")
            or summary.startswith("session focused on: /quit")
            or ("backfilled" in tags and len(entry.mattered) <= 1 and not entry.unresolved and not entry.constraints_reaffirmed)
        )
