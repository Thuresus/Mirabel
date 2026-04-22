from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ApplicationState:
    is_busy: bool = False
    status: str = "Ready"
    active_session_id: str | None = None
    last_error: str | None = None
    debug_enabled: bool = False
    metadata: dict[str, str] = field(default_factory=dict)
