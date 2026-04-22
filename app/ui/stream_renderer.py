from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass

from app.config import Settings


@dataclass(frozen=True)
class RenderPlan:
    enabled: bool
    mode: str
    chunk_chars: int
    delay_ms: int
    min_chars: int


def build_render_plan(settings: Settings, interactive: bool) -> RenderPlan:
    streaming_supported = False
    progressive_enabled = settings.progressive_render_enabled and interactive
    if not progressive_enabled:
        return RenderPlan(
            enabled=False,
            mode="disabled",
            chunk_chars=settings.progressive_render_chunk_chars,
            delay_ms=settings.progressive_render_delay_ms,
            min_chars=settings.progressive_render_min_chars,
        )
    return RenderPlan(
        enabled=True,
        mode="real" if streaming_supported and settings.progressive_render_real_streaming_enabled else "fallback",
        chunk_chars=max(8, settings.progressive_render_chunk_chars),
        delay_ms=max(0, settings.progressive_render_delay_ms),
        min_chars=max(0, settings.progressive_render_min_chars),
    )


def render_cli_reply(label: str, text: str, settings: Settings, logger: logging.Logger) -> None:
    interactive = sys.stdout.isatty() and sys.stdin.isatty()
    plan = build_render_plan(settings, interactive=interactive)
    logger.debug("streaming_supported=%s", False)
    logger.debug("streaming_enabled=%s", plan.enabled)
    logger.debug("streaming_mode=%s", plan.mode)

    if not plan.enabled or plan.mode == "disabled" or len(text) < plan.min_chars:
        print(f"\n{label}: {text}")
        return

    chunks = list(_iter_chunks(text, plan.chunk_chars))
    started = time.perf_counter()
    sys.stdout.write(f"\n{label}: ")
    sys.stdout.flush()
    for index, chunk in enumerate(chunks):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        if index < len(chunks) - 1 and plan.delay_ms > 0:
            time.sleep(plan.delay_ms / 1000)
    sys.stdout.write("\n")
    sys.stdout.flush()
    logger.debug("stream_render_chunk_count=%s", len(chunks))
    logger.debug("stream_render_total_chars=%s", len(text))
    logger.debug("stream_render_elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)


def chunk_text(text: str, chunk_chars: int) -> list[str]:
    return list(_iter_chunks(text, chunk_chars))


def smooth_stream_chunk(text: str, chunk_chars: int) -> list[str]:
    return list(_iter_chunks(text, max(6, chunk_chars)))


def _iter_chunks(text: str, chunk_chars: int) -> list[str]:
    if len(text) <= chunk_chars:
        return [text]

    chunks: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        end = min(length, index + chunk_chars)
        if end < length:
            boundary = max(
                text.rfind(" ", index + 1, end),
                text.rfind("\n", index + 1, end),
                text.rfind(". ", index + 1, end),
                text.rfind("! ", index + 1, end),
                text.rfind("? ", index + 1, end),
                text.rfind(", ", index + 1, end),
                text.rfind("; ", index + 1, end),
                text.rfind(": ", index + 1, end),
            )
            if boundary > index + 6:
                end = boundary + (0 if text[boundary] in {" ", "\n"} else 1)
        chunks.append(text[index:end])
        index = end
    return chunks
