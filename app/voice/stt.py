from __future__ import annotations

import logging
import time
from pathlib import Path

from app.utils.text_encoding import repair_mojibake_if_needed


class WhisperSTT:
    def __init__(
        self,
        model_name: str,
        device: str,
        compute_type: str,
        language: str,
        logger: logging.Logger,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        normalized_language = language.strip().casefold()
        self.language = None if normalized_language in {"", "auto", "detect"} else normalized_language
        self.logger = logger
        self._model = None

    def available(self) -> tuple[bool, str]:
        try:
            self._load_model()
        except Exception as exc:
            return False, f"faster-whisper unavailable: {exc}"
        return True, "ready"

    def transcribe(self, audio_path: Path) -> str:
        started = time.perf_counter()
        self._load_model()
        options = {
            "vad_filter": True,
            "beam_size": 5,
            "condition_on_previous_text": False,
        }
        if self.language is not None:
            options["language"] = self.language
        segments, info = self._model.transcribe(str(audio_path), **options)
        text = repair_mojibake_if_needed(" ".join(segment.text.strip() for segment in segments).strip())
        self.logger.debug("voice_stt_model=%s", self.model_name)
        self.logger.debug("voice_stt_requested_language=%s", self.language or "auto")
        self.logger.debug("voice_stt_language=%s", getattr(info, "language", None))
        self.logger.debug("voice_stt_text_chars=%s", len(text))
        self.logger.debug("timing stage=voice_stt elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)
        return text

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
        )
