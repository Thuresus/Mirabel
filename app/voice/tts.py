from __future__ import annotations

import logging
import io
import json
import re
import threading
import time
import wave
from pathlib import Path
from queue import Empty, Queue
from typing import Protocol
from urllib import error, request

from app.config import Settings
from app.utils.text_encoding import repair_mojibake_if_needed


SENTENCE_RE = re.compile(r"(.+?[.!?\n]+)(?=\s|$)", re.DOTALL)
PHRASE_RE = re.compile(r"(.+?[,;:\n]+)(?=\s|$)", re.DOTALL)
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
LATIN_RE = re.compile(r"[A-Za-z]")


class TTSBackend(Protocol):
    logger: logging.Logger

    def speak(self, text: str) -> None:
        ...

    def stop(self) -> None:
        ...


class KokoroTTS:
    def __init__(self, lang_code: str, voice: str, speed: float, logger: logging.Logger) -> None:
        self.lang_code = lang_code
        self.voice = voice
        self.speed = speed
        self.logger = logger
        self._pipeline = None
        self._sd = None
        self._loaded = threading.Event()
        self._load_lock = threading.Lock()

    def speak(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        started = time.perf_counter()
        self._load_deps()
        chunk_count = 0
        for _graphemes, _phonemes, audio in self._pipeline(
            text,
            voice=self.voice,
            speed=self.speed,
        ):
            chunk_count += 1
            self._sd.play(audio, 24000)
            self._sd.wait()
        self.logger.debug("tts_backend_selected=kokoro")
        self.logger.debug("voice_tts_voice=%s", self.voice)
        self.logger.debug("voice_tts_chunk_count=%s", chunk_count)
        self.logger.debug("tts_spoken_chars=%s", len(text))
        self.logger.debug("timing stage=voice_tts elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)

    def stop(self) -> None:
        if self._sd is not None:
            self._sd.stop()

    def _load_deps(self) -> None:
        if self._pipeline is not None and self._sd is not None:
            self._loaded.set()
            return
        with self._load_lock:
            if self._pipeline is not None and self._sd is not None:
                self._loaded.set()
                return
            started = time.perf_counter()
            self.logger.debug("tts_preload_started backend=kokoro")
            import sounddevice as sd
            from kokoro import KPipeline

            self._sd = sd
            self._pipeline = KPipeline(lang_code=self.lang_code)
            self._loaded.set()
            self.logger.debug("tts_preload_finished backend=kokoro elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)

    def preload(self) -> None:
        self._load_deps()

    def is_loaded(self) -> bool:
        return self._loaded.is_set()


class SileroRussianTTS:
    def __init__(
        self,
        language: str,
        model_id: str,
        speaker: str,
        sample_rate: int,
        logger: logging.Logger,
    ) -> None:
        self.language = language
        self.model_id = model_id
        self.speaker = speaker
        self.sample_rate = sample_rate
        self.logger = logger
        self._model = None
        self._torch = None
        self._sd = None
        self._loaded = threading.Event()
        self._load_lock = threading.Lock()
        self._warmed = threading.Event()

    def speak(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        started = time.perf_counter()
        self._load_deps()
        audio = self._model.apply_tts(
            text=text,
            speaker=self.speaker,
            sample_rate=self.sample_rate,
        )
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()
        self._sd.play(audio, self.sample_rate)
        self._sd.wait()
        self.logger.debug("tts_backend_selected=silero")
        self.logger.debug("voice_tts_voice=%s", self.speaker)
        self.logger.debug("tts_spoken_chars=%s", len(text))
        self.logger.debug("timing stage=voice_tts elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)

    def stop(self) -> None:
        if self._sd is not None:
            self._sd.stop()

    def _load_deps(self) -> None:
        if self._model is not None and self._sd is not None:
            self._loaded.set()
            return
        with self._load_lock:
            if self._model is not None and self._sd is not None:
                self._loaded.set()
                return
            import sounddevice as sd
            import torch

            started = time.perf_counter()
            self.logger.debug("tts_preload_started backend=silero")
            self._sd = sd
            self._torch = torch
            cache_dir = Path.home() / ".cache" / "torch" / "hub" / "snakers4_silero-models_master"
            if cache_dir.exists():
                self._model, _example_text = torch.hub.load(
                    repo_or_dir=str(cache_dir),
                    model="silero_tts",
                    language=self.language,
                    speaker=self.model_id,
                    source="local",
                    trust_repo=True,
                )
            else:
                self._model, _example_text = torch.hub.load(
                    repo_or_dir="snakers4/silero-models",
                    model="silero_tts",
                    language=self.language,
                    speaker=self.model_id,
                    trust_repo=True,
                )
            self._model.to("cpu")
            self._loaded.set()
            self.logger.debug("tts_preload_finished backend=silero elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)

    def preload(self) -> None:
        self._load_deps()
        self.warmup()

    def is_loaded(self) -> bool:
        return self._loaded.is_set()

    def warmup(self) -> None:
        if self._warmed.is_set():
            return
        try:
            self._load_deps()
            self._model.apply_tts(
                text="Да.",
                speaker=self.speaker,
                sample_rate=self.sample_rate,
            )
            self._warmed.set()
            self.logger.debug("tts_warmup_finished backend=silero")
        except Exception as exc:
            self.logger.debug("tts_error=%s", exc)


class OpenAICompatibleXTTS:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        voice: str,
        logger: logging.Logger,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.logger = logger
        self._sd = None

    def speak(self, text: str) -> None:
        text = repair_mojibake_if_needed(text).strip()
        if not text:
            return
        started = time.perf_counter()
        audio, sample_rate = self._request_wav(text)
        self._load_audio()
        self._sd.play(audio, sample_rate)
        self._sd.wait()
        self.logger.debug("tts_backend_selected=xtts")
        self.logger.debug("voice_tts_voice=%s", self.voice)
        self.logger.debug("tts_spoken_chars=%s", len(text))
        self.logger.debug("timing stage=voice_tts elapsed_ms=%.1f", (time.perf_counter() - started) * 1000)

    def stop(self) -> None:
        if self._sd is not None:
            self._sd.stop()

    def _request_wav(self, text: str):
        import numpy as np

        url = f"{self.base_url}/audio/speech"
        payload = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": "wav",
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = request.Request(url, data=body, headers=headers, method="POST")
        self.logger.debug("tts_request_url=%s", url)
        self.logger.debug("tts_backend_selected=xtts")
        try:
            with request.urlopen(req, timeout=120) as response:
                content_type = response.headers.get("Content-Type", "")
                raw = response.read()
        except error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"XTTS HTTP {exc.code}: {body_text[:300]}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"XTTS connection failed: {exc}") from exc

        self.logger.debug("tts_response_content_type=%s", content_type)
        self.logger.debug("tts_response_first_bytes=%s", raw[:16])
        if raw[:1] == b"{" or b"json" in content_type.encode("utf-8", errors="ignore"):
            raise RuntimeError(raw[:500].decode("utf-8", errors="replace"))
        with wave.open(io.BytesIO(raw), "rb") as wav:
            channels = wav.getnchannels()
            sample_rate = wav.getframerate()
            sample_width = wav.getsampwidth()
            frames = wav.readframes(wav.getnframes())
        if sample_width != 2:
            raise RuntimeError(f"XTTS returned unsupported WAV sample width: {sample_width}")
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels)
        return audio, sample_rate

    def _load_audio(self) -> None:
        if self._sd is not None:
            return
        import sounddevice as sd

        self._sd = sd


class RoutedTTS:
    def __init__(self, settings: Settings, logger: logging.Logger) -> None:
        self.settings = settings
        self.logger = logger
        self.backend = settings.tts_backend.strip().casefold()
        self._kokoro = KokoroTTS(
            settings.voice_tts_lang_code,
            settings.voice_tts_voice,
            settings.voice_tts_speed,
            logger,
        )
        self._silero = SileroRussianTTS(
            settings.voice_silero_language,
            settings.voice_silero_model,
            settings.voice_silero_speaker,
            settings.voice_silero_sample_rate,
            logger,
        )
        self._xtts = OpenAICompatibleXTTS(
            settings.voice_xtts_base_url,
            settings.voice_xtts_api_key,
            settings.voice_xtts_model,
            settings.voice_xtts_voice,
            logger,
        )
        self._xtts_failed = False

    def preload_for_text(self, text: str) -> None:
        text = repair_mojibake_if_needed(text)
        lang = detect_tts_language(text)
        selected = self._select_backend(lang)
        self.logger.debug("tts_lang_detected=%s", lang)
        self.logger.debug("tts_backend_selected=%s", selected)
        if selected == "silero":
            self._silero.preload()
        elif selected == "xtts":
            return
        elif selected == "kokoro":
            self._kokoro._load_deps()

    def preload_default_async(self) -> None:
        if self.backend in {"auto", "silero"}:
            threading.Thread(target=self._preload_silero_worker, daemon=True).start()
        if self.backend in {"auto", "kokoro"}:
            threading.Thread(target=self._preload_kokoro_worker, daemon=True).start()

    def _preload_silero_worker(self) -> None:
        try:
            self._silero.preload()
        except Exception as exc:
            self.logger.debug("tts_error=%s", exc)

    def _preload_kokoro_worker(self) -> None:
        try:
            self._kokoro.preload()
        except Exception as exc:
            self.logger.debug("tts_error=%s", exc)

    def is_ready_for_text(self, text: str) -> bool:
        text = repair_mojibake_if_needed(text)
        lang = detect_tts_language(text)
        selected = self._select_backend(lang)
        if selected == "silero":
            return self._silero.is_loaded()
        if selected == "kokoro":
            return self._kokoro.is_loaded()
        return True

    def selected_backend_for_text(self, text: str) -> tuple[str, str]:
        text = repair_mojibake_if_needed(text)
        lang = detect_tts_language(text)
        return self._select_backend(lang), lang

    def speak(self, text: str) -> None:
        text = repair_mojibake_if_needed(text).strip()
        if not text:
            return
        lang = detect_tts_language(text)
        selected = self._select_backend(lang)
        self.logger.debug("tts_lang_detected=%s", lang)
        self.logger.debug("tts_backend_selected=%s", selected)
        try:
            if selected == "silero":
                self._silero.speak(text)
            elif selected == "xtts":
                self._xtts.speak(text)
            elif selected == "kokoro":
                self._kokoro.speak(text)
            else:
                self.logger.debug("tts_error=unknown_backend:%s", selected)
        except Exception as exc:
            self.logger.debug("tts_error=%s", exc)
            if selected == "xtts":
                self._xtts_failed = True
            if selected == "xtts" and lang == "ru":
                try:
                    self.logger.debug("tts_backend_selected=silero")
                    self._silero.speak(text)
                except Exception as fallback_exc:
                    self.logger.debug("tts_error=%s", fallback_exc)
                return
            if selected == "silero" and self.backend == "auto" and lang != "ru":
                try:
                    self.logger.debug("tts_backend_selected=kokoro")
                    self._kokoro.speak(text)
                except Exception as fallback_exc:
                    self.logger.debug("tts_error=%s", fallback_exc)

    def stop(self) -> None:
        self._silero.stop()
        self._kokoro.stop()
        self._xtts.stop()
        self.logger.debug("tts_interrupted=True")

    def test_output(self) -> None:
        import numpy as np
        import sounddevice as sd

        sample_rate = 48000
        duration = 0.35
        frequency = 440
        samples = np.arange(int(sample_rate * duration), dtype=np.float32)
        audio = 0.18 * np.sin(2 * np.pi * frequency * samples / sample_rate)
        sd.play(audio, sample_rate)
        sd.wait()
        self.logger.debug("tts_test_output=ok")

    def _select_backend(self, lang: str) -> str:
        if self.backend == "silero":
            return "silero"
        if self.backend == "xtts":
            if not self._xtts_failed:
                return "xtts"
            return "silero" if lang == "ru" else "kokoro"
        if self.backend == "kokoro":
            return "kokoro"
        if self.backend != "auto":
            self.logger.debug("tts_error=invalid_backend:%s", self.backend)
        return "silero" if lang == "ru" else "kokoro"


class StreamingSentenceSpeaker:
    """Queues short phrase chunks for TTS while text is streaming."""

    MIN_EARLY_CHARS = 24
    MAX_BUFFER_CHARS = 80

    def __init__(self, tts: TTSBackend) -> None:
        self.tts = tts
        self._queue: Queue[str | None] = Queue()
        self._buffer = ""
        self._thread: threading.Thread | None = None
        self._cancelled = threading.Event()
        self._had_incremental_text = False

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._cancelled.clear()
        self._had_incremental_text = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def push_text(self, text: str) -> None:
        if not text:
            return
        self._had_incremental_text = True
        self._buffer += text
        while True:
            match = SENTENCE_RE.match(self._buffer)
            if match:
                self._enqueue_match(match)
                continue
            phrase = PHRASE_RE.match(self._buffer)
            if phrase and len(phrase.group(1).strip()) >= self.MIN_EARLY_CHARS:
                self._enqueue_match(phrase)
                continue
            if len(self._buffer) >= self.MAX_BUFFER_CHARS:
                self._flush_soft_boundary()
                continue
            break

    def finish(self, final_text: str | None = None) -> None:
        if self._cancelled.is_set():
            return
        if final_text and not self._had_incremental_text and self._queue.empty() and not self._buffer.strip():
            self._queue.put(final_text.strip())
        elif self._buffer.strip():
            self._queue.put(self._buffer.strip())
        self._buffer = ""
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=30)

    def cancel(self) -> None:
        self._cancelled.set()
        self._buffer = ""
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                break
        self.tts.stop()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=2)

    def _worker(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.2)
            except Empty:
                continue
            if item is None:
                return
            if self._cancelled.is_set():
                return
            try:
                self.tts.speak(item)
            except Exception as exc:
                self.tts.logger.debug("tts_error=%s", exc)
                return

    def _enqueue_match(self, match: re.Match[str]) -> None:
        chunk = match.group(1).strip()
        self._buffer = self._buffer[match.end() :].lstrip()
        if chunk:
            self._queue.put(chunk)
            self.tts.logger.debug("tts_stream_queued_chars=%s", len(chunk))

    def _flush_soft_boundary(self) -> None:
        boundary = max(
            self._buffer.rfind(" ", 0, self.MAX_BUFFER_CHARS),
            self._buffer.rfind(" — ", 0, self.MAX_BUFFER_CHARS),
            self._buffer.rfind(" - ", 0, self.MAX_BUFFER_CHARS),
        )
        if boundary < self.MIN_EARLY_CHARS:
            boundary = self.MAX_BUFFER_CHARS
        chunk = self._buffer[:boundary].strip()
        self._buffer = self._buffer[boundary:].lstrip()
        if chunk:
            self._queue.put(chunk)
            self.tts.logger.debug("tts_stream_queued_chars=%s", len(chunk))


def detect_tts_language(text: str) -> str:
    text = repair_mojibake_if_needed(text)
    cyrillic = len(CYRILLIC_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    if cyrillic >= 3 and cyrillic >= max(1, int(latin * 0.35)):
        return "ru"
    return "other"
