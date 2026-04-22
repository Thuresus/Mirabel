from __future__ import annotations

import tempfile
import wave
from pathlib import Path


class PushToTalkRecorder:
    """Small push-to-talk recorder using sounddevice when available."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self._sd = None
        self._np = None
        self._stream = None
        self._frames = []

    def available(self) -> tuple[bool, str]:
        try:
            self._load_deps()
        except Exception as exc:
            return False, f"sounddevice/numpy unavailable: {exc}"
        return True, "ready"

    def start(self) -> None:
        self._load_deps()
        if self._stream is not None:
            return
        self._frames = []

        def _callback(indata, _frames, _time, status) -> None:
            if status:
                return
            self._frames.append(indata.copy())

        self._stream = self._sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=_callback,
        )
        self._stream.start()

    def stop_to_wav(self) -> Path | None:
        if self._stream is None:
            return None
        self._stream.stop()
        self._stream.close()
        self._stream = None
        if not self._frames:
            return None
        audio = self._np.concatenate(self._frames, axis=0).reshape(-1)
        audio = self._np.clip(audio, -1.0, 1.0)
        pcm = (audio * 32767).astype(self._np.int16)
        handle = tempfile.NamedTemporaryFile(prefix="mirabel_voice_", suffix=".wav", delete=False)
        path = Path(handle.name)
        handle.close()
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(pcm.tobytes())
        return path

    def cancel(self) -> None:
        if self._stream is None:
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None
        self._frames = []

    def _load_deps(self) -> None:
        if self._sd is not None and self._np is not None:
            return
        import numpy as np
        import sounddevice as sd

        self._np = np
        self._sd = sd
