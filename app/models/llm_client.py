from __future__ import annotations

import json
import logging
import re
import socket
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib import error, request

from app.utils.text_encoding import repair_mojibake_if_needed, repair_text_values


@dataclass(frozen=True)
class JsonResponse:
    status: int
    body: str
    data: dict[str, Any]


class LLMClient:
    def __init__(
        self,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout: int = 120,
        ollama_num_ctx: int | None = None,
    ) -> None:
        self.provider = provider.lower()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.ollama_num_ctx = ollama_num_ctx
        self.logger = logging.getLogger("mirabel")

    def streaming_supported(self) -> bool:
        return self.provider == "openai-compatible"

    def streaming_support_reason(self) -> str:
        if self.streaming_supported():
            return "OpenAI-compatible streaming path is available."
        return "Streaming is not implemented for this provider."

    def complete_stream(
        self,
        messages: list[dict[str, str]],
        on_chunk: Callable[[str], None],
        temperature: float = 0.4,
    ) -> str:
        self.logger.debug("complete_stream_called=True")
        if not self.streaming_supported():
            raise RuntimeError(f"Streaming is not supported for provider '{self.provider}'.")
        return self._complete_openai_compatible_stream(messages, on_chunk, temperature)

    def complete(self, messages: list[dict[str, str]], temperature: float = 0.4) -> str:
        if self.provider == "ollama":
            return self._complete_ollama(messages, temperature)
        return self._complete_openai_compatible(messages, temperature)

    def test_ollama(self) -> str:
        response = self._ollama_chat(
            [{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0.0,
        )
        return response

    def test_connection(self) -> str:
        return self.complete(
            [{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0.0,
        )

    def _complete_openai_compatible(self, messages: list[dict[str, str]], temperature: float) -> str:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
            "reasoning": {"enabled": False},
            "reasoning_effort": "none",
            "include_reasoning": False,
        }
        self.logger.debug("openai_compatible_model=%s", self.model)
        self.logger.debug("openai_compatible_base_url=%s", self.base_url)
        response = self._post_json(url, payload, headers={"Authorization": f"Bearer {self.api_key}"})
        try:
            message = response.data["choices"][0]["message"]
            content = repair_mojibake_if_needed(str(message.get("content") or "").strip())
            reasoning = str(message.get("reasoning_content") or "").strip()
            if reasoning:
                self.logger.debug("openai_compatible_reasoning_content_chars=%s", len(reasoning))
            if not content:
                raise RuntimeError(
                    "OpenAI-compatible backend returned an empty message.content. "
                    "The response may contain reasoning_content only; disable reasoning in LM Studio or choose a non-reasoning model. "
                    f"Status: {response.status}. Body: {self._snippet(response.body)}"
                )
            return self._strip_visible_thinking(content)
        except RuntimeError:
            raise
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise RuntimeError(
                "OpenAI-compatible response JSON did not match the expected chat/completions schema. "
                f"Status: {response.status}. Body: {self._snippet(response.body)}"
            ) from exc

    def _complete_openai_compatible_stream(
        self,
        messages: list[dict[str, str]],
        on_chunk: Callable[[str], None],
        temperature: float,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "reasoning": {"enabled": False},
            "reasoning_effort": "none",
            "include_reasoning": False,
        }
        self.logger.debug("openai_compatible_model=%s", self.model)
        self.logger.debug("openai_compatible_base_url=%s", self.base_url)
        request_payload = repair_text_values(payload)
        body = json.dumps(request_payload, ensure_ascii=False).encode("utf-8")
        request_headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        req = request.Request(url, data=body, headers=request_headers, method="POST")
        self.logger.debug("llm_request_url=%s", url)
        self.logger.debug("llm_request_body=%s", self._snippet(body.decode("utf-8")))
        request_started = time.perf_counter()
        first_chunk_at: float | None = None
        chunk_count = 0
        fragments: list[str] = []
        done_seen = False

        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                status = int(response.status)
                self.logger.debug("llm_response_status=%s", status)
                event_lines: list[str] = []
                while True:
                    raw_line = response.readline()
                    if not raw_line:
                        break
                    line = repair_mojibake_if_needed(raw_line.decode("utf-8", errors="replace")).rstrip("\r\n")
                    if not line:
                        chunk, done = self._parse_stream_event(event_lines)
                        event_lines = []
                        if done:
                            done_seen = True
                            break
                        if chunk:
                            if first_chunk_at is None:
                                first_chunk_at = time.perf_counter()
                                self.logger.debug(
                                    "streaming_first_chunk_ms=%.1f",
                                    (first_chunk_at - request_started) * 1000,
                                )
                            chunk_count += 1
                            fragments.append(chunk)
                            on_chunk(chunk)
                        continue
                    if line.startswith(":"):
                        continue
                    event_lines.append(line)
                if event_lines and not done_seen:
                    chunk, done = self._parse_stream_event(event_lines)
                    if chunk:
                        if first_chunk_at is None:
                            first_chunk_at = time.perf_counter()
                            self.logger.debug(
                                "streaming_first_chunk_ms=%.1f",
                                (first_chunk_at - request_started) * 1000,
                            )
                        chunk_count += 1
                        fragments.append(chunk)
                        on_chunk(chunk)
                    done_seen = done_seen or done
        except error.HTTPError as exc:
            raw = repair_mojibake_if_needed(exc.read().decode("utf-8", errors="replace"))
            self.logger.debug("llm_response_status=%s", exc.code)
            self.logger.debug("llm_response_body=%s", self._snippet(raw))
            raise RuntimeError(
                f"HTTP error from local LLM server. Status: {exc.code}. "
                f"URL: {url}. Body: {self._snippet(raw)}"
            ) from exc
        except error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise RuntimeError(
                f"Network error while connecting to local LLM server. URL: {url}. Reason: {reason!r}."
            ) from exc
        except TimeoutError as exc:
            raise RuntimeError(
                f"Timed out while waiting for streamed response from local LLM server. URL: {url}. Timeout: {self.timeout}s."
            ) from exc
        except socket.timeout as exc:
            raise RuntimeError(
                f"Socket timeout while waiting for streamed response from local LLM server. URL: {url}. Timeout: {self.timeout}s."
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"OS/network error while calling streamed local LLM server. URL: {url}. Reason: {exc!r}."
            ) from exc

        full_response_ms = (time.perf_counter() - request_started) * 1000
        content = repair_mojibake_if_needed("".join(fragments).strip())
        self.logger.debug("streaming_chunk_count=%s", chunk_count)
        self.logger.debug("streaming_total_chars=%s", len(content))
        self.logger.debug("streaming_completed=%s", bool(content) or done_seen)
        self.logger.debug(
            "timing stage=llm_http_stream provider=%s model=%s full_response_ms=%.1f response_chars=%s",
            self.provider,
            self.model,
            full_response_ms,
            len(content),
        )
        if not content:
            raise RuntimeError("Streaming returned no assistant content chunks.")
        return self._strip_visible_thinking(content)

    def _complete_ollama(self, messages: list[dict[str, str]], temperature: float) -> str:
        return self._ollama_chat(messages, temperature)

    def _ollama_chat(self, messages: list[dict[str, str]], temperature: float) -> str:
        url = f"{self.base_url}/api/chat"
        options: dict[str, Any] = {"temperature": temperature}
        if self.ollama_num_ctx:
            options["num_ctx"] = self.ollama_num_ctx
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": options,
        }
        self.logger.debug("ollama_think=%s", payload["think"])
        self.logger.debug("ollama_num_ctx=%s", options.get("num_ctx"))
        response = self._post_json(url, payload)
        self._log_ollama_timings(response.data)
        try:
            content = repair_mojibake_if_needed(str(response.data["message"]["content"]).strip())
            return self._strip_visible_thinking(content)
        except (KeyError, TypeError) as exc:
            raise RuntimeError(
                "Ollama response JSON did not match the expected /api/chat schema. "
                "Expected top-level 'message.content'. "
                f"Status: {response.status}. Body: {self._snippet(response.body)}"
            ) from exc

    def _strip_visible_thinking(self, content: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        if "</think>" in cleaned.casefold():
            lower = cleaned.casefold()
            marker_index = lower.rfind("</think>")
            cleaned = cleaned[marker_index + len("</think>") :].strip()
        if cleaned != content:
            self.logger.debug("visible_thinking_stripped=True original_chars=%s cleaned_chars=%s", len(content), len(cleaned))
        return cleaned or content

    def _log_ollama_timings(self, data: dict[str, Any]) -> None:
        timing_keys = [
            "total_duration",
            "load_duration",
            "prompt_eval_duration",
            "eval_duration",
            "prompt_eval_count",
            "eval_count",
        ]
        values = {key: data.get(key) for key in timing_keys if key in data}
        if not values:
            return
        ms_values = {
            key: round(float(value) / 1_000_000, 1)
            for key, value in values.items()
            if key.endswith("_duration") and isinstance(value, (int, float))
        }
        count_values = {key: value for key, value in values.items() if key.endswith("_count")}
        self.logger.debug("timing stage=ollama_metrics durations_ms=%s counts=%s", ms_values, count_values)

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> JsonResponse:
        payload = repair_text_values(payload)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers = {"Content-Type": "application/json", **(headers or {})}
        req = request.Request(url, data=body, headers=request_headers, method="POST")
        self.logger.debug("llm_request_url=%s", url)
        self.logger.debug("llm_request_body=%s", self._snippet(body.decode("utf-8")))
        request_started = time.perf_counter()
        first_byte_at: float | None = None

        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                status = int(response.status)
                first_byte_at = time.perf_counter()
                raw = repair_mojibake_if_needed(response.read().decode("utf-8", errors="replace"))
                full_response_at = time.perf_counter()
        except error.HTTPError as exc:
            raw = repair_mojibake_if_needed(exc.read().decode("utf-8", errors="replace"))
            self.logger.debug("llm_response_status=%s", exc.code)
            self.logger.debug("llm_response_body=%s", self._snippet(raw))
            self.logger.debug(
                "timing stage=llm_http_error elapsed_ms=%.1f status=%s",
                (time.perf_counter() - request_started) * 1000,
                exc.code,
            )
            raise RuntimeError(
                f"HTTP error from local LLM server. Status: {exc.code}. "
                f"URL: {url}. Body: {self._snippet(raw)}"
            ) from exc
        except error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise RuntimeError(
                f"Network error while connecting to local LLM server. URL: {url}. "
                f"Reason: {reason!r}. If you use Ollama, try MIRABEL_LLM_BASE_URL=http://127.0.0.1:11434."
            ) from exc
        except TimeoutError as exc:
            raise RuntimeError(
                f"Timed out while waiting for local LLM server. URL: {url}. Timeout: {self.timeout}s."
            ) from exc
        except socket.timeout as exc:
            raise RuntimeError(
                f"Socket timeout while waiting for local LLM server. URL: {url}. Timeout: {self.timeout}s."
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"OS/network error while calling local LLM server. URL: {url}. Reason: {exc!r}."
            ) from exc

        self.logger.debug("llm_response_status=%s", status)
        self.logger.debug("llm_response_body=%s", self._snippet(raw))
        first_byte_ms = ((first_byte_at or full_response_at) - request_started) * 1000
        full_response_ms = (full_response_at - request_started) * 1000
        self.logger.debug(
            "timing stage=llm_http provider=%s model=%s first_byte_ms=%.1f full_response_ms=%.1f response_chars=%s",
            self.provider,
            self.model,
            first_byte_ms,
            full_response_ms,
            len(raw),
        )

        try:
            parse_started = time.perf_counter()
            data = repair_text_values(json.loads(raw))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Local LLM server returned invalid JSON. Status: {status}. Body: {self._snippet(raw)}"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError(
                f"Local LLM server returned JSON that is not an object. Status: {status}. Body: {self._snippet(raw)}"
            )
        self.logger.debug(
            "timing stage=llm_json_parse elapsed_ms=%.1f",
            (time.perf_counter() - parse_started) * 1000,
        )
        return JsonResponse(status=status, body=raw, data=data)

    def _parse_stream_event(self, event_lines: list[str]) -> tuple[str, bool]:
        if not event_lines:
            return "", False
        data_lines = [line[5:].lstrip() for line in event_lines if line.startswith("data:")]
        if not data_lines:
            return "", False
        payload = "\n".join(data_lines).strip()
        if payload == "[DONE]":
            return "", True
        try:
            data = repair_text_values(json.loads(payload))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Malformed streaming JSON chunk from local LLM server: {self._snippet(payload)}") from exc
        if not isinstance(data, dict):
            raise RuntimeError("Streaming event JSON was not an object.")
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "Streaming event JSON did not match expected chat/completions schema."
            ) from exc
        chunk = ""
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if isinstance(delta, dict):
            chunk = str(delta.get("content") or "")
        if not chunk and isinstance(choice, dict):
            message = choice.get("message")
            if isinstance(message, dict):
                chunk = str(message.get("content") or "")
        return repair_mojibake_if_needed(chunk), bool(choice.get("finish_reason"))

    @staticmethod
    def _snippet(text: str, limit: int = 800) -> str:
        compact = " ".join(repair_mojibake_if_needed(text).split())
        if len(compact) <= limit:
            return compact
        return compact[:limit] + "..."
