from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from app.core.application import MirabelApplication
from app.memory.schemas import ChatMessage
from app.ui.stream_renderer import build_render_plan, chunk_text, smooth_stream_chunk
from app.voice.recording import PushToTalkRecorder
from app.voice.stt import WhisperSTT
from app.voice.tts import RoutedTTS, StreamingSentenceSpeaker


class DesktopApp:
    def __init__(self, application: MirabelApplication) -> None:
        self.application = application
        self.result_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.viewing_session_id: str | None = None
        self.last_assistant_reply = ""
        self.request_started_at = 0.0
        self.pending_render_chunks: list[str] = []
        self.pending_render_index = 0
        self.render_started_at = 0.0
        self.active_render_plan = build_render_plan(application.settings, interactive=True)
        self.streaming_reply_active = False
        self.chunk_rendered_count = 0
        self.voice_recorder = PushToTalkRecorder(sample_rate=application.settings.voice_sample_rate)
        self.voice_stt = WhisperSTT(
            application.settings.voice_stt_model,
            application.settings.voice_stt_device,
            application.settings.voice_stt_compute_type,
            application.settings.voice_stt_language,
            application.logger,
        )
        self.voice_tts = RoutedTTS(application.settings, application.logger)
        self.voice_recording = False
        self.active_voice_speaker: StreamingSentenceSpeaker | None = None

        self.root = tk.Tk()
        self.root.title("Mirabel")
        self.root.geometry("1040x700")
        self.root.minsize(820, 560)
        self.root.configure(bg="#f4f1ec")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._configure_styles()
        self._build_layout()
        self._build_context_menus()
        self._refresh_sessions()
        self._set_status("Ready")
        self.input_text.focus_set()
        self.voice_tts.preload_default_async()
        self.root.after(120, self._poll_results)

    def run(self) -> None:
        self.root.mainloop()

    def _configure_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Root.TFrame", background="#f4f1ec")
        style.configure("Sidebar.TFrame", background="#e8e1d7")
        style.configure("Header.TLabel", background="#f4f1ec", foreground="#252321", font=("Segoe UI", 17, "bold"))
        style.configure("Subtle.TLabel", background="#f4f1ec", foreground="#6d665d", font=("Segoe UI", 9))
        style.configure("SideSubtle.TLabel", background="#e8e1d7", foreground="#6d665d", font=("Segoe UI", 9))
        style.configure("Status.TLabel", background="#f4f1ec", foreground="#49665f", font=("Segoe UI", 9))
        style.configure("Send.TButton", padding=(16, 9), font=("Segoe UI", 10))
        style.configure("Side.TButton", padding=(10, 7), font=("Segoe UI", 9))

    def _build_layout(self) -> None:
        root_frame = ttk.Frame(self.root, style="Root.TFrame")
        root_frame.pack(fill=tk.BOTH, expand=True)
        root_frame.columnconfigure(1, weight=1)
        root_frame.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(root_frame, style="Sidebar.TFrame", width=260)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.rowconfigure(6, weight=1)

        ttk.Label(sidebar, text="Mirabel", background="#e8e1d7", foreground="#252321", font=("Segoe UI", 16, "bold")).grid(
            row=0, column=0, padx=18, pady=(20, 4), sticky="w"
        )
        ttk.Label(sidebar, text="Локальный текстовый ассистент", style="SideSubtle.TLabel").grid(
            row=1, column=0, padx=18, pady=(0, 14), sticky="w"
        )

        ttk.Button(sidebar, text="New chat", style="Side.TButton", command=self._new_chat).grid(
            row=2, column=0, padx=16, pady=(0, 12), sticky="ew"
        )
        ttk.Button(sidebar, text="Memory", style="Side.TButton", command=self._open_memory_inspector).grid(
            row=3, column=0, padx=16, pady=(0, 14), sticky="ew"
        )
        ttk.Button(sidebar, text="Delete chat", style="Side.TButton", command=self._delete_selected_session).grid(
            row=4, column=0, padx=16, pady=(0, 14), sticky="ew"
        )
        ttk.Label(sidebar, text="Sessions", background="#e8e1d7", foreground="#5d554d", font=("Segoe UI", 9, "bold")).grid(
            row=5, column=0, padx=18, pady=(0, 6), sticky="w"
        )

        self.session_list = tk.Listbox(
            sidebar,
            bg="#eee8df",
            fg="#2d2b28",
            selectbackground="#cfc5b8",
            selectforeground="#1f1f1f",
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=1,
            highlightbackground="#d8d0c5",
            highlightcolor="#b9afa2",
            activestyle="none",
            font=("Segoe UI", 9),
        )
        self.session_list.grid(row=6, column=0, padx=14, pady=6, sticky="nsew")
        self.session_list.bind("<<ListboxSelect>>", self._show_selected_session)
        self.session_list.bind("<Delete>", self._delete_selected_session_event)

        self.session_status = ttk.Label(sidebar, text="", background="#e8e1d7", foreground="#6d665d", font=("Segoe UI", 8), wraplength=210)
        self.session_status.grid(row=7, column=0, padx=18, pady=(8, 18), sticky="w")

        main = ttk.Frame(root_frame, style="Root.TFrame")
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)

        header = ttk.Frame(main, style="Root.TFrame")
        header.grid(row=0, column=0, sticky="ew", padx=26, pady=(20, 10))
        header.columnconfigure(0, weight=1)

        self.title_label = ttk.Label(header, text="Chat", style="Header.TLabel")
        self.title_label.grid(row=0, column=0, sticky="w")
        model = self.application.state.metadata.get("model", "")
        provider = self.application.state.metadata.get("provider", "")
        self.model_label = ttk.Label(header, text=f"{provider} · {model}", style="Subtle.TLabel")
        self.model_label.grid(row=1, column=0, sticky="w")

        self.status_label = ttk.Label(header, text="", style="Status.TLabel")
        self.status_label.grid(row=0, column=1, sticky="e")
        self.copy_last_button = ttk.Button(header, text="Copy last reply", style="Side.TButton", command=self._copy_last_reply)
        self.copy_last_button.grid(row=1, column=1, pady=(4, 0), sticky="e")

        chat_frame = ttk.Frame(main, style="Root.TFrame")
        chat_frame.grid(row=1, column=0, sticky="nsew", padx=26, pady=8)
        chat_frame.columnconfigure(0, weight=1)
        chat_frame.rowconfigure(0, weight=1)

        self.chat_text = tk.Text(
            chat_frame,
            wrap=tk.WORD,
            bg="#fffdf9",
            fg="#262421",
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=1,
            highlightbackground="#d9d0c6",
            highlightcolor="#b9afa2",
            padx=22,
            pady=18,
            font=("Segoe UI", 10),
            spacing1=4,
            spacing2=2,
            spacing3=12,
        )
        self.chat_text.grid(row=0, column=0, sticky="nsew")
        self.chat_text.configure(state=tk.DISABLED)
        self.chat_text.tag_configure("user", foreground="#19463b", font=("Segoe UI", 10, "bold"), spacing1=10)
        self.chat_text.tag_configure("assistant", foreground="#653f39", font=("Segoe UI", 10, "bold"), spacing1=10)
        self.chat_text.tag_configure("body", foreground="#262421", font=("Segoe UI", 10), lmargin1=10, lmargin2=10, rmargin=20)
        self.chat_text.tag_configure("system", foreground="#756d64", font=("Segoe UI", 9, "italic"), lmargin1=10, lmargin2=10)

        scrollbar = ttk.Scrollbar(chat_frame, command=self.chat_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.chat_text.configure(yscrollcommand=scrollbar.set)

        input_frame = ttk.Frame(main, style="Root.TFrame")
        input_frame.grid(row=2, column=0, sticky="ew", padx=26, pady=(8, 22))
        input_frame.columnconfigure(0, weight=1)

        self.input_text = tk.Text(
            input_frame,
            height=3,
            wrap=tk.WORD,
            bg="#fffdf9",
            fg="#262421",
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=1,
            highlightbackground="#d9d0c6",
            highlightcolor="#b9afa2",
            padx=13,
            pady=10,
            font=("Segoe UI", 10),
            undo=True,
        )
        self.input_text.grid(row=0, column=0, sticky="ew")
        self._bind_input_keys()

        self.send_button = ttk.Button(input_frame, text="Send", style="Send.TButton", command=self._send_message)
        self.send_button.grid(row=0, column=1, padx=(10, 0), sticky="ns")
        self.voice_button = ttk.Button(input_frame, text="Hold to talk", style="Send.TButton")
        self.voice_button.grid(row=0, column=2, padx=(8, 0), sticky="ns")
        self.voice_button.bind("<ButtonPress-1>", self._voice_press)
        self.voice_button.bind("<ButtonRelease-1>", self._voice_release)
        self.stop_voice_button = ttk.Button(input_frame, text="Stop voice", style="Send.TButton", command=self._stop_voice)
        self.stop_voice_button.grid(row=0, column=3, padx=(8, 0), sticky="ns")
        self.test_voice_button = ttk.Button(input_frame, text="Test sound", style="Send.TButton", command=self._test_voice_output)
        self.test_voice_button.grid(row=0, column=4, padx=(8, 0), sticky="ns")

        ttk.Label(input_frame, text="Enter — send, Shift+Enter — new line, Ctrl+V — paste. Voice is push-to-talk only.", style="Subtle.TLabel").grid(
            row=1, column=0, columnspan=5, sticky="w", pady=(7, 0)
        )

        self._render_active_chat()

    def _bind_input_keys(self) -> None:
        self.input_text.bind("<Return>", self._send_from_event)
        self.input_text.bind("<Shift-Return>", self._newline_from_event)
        self.input_text.bind("<Control-Return>", self._send_from_event)
        self.input_text.bind("<Control-a>", self._select_all_input)
        self.input_text.bind("<Control-A>", self._select_all_input)
        self.input_text.bind("<Control-v>", self._paste_into_input)
        self.input_text.bind("<Control-V>", self._paste_into_input)
        self.input_text.bind("<Control-KeyPress>", self._input_control_keypress)
        self.input_text.bind("<<Paste>>", self._paste_into_input)

    def _build_context_menus(self) -> None:
        self.session_menu = tk.Menu(self.root, tearoff=False)
        self.session_menu.add_command(label="Delete chat", command=self._delete_selected_session)
        self.session_list.bind("<Button-3>", lambda event: self._show_session_menu(event))

        self.input_menu = tk.Menu(self.root, tearoff=False)
        self.input_menu.add_command(label="Paste", command=lambda: self._paste_text_widget(self.input_text))
        self.input_menu.add_command(label="Copy", command=lambda: self._copy_text_widget_selection(self.input_text))
        self.input_menu.add_command(label="Select all", command=lambda: self._select_all_text_widget(self.input_text))
        self.input_text.bind("<Button-3>", lambda event: self._show_menu(event, self.input_menu))

        self.chat_menu = tk.Menu(self.root, tearoff=False)
        self.chat_menu.add_command(label="Copy selection", command=lambda: self._copy_text_widget_selection(self.chat_text))
        self.chat_menu.add_command(label="Copy last reply", command=self._copy_last_reply)
        self.chat_menu.add_command(label="Select all", command=lambda: self._select_all_text_widget(self.chat_text))
        self.chat_text.bind("<Button-3>", lambda event: self._show_menu(event, self.chat_menu))
        self.chat_text.bind("<Control-c>", lambda event: self._copy_selection_event(event, self.chat_text))
        self.chat_text.bind("<Control-C>", lambda event: self._copy_selection_event(event, self.chat_text))
        self.chat_text.bind("<Control-KeyPress>", self._chat_control_keypress)

    def _send_from_event(self, event: tk.Event) -> str | None:
        # Ctrl+V can arrive as a Return-like key event on some layouts; only plain Enter sends.
        if getattr(event, "state", 0) & 0x0004:
            return None
        self._send_message()
        return "break"

    @staticmethod
    def _newline_from_event(_event: tk.Event) -> None:
        return None

    def _paste_into_input(self, _event: tk.Event | None = None) -> str:
        self._paste_text_widget(self.input_text)
        return "break"

    def _select_all_input(self, _event: tk.Event) -> str:
        self._select_all_text_widget(self.input_text)
        return "break"

    def _input_control_keypress(self, event: tk.Event) -> str | None:
        key = str(getattr(event, "keysym", "")).lower()
        keycode = int(getattr(event, "keycode", 0))
        if key in {"v", "м"} or keycode == 86:
            return self._paste_into_input(event)
        if key in {"a", "ф"} or keycode == 65:
            return self._select_all_input(event)
        if key in {"c", "с"} or keycode == 67:
            return self._copy_selection_event(event, self.input_text)
        return None

    def _chat_control_keypress(self, event: tk.Event) -> str | None:
        key = str(getattr(event, "keysym", "")).lower()
        keycode = int(getattr(event, "keycode", 0))
        if key in {"c", "с"} or keycode == 67:
            return self._copy_selection_event(event, self.chat_text)
        if key in {"a", "ф"} or keycode == 65:
            self._select_all_text_widget(self.chat_text)
            return "break"
        return None

    def _send_message(self) -> None:
        text = self.input_text.get("1.0", tk.END).strip()
        if not text or self.application.state.is_busy:
            return
        self.application.logger.debug("timing stage=ui_send_start input_chars=%s", len(text))
        self._ensure_active_chat_visible()
        self.input_text.delete("1.0", tk.END)
        self._append_message("You", text, "user")
        self._set_busy(True)
        self.request_started_at = time.perf_counter()
        worker = threading.Thread(target=self._send_worker, args=(text,), daemon=True)
        worker.start()
        self.application.logger.debug(
            "timing stage=ui_dispatch elapsed_ms=%.1f",
            (time.perf_counter() - self.request_started_at) * 1000,
        )

    def _send_worker(self, text: str) -> None:
        try:
            worker_started = time.perf_counter()
            self.application.logger.debug("timing stage=ui_worker_start")
            reply = self.application.send_message(text, on_chunk=lambda chunk: self.result_queue.put(("chunk", chunk)))
            self.application.logger.debug(
                "timing stage=ui_worker_done elapsed_ms=%.1f reply_chars=%s",
                (time.perf_counter() - worker_started) * 1000,
                len(reply),
            )
            self.result_queue.put(("reply", reply))
        except Exception as exc:
            self.result_queue.put(("error", str(exc)))

    def _poll_results(self) -> None:
        try:
            while True:
                kind, payload = self.result_queue.get_nowait()
                if kind == "chunk":
                    self._append_stream_chunk(payload)
                    continue
                if kind == "voice_text":
                    self._append_message("You", payload, "user")
                    continue
                if kind == "voice_status":
                    self._set_status(payload)
                    continue
                if kind == "reply":
                    elapsed = time.perf_counter() - self.request_started_at if self.request_started_at else 0.0
                    self.application.logger.debug(
                        "timing stage=ui_reply_render_start total_wait_ms=%.1f",
                        elapsed * 1000,
                    )
                    self.last_assistant_reply = payload
                    self._append_message("Mirabel", payload, "assistant")
                    self._append_system_message(f"Ответ сгенерирован за {elapsed:.1f} с.")
                    self._refresh_sessions()
                    self._set_status(f"Ready · {elapsed:.1f}s")
                    self.application.logger.debug(
                        "timing stage=ui_reply_render_done total_elapsed_ms=%.1f",
                        (time.perf_counter() - self.request_started_at) * 1000 if self.request_started_at else 0.0,
                    )
                else:
                    self._append_system_message(f"Не получилось отправить: {payload}")
                    self._set_status("Error")
                self._set_busy(False, keep_status=kind == "reply")
                self.input_text.focus_set()
        except queue.Empty:
            pass
        self.root.after(120, self._poll_results)

    def _append_message(self, speaker: str, content: str, tag: str) -> None:
        if speaker == "Mirabel" and tag == "assistant" and self.streaming_reply_active:
            self._finish_stream_reply()
            return

        if speaker == "Mirabel" and tag == "assistant":
            self.application.logger.debug("streaming_supported=%s", False)
            self.application.logger.debug("streaming_enabled=%s", self.active_render_plan.enabled)
            self.application.logger.debug("streaming_mode=%s", self.active_render_plan.mode)
            if (
                self.active_render_plan.enabled
                and self.active_render_plan.mode != "disabled"
                and len(content) >= self.active_render_plan.min_chars
            ):
                chunks = chunk_text(content, self.active_render_plan.chunk_chars)
                started = time.perf_counter()
                self.chat_text.configure(state=tk.NORMAL)
                self.chat_text.insert(tk.END, f"{speaker}\n", tag)
                for chunk in chunks:
                    self.chat_text.insert(tk.END, chunk, "body")
                    self.chat_text.see(tk.END)
                    self.chat_text.update_idletasks()
                    if self.active_render_plan.delay_ms > 0:
                        self.root.after(self.active_render_plan.delay_ms)
                        self.root.update()
                self.chat_text.insert(tk.END, "\n\n", "body")
                self.chat_text.configure(state=tk.DISABLED)
                self.chat_text.see(tk.END)
                self.application.logger.debug("stream_render_chunk_count=%s", len(chunks))
                self.application.logger.debug("stream_render_total_chars=%s", len(content))
                self.application.logger.debug(
                    "stream_render_elapsed_ms=%.1f",
                    (time.perf_counter() - started) * 1000,
                )
                return

        self.chat_text.configure(state=tk.NORMAL)
        self.chat_text.insert(tk.END, f"{speaker}\n", tag)
        self.chat_text.insert(tk.END, f"{content}\n\n", "body")
        self.chat_text.configure(state=tk.DISABLED)
        self.chat_text.see(tk.END)

    def _append_stream_chunk(self, chunk: str) -> None:
        if not chunk:
            return
        self.application.logger.debug("streaming_supported=%s", True)
        self.application.logger.debug("streaming_enabled=%s", True)
        self.application.logger.debug("streaming_mode=%s", "real")
        if not self.streaming_reply_active:
            self.streaming_reply_active = True
            self.chunk_rendered_count = 0
            self.render_started_at = time.perf_counter()
            self.chat_text.configure(state=tk.NORMAL)
            self.chat_text.insert(tk.END, "Mirabel\n", "assistant")
            self.chat_text.configure(state=tk.DISABLED)
            self.application.logger.debug("first_chunk_received=True")
        pieces = smooth_stream_chunk(chunk, max(6, self.active_render_plan.chunk_chars // 2))
        self.chat_text.configure(state=tk.NORMAL)
        for piece in pieces:
            self.chat_text.insert(tk.END, piece, "body")
            self.chat_text.see(tk.END)
            self.chat_text.update_idletasks()
            self.chunk_rendered_count += 1
            if self.active_render_plan.delay_ms > 0:
                self.root.after(self.active_render_plan.delay_ms)
                self.root.update()
        self.chat_text.configure(state=tk.DISABLED)
        self.application.logger.debug("chunk_rendered_count=%s", self.chunk_rendered_count)

    def _finish_stream_reply(self) -> None:
        self.chat_text.configure(state=tk.NORMAL)
        self.chat_text.insert(tk.END, "\n\n", "body")
        self.chat_text.configure(state=tk.DISABLED)
        self.chat_text.see(tk.END)
        if self.render_started_at:
            self.application.logger.debug(
                "stream_render_elapsed_ms=%.1f",
                (time.perf_counter() - self.render_started_at) * 1000,
            )
        self.application.logger.debug("final_reply_rendered_after_stream=True")
        self.streaming_reply_active = False

    def _append_system_message(self, content: str) -> None:
        self.chat_text.configure(state=tk.NORMAL)
        self.chat_text.insert(tk.END, f"{content}\n\n", "system")
        self.chat_text.configure(state=tk.DISABLED)
        self.chat_text.see(tk.END)

    def _set_busy(self, busy: bool, keep_status: bool = False) -> None:
        state = tk.DISABLED if busy else tk.NORMAL
        self.input_text.configure(state=state)
        self.send_button.configure(state=state)
        self.voice_button.configure(state=state)
        self.stop_voice_button.configure(state=tk.NORMAL)
        self.test_voice_button.configure(state=tk.NORMAL)
        if not keep_status:
            self._set_status("Thinking..." if busy else "Ready")

    def _voice_press(self, _event: tk.Event) -> str:
        if self.application.state.is_busy or self.voice_recording or not self.application.settings.voice_enabled:
            return "break"
        ok, reason = self.voice_recorder.available()
        if not ok:
            self._set_status(reason)
            return "break"
        try:
            self._ensure_active_chat_visible()
            self.voice_recorder.start()
        except Exception as exc:
            self._set_status(f"Voice record failed: {exc}")
            return "break"
        self.voice_recording = True
        self.voice_button.configure(text="Recording...")
        self._set_status("Recording while button is held...")
        self.application.logger.debug("voice_recording_started=True")
        return "break"

    def _voice_release(self, _event: tk.Event) -> str:
        if not self.voice_recording:
            return "break"
        self.voice_recording = False
        self.voice_button.configure(text="Hold to talk")
        try:
            audio_path = self.voice_recorder.stop_to_wav()
        except Exception as exc:
            self._set_status(f"Voice record failed: {exc}")
            return "break"
        if audio_path is None:
            self._set_status("No voice captured")
            return "break"
        self._set_busy(True)
        self._set_status("Transcribing...")
        threading.Thread(target=self._voice_worker, args=(audio_path,), daemon=True).start()
        return "break"

    def _stop_voice(self) -> None:
        if self.voice_recording:
            self.voice_recording = False
            self.voice_recorder.cancel()
            self.voice_button.configure(text="Hold to talk")
        if self.active_voice_speaker is not None:
            self.active_voice_speaker.cancel()
            self.active_voice_speaker = None
        self.voice_tts.stop()
        self._set_status("Voice stopped")

    def _test_voice_output(self) -> None:
        self._set_status("Testing sound...")
        threading.Thread(target=self._test_voice_output_worker, daemon=True).start()

    def _test_voice_output_worker(self) -> None:
        try:
            self.voice_tts.test_output()
            self.result_queue.put(("voice_status", "Sound test finished"))
        except Exception as exc:
            self.result_queue.put(("voice_status", f"Sound test failed: {exc}"))

    def _voice_worker(self, audio_path) -> None:
        speaker: StreamingSentenceSpeaker | None = None
        chunk_seen = False
        try:
            text = self.voice_stt.transcribe(audio_path)
            if not text:
                self.result_queue.put(("error", "Speech was empty or not recognized."))
                return
            self.result_queue.put(("voice_text", text))
            self.request_started_at = time.perf_counter()
            if not self.voice_tts.is_ready_for_text(text):
                selected_backend, detected_lang = self.voice_tts.selected_backend_for_text(text)
                voice_label = "Russian" if detected_lang == "ru" else "English"
                self.result_queue.put(("voice_status", f"Loading {voice_label} voice ({selected_backend})..."))
            speaker = StreamingSentenceSpeaker(self.voice_tts)
            self.active_voice_speaker = speaker
            speaker.start()

            def _on_chunk(chunk: str) -> None:
                nonlocal chunk_seen
                chunk_seen = True
                self.result_queue.put(("chunk", chunk))
                if speaker is not None:
                    speaker.push_text(chunk)

            reply = self.application.send_message(text, on_chunk=_on_chunk)
            if not chunk_seen:
                self.result_queue.put(("reply", reply))
            if speaker is not None:
                speaker.finish(reply)
                self.active_voice_speaker = None
            if chunk_seen:
                self.result_queue.put(("reply", reply))
        except Exception as exc:
            if speaker is not None:
                speaker.cancel()
                self.active_voice_speaker = None
            self.result_queue.put(("error", str(exc)))
        finally:
            try:
                audio_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _set_status(self, status: str) -> None:
        self.status_label.configure(text=status)

    def _copy_last_reply(self) -> None:
        if not self.last_assistant_reply:
            self._set_status("No assistant reply yet")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self.last_assistant_reply)
        self._set_status("Last reply copied")

    def _copy_text_widget_selection(self, widget: tk.Text) -> None:
        try:
            selected = widget.get(tk.SEL_FIRST, tk.SEL_LAST)
        except tk.TclError:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(selected)
        self._set_status("Copied")

    def _copy_selection_event(self, _event: tk.Event, widget: tk.Text) -> str:
        self._copy_text_widget_selection(widget)
        return "break"

    def _select_all_event(self, _event: tk.Event, widget: tk.Text) -> str:
        self._select_all_text_widget(widget)
        return "break"

    def _copy_text_widget_all(self, widget: tk.Text) -> None:
        content = widget.get("1.0", tk.END).strip()
        if not content:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self._set_status("Copied")

    def _copy_inspector_tab(self, notebook: ttk.Notebook) -> None:
        selected = notebook.nametowidget(notebook.select())
        if isinstance(selected, tk.Text):
            self._copy_text_widget_all(selected)

    def _paste_text_widget(self, widget: tk.Text) -> None:
        if widget is self.chat_text:
            return
        try:
            text = self.root.clipboard_get()
        except tk.TclError:
            return
        try:
            widget.delete(tk.SEL_FIRST, tk.SEL_LAST)
        except tk.TclError:
            pass
        widget.insert(tk.INSERT, text)
        widget.focus_set()

    @staticmethod
    def _select_all_text_widget(widget: tk.Text) -> None:
        widget.tag_add(tk.SEL, "1.0", tk.END)
        widget.mark_set(tk.INSERT, "1.0")
        widget.see(tk.INSERT)

    @staticmethod
    def _show_menu(event: tk.Event, menu: tk.Menu) -> str:
        menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def _refresh_sessions(self) -> None:
        self.sessions = self.application.list_sessions()
        self.session_list.delete(0, tk.END)
        active_id = self.application.state.active_session_id
        for index, session in enumerate(self.sessions):
            marker = "● " if session.session_id == active_id else "  "
            label = f"{marker}{self._safe_session_title(session.preview)}  ·  {session.message_count}"
            self.session_list.insert(tk.END, label)
            if session.session_id == active_id and self.viewing_session_id is None:
                self.session_list.selection_clear(0, tk.END)
                self.session_list.selection_set(index)
        self.session_status.configure(text=f"{len(self.sessions)} local sessions · current session marked with ●")

    def _delete_selected_session_event(self, _event: tk.Event) -> str:
        self._delete_selected_session()
        return "break"

    def _show_session_menu(self, event: tk.Event) -> str:
        nearest = self.session_list.nearest(event.y)
        if nearest >= 0:
            self.session_list.selection_clear(0, tk.END)
            self.session_list.selection_set(nearest)
        return self._show_menu(event, self.session_menu)

    def _delete_selected_session(self) -> None:
        selection = self.session_list.curselection()
        if not selection:
            self._set_status("Select a saved chat first")
            return
        session = self.sessions[selection[0]]
        if session.session_id == self.application.state.active_session_id:
            self._set_status("Active chat can't be deleted. Start a new chat first.")
            return
        title = self._safe_session_title(session.preview)
        confirmed = messagebox.askyesno(
            "Delete chat",
            f"Delete this saved chat?\n\n{title}\n\nThis removes its conversation, summary, and diary files.",
            parent=self.root,
        )
        if not confirmed:
            return
        try:
            self.application.delete_session(session.session_id)
        except Exception as exc:
            self._append_system_message(f"Не получилось удалить чат: {exc}")
            self._set_status("Delete failed")
            return
        if self.viewing_session_id == session.session_id:
            self.viewing_session_id = None
            self._render_active_chat()
        self._refresh_sessions()
        self._set_status("Chat deleted")
        self.input_text.focus_set()

    def _open_memory_inspector(self) -> None:
        data = self.application.get_memory_inspector_data()
        window = tk.Toplevel(self.root)
        window.title("Mirabel Memory Inspector")
        window.geometry("860x560")
        window.minsize(620, 420)
        window.configure(bg="#f4f1ec")

        header = ttk.Frame(window, style="Root.TFrame")
        header.pack(fill=tk.X, padx=18, pady=(12, 6))
        ttk.Label(header, text="Memory Inspector", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Durable memory is long-term context. Diary is session-level context, not durable truth.",
            style="Subtle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        actions = ttk.Frame(window, style="Root.TFrame")
        actions.pack(fill=tk.X, padx=18, pady=(0, 8))

        notebook = ttk.Notebook(window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=18, pady=(4, 14))

        durable_text = self._make_inspector_text(notebook)
        diary_text = self._make_inspector_text(notebook)
        notebook.add(durable_text, text="Durable memory")
        notebook.add(diary_text, text="Diary entries")

        self._fill_inspector_text(durable_text, self._format_durable_memory(data))
        self._fill_inspector_text(diary_text, self._format_diary_entries(data))

        ttk.Button(
            actions,
            text="Copy current tab",
            style="Side.TButton",
            command=lambda: self._copy_inspector_tab(notebook),
        ).pack(side=tk.RIGHT)
        ttk.Button(
            actions,
            text="Copy durable memory",
            style="Side.TButton",
            command=lambda: self._copy_text_widget_all(durable_text),
        ).pack(side=tk.RIGHT, padx=(0, 8))
        ttk.Button(
            actions,
            text="Copy diary",
            style="Side.TButton",
            command=lambda: self._copy_text_widget_all(diary_text),
        ).pack(side=tk.RIGHT, padx=(0, 8))

    def _make_inspector_text(self, parent: tk.Widget) -> tk.Text:
        text = tk.Text(
            parent,
            wrap=tk.WORD,
            bg="#fffdf9",
            fg="#262421",
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=1,
            highlightbackground="#d9d0c6",
            padx=18,
            pady=16,
            font=("Segoe UI", 10),
            spacing1=3,
            spacing3=8,
        )
        text.tag_configure("heading", foreground="#19463b", font=("Segoe UI", 11, "bold"))
        text.tag_configure("meta", foreground="#756d64", font=("Segoe UI", 8))
        text.tag_configure("body", foreground="#262421", font=("Segoe UI", 10), lmargin1=12, lmargin2=12)
        text.bind("<Control-c>", lambda event: self._copy_selection_event(event, text))
        text.bind("<Control-C>", lambda event: self._copy_selection_event(event, text))
        text.bind("<Control-a>", lambda event: self._select_all_event(event, text))
        text.bind("<Control-A>", lambda event: self._select_all_event(event, text))
        menu = tk.Menu(text, tearoff=False)
        menu.add_command(label="Copy selection", command=lambda: self._copy_text_widget_selection(text))
        menu.add_command(label="Copy all", command=lambda: self._copy_text_widget_all(text))
        menu.add_command(label="Select all", command=lambda: self._select_all_text_widget(text))
        text.bind("<Button-3>", lambda event: self._show_menu(event, menu))
        return text

    @staticmethod
    def _fill_inspector_text(text: tk.Text, lines: list[tuple[str, str]]) -> None:
        text.configure(state=tk.NORMAL)
        text.delete("1.0", tk.END)
        for value, tag in lines:
            text.insert(tk.END, value, tag)
        text.configure(state=tk.DISABLED)

    @staticmethod
    def _format_durable_memory(data: dict[str, object]) -> list[tuple[str, str]]:
        groups = data.get("durable_memory", {})
        if not isinstance(groups, dict):
            return [("No durable memory data available.\n", "body")]
        lines: list[tuple[str, str]] = []
        total = sum(len(items) for items in groups.values() if isinstance(items, list))
        lines.append((f"Durable memory ({total} items)\n\n", "heading"))
        for group_name, items in groups.items():
            if not isinstance(items, list):
                continue
            lines.append((f"{str(group_name).title()}\n", "heading"))
            if not items:
                lines.append(("  No items.\n\n", "meta"))
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                content = str(item.get("content") or "").strip()
                item_type = str(item.get("type") or "")
                source = str(item.get("source") or "unknown")
                timestamp = str(item.get("timestamp") or "")
                confidence = item.get("confidence", "")
                explicitness = str(item.get("explicitness") or "")
                lines.append((f"  - {content}\n", "body"))
                lines.append(
                    (
                        f"    type={item_type} · confidence={confidence} · explicitness={explicitness} · source={source} · {timestamp}\n",
                        "meta",
                    )
                )
            lines.append(("\n", "body"))
        return lines

    @staticmethod
    def _format_diary_entries(data: dict[str, object]) -> list[tuple[str, str]]:
        entries = data.get("diary_entries", [])
        if not isinstance(entries, list):
            return [("No diary data available.\n", "body")]
        lines: list[tuple[str, str]] = [(f"Diary entries ({len(entries)} recent)\n\n", "heading")]
        if not entries:
            lines.append(("No diary entries yet. They appear after sessions are closed and processed.\n", "body"))
            return lines
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            session_id = str(entry.get("session_id") or "unknown")
            timestamp = str(entry.get("timestamp") or "")
            summary = str(entry.get("summary") or "").strip()
            lines.append((f"Session {session_id}\n", "heading"))
            lines.append((f"  {timestamp}\n", "meta"))
            lines.append((f"  {summary or 'No summary.'}\n", "body"))
            for label, key in [
                ("Mattered", "mattered"),
                ("User cared about", "user_cared_about"),
                ("Constraints reaffirmed", "constraints_reaffirmed"),
                ("Changed", "changed"),
                ("Unresolved", "unresolved"),
            ]:
                values = entry.get(key, [])
                if isinstance(values, list) and values:
                    lines.append((f"  {label}: " + "; ".join(str(value) for value in values[:4]) + "\n", "meta"))
            lines.append(("\n", "body"))
        return lines

    @staticmethod
    def _safe_session_title(preview: str) -> str:
        cleaned = " ".join((preview or "Empty session").split())
        if not cleaned or cleaned == "Empty session":
            return "Empty session"
        if len(cleaned) > 34:
            return cleaned[:31] + "..."
        return cleaned

    def _new_chat(self) -> None:
        if self.application.state.is_busy:
            return
        try:
            had_history = bool(self.application.history)
            self.application.start_new_session()
        except Exception as exc:
            self._append_system_message(f"Session save warning: {exc}")
            return
        self.viewing_session_id = None
        self.last_assistant_reply = ""
        self._render_active_chat()
        self._refresh_sessions()
        if had_history:
            self._set_status("New chat ready · previous session is saving")
        self.input_text.focus_set()

    def _show_selected_session(self, _event: tk.Event) -> None:
        selection = self.session_list.curselection()
        if not selection:
            return
        session = self.sessions[selection[0]]
        self.viewing_session_id = session.session_id
        messages = self.application.load_session_messages(session.session_id)
        self._render_history_preview(session.session_id, messages)
        self.input_text.focus_set()

    def _ensure_active_chat_visible(self) -> None:
        if self.viewing_session_id is not None:
            self.viewing_session_id = None
            self._render_active_chat()

    def _render_active_chat(self) -> None:
        self.title_label.configure(text="Chat")
        self.chat_text.configure(state=tk.NORMAL)
        self.chat_text.delete("1.0", tk.END)
        if not self.application.history:
            self.chat_text.insert(tk.END, "Mirabel\n", "assistant")
            self.chat_text.insert(
                tk.END,
                "Привет. Напиши, что разобрать дальше: мысль, решение или кусок проекта.\n\n",
                "body",
            )
        else:
            for message in self.application.history:
                speaker = "You" if message.role == "user" else "Mirabel"
                tag = "user" if message.role == "user" else "assistant"
                self.chat_text.insert(tk.END, f"{speaker}\n", tag)
                self.chat_text.insert(tk.END, f"{message.content}\n\n", "body")
        self.chat_text.configure(state=tk.DISABLED)
        self.chat_text.see(tk.END)

    def _render_history_preview(self, session_id: str, messages: list[ChatMessage]) -> None:
        self.title_label.configure(text="Session preview")
        self.chat_text.configure(state=tk.NORMAL)
        self.chat_text.delete("1.0", tk.END)
        self.chat_text.insert(tk.END, f"Preview: {session_id}\n", "system")
        self.chat_text.insert(tk.END, "Начнёшь писать — я верну тебя в текущий активный чат.\n\n", "system")
        if not messages:
            self.chat_text.insert(tk.END, "В этой сессии нет сообщений или файл повреждён.\n\n", "system")
        for message in messages:
            speaker = "You" if message.role == "user" else "Mirabel"
            tag = "user" if message.role == "user" else "assistant"
            self.chat_text.insert(tk.END, f"{speaker}\n", tag)
            self.chat_text.insert(tk.END, f"{message.content}\n\n", "body")
        self.chat_text.configure(state=tk.DISABLED)
        self.chat_text.see(tk.END)

    def _on_close(self) -> None:
        self._set_status("Saving...")
        self._stop_voice()
        try:
            self.application.close_session()
        except Exception as exc:
            self._append_system_message(f"Session save warning: {exc}")
        self.root.destroy()
