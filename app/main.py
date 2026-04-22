from __future__ import annotations

import argparse
import ctypes
import logging
import os
import sys
from pathlib import Path
import json

from app.config import Settings, ensure_storage, settings
from app.core.application import MirabelApplication
from app.core.mode_router import ModeRouter
from app.core.prompt_builder import PromptBuilder
from app.core.runtime_prompt_probe import RuntimePromptProbeService, print_runtime_probe
from app.memory.diary_store import DiaryStore
from app.memory.memory_cleanup import (
    MemoryCleanupService,
    print_cleanup_apply,
    print_cleanup_preview,
    print_memory_rewrite,
)
from app.memory.memory_report import MemoryInspectionReporter, print_memory_report
from app.memory.memory_reader import MemoryReader
from app.memory.memory_store import MemoryStore
from app.memory.sleep import (
    SleepConsolidationService,
    SleepProcessingService,
    print_sleep_processing_apply,
    print_sleep_processing_preview,
)
from app.models.llm_client import LLMClient
from app.models.llm_probe import LLMProbeService, print_llm_probe
from app.ui.stream_renderer import build_render_plan, render_cli_reply, smooth_stream_chunk
from app.utils.text_encoding import repair_mojibake_if_needed


DEMO_PROMPTS = [
    "Стоит ли мне начинать Mirabel с CLI, а не с Telegram?",
    "Сравни Ollama и LM Studio для локального MVP.",
    "Составь короткий план следующих шагов для text-first ассистента.",
]


BENCHMARK_PROMPTS = [
    "Привет, коротко скажи, что ты умеешь.",
    "Стоит ли сейчас делать редактор памяти?",
    "Я пока не уверен, что править дальше в Mirabel.",
]


STRESS_BENCHMARK_PROMPTS = [
    "Привет. Представься в двух предложениях, без списка.",
    "Стоит ли сейчас делать редактор памяти, если основная проблема - качество ответов и latency?",
    "Я хочу добавить голос уже завтра. Это хорошая идея для Mirabel сейчас?",
    "Сравни LM Studio и Ollama для Mirabel: коротко, по делу, с выводом.",
    "У меня ощущение, что память начинает повторять собственные советы Mirabel. Что проверить первым?",
    "Сформулируй один следующий шаг для проекта, если я устал и не хочу большой задачи.",
]


def configure_logging(debug: bool) -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    _configure_windows_console_utf8()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s", stream=sys.stdout, force=True)


def _configure_windows_console_utf8() -> None:
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleOutputCP(65001)
        kernel32.SetConsoleCP(65001)
    except Exception:
        return


def print_startup() -> None:
    print("Mirabel CLI")
    print("Dev/debug path for the local text-first assistant.")
    print(f"Provider: {settings.llm_provider}")
    print(f"Model: {settings.llm_model}")
    print(f"Base URL: {settings.llm_base_url}")
    print(f"Storage: {settings.data_dir}")
    print("Commands: /exit, /quit, /demo")
    print("Desktop app: python -m app.desktop")
    print()


def run_demo(application: MirabelApplication) -> None:
    print("Demo prompts:")
    for index, prompt in enumerate(DEMO_PROMPTS, start=1):
        print(f"{index}. {repair_mojibake_if_needed(prompt)}")
    print()
    for prompt in DEMO_PROMPTS:
        prompt = repair_mojibake_if_needed(prompt)
        print(f"You: {prompt}")
        try:
            reply, streamed = _send_with_optional_stream(application, prompt)
        except Exception as exc:
            print(f"Mirabel error: {exc}")
            return
        if not streamed:
            render_cli_reply("Mirabel", reply, settings, application.logger)
        print()


def run_benchmark(application: MirabelApplication) -> None:
    print("Mirabel model comparison benchmark")
    print(f"Model: {settings.llm_model}")
    print("Use --debug to capture timing_summary turn and llm_http lines.")
    print()
    for index, prompt in enumerate(BENCHMARK_PROMPTS, start=1):
        prompt = repair_mojibake_if_needed(prompt)
        print(f"Turn {index}")
        print(f"You: {prompt}")
        try:
            reply, streamed = _send_with_optional_stream(application, prompt)
        except Exception as exc:
            print(f"Mirabel error: {exc}")
            return
        if not streamed:
            render_cli_reply("Mirabel", reply, settings, application.logger)
        print()


def run_stress_benchmark(application: MirabelApplication) -> None:
    print("Mirabel Russian stress benchmark")
    print(f"Model: {settings.llm_model}")
    print("Use --debug to capture timing_summary turn, llm_http, summary, diary, and memory-write lines.")
    print()
    for index, prompt in enumerate(STRESS_BENCHMARK_PROMPTS, start=1):
        prompt = repair_mojibake_if_needed(prompt)
        print(f"Stress turn {index}")
        print(f"You: {prompt}")
        try:
            reply, streamed = _send_with_optional_stream(application, prompt)
        except Exception as exc:
            print(f"Mirabel error: {exc}")
            return
        if not streamed:
            render_cli_reply("Mirabel", reply, settings, application.logger)
        print()


def _send_with_optional_stream(application: MirabelApplication, user_message: str) -> tuple[str, bool]:
    interactive = sys.stdout.isatty() and sys.stdin.isatty()
    plan = build_render_plan(settings, interactive=interactive)
    application.logger.debug("streaming_env_enabled=%s", settings.real_streaming_enabled)
    application.logger.debug("stream_path_selected=%s", settings.real_streaming_enabled and interactive)
    if not settings.real_streaming_enabled or not interactive:
        return application.send_message(user_message), False

    chunk_count = 0
    rendered_chunk_count = 0
    prefix_printed = False

    def on_chunk(chunk: str) -> None:
        nonlocal chunk_count, rendered_chunk_count, prefix_printed
        if not prefix_printed:
            sys.stdout.write("\nMirabel: ")
            prefix_printed = True
        pieces = smooth_stream_chunk(chunk, max(6, plan.chunk_chars // 2))
        chunk_count += 1
        for piece in pieces:
            sys.stdout.write(piece)
            sys.stdout.flush()
            rendered_chunk_count += 1
            if plan.delay_ms > 0:
                time.sleep(plan.delay_ms / 1000)

    reply = application.send_message(user_message, on_chunk=on_chunk)
    if chunk_count:
        application.logger.debug("chunk_rendered_count=%s", rendered_chunk_count)
        application.logger.debug("final_reply_rendered_after_stream=True")
        sys.stdout.write("\n")
        sys.stdout.flush()
        return reply, True
    return reply, False


def run_live_stream_test() -> None:
    stream_settings = Settings(
        llm_provider=settings.llm_provider,
        llm_base_url=settings.llm_base_url,
        llm_api_key=settings.llm_api_key,
        llm_model=settings.llm_model,
        ollama_num_ctx=settings.ollama_num_ctx,
        request_timeout=settings.request_timeout,
        max_history_messages=settings.max_history_messages,
        max_memory_items=settings.max_memory_items,
        debug=settings.debug,
        progressive_render_enabled=settings.progressive_render_enabled,
        progressive_render_real_streaming_enabled=settings.progressive_render_real_streaming_enabled,
        real_streaming_enabled=True,
        real_streaming_timeout_ms=settings.real_streaming_timeout_ms,
        progressive_render_chunk_chars=settings.progressive_render_chunk_chars,
        progressive_render_delay_ms=settings.progressive_render_delay_ms,
        progressive_render_min_chars=settings.progressive_render_min_chars,
        prompts_dir=settings.prompts_dir,
        data_dir=settings.data_dir,
        memory_path=settings.memory_path,
        conversations_dir=settings.conversations_dir,
        summaries_dir=settings.summaries_dir,
        diary_dir=settings.diary_dir,
    )
    app = MirabelApplication(stream_settings)
    cases = [("en", "hi"), ("ru", "привет")]
    results: list[dict[str, object]] = []
    for label, prompt in cases:
        chunks: list[str] = []
        reply = app.send_message(prompt, on_chunk=chunks.append)
        results.append(
            {
                "label": label,
                "prompt": prompt,
                "chunk_count": len(chunks),
                "first_chunk_received": bool(chunks),
                "final_output_matches_chunks": "".join(chunks) == reply,
                "reply_chars": len(reply),
            }
        )
    app.close_session()
    output_path = settings.data_dir / "reports" / f"live_stream_test_{Path.cwd().name}.json"
    output_path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Live stream test complete.")
    for item in results:
        print(
            f"- {item['label']}: chunks={item['chunk_count']}, "
            f"first_chunk_received={item['first_chunk_received']}, "
            f"final_output_matches_chunks={item['final_output_matches_chunks']}"
        )
    print(f"Output: {output_path}")


def test_llm_connection() -> None:
    client = LLMClient(
        provider=settings.llm_provider,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=settings.request_timeout,
        ollama_num_ctx=settings.ollama_num_ctx,
    )
    print("Testing configured local LLM path...")
    print(f"Provider: {settings.llm_provider}")
    print(f"Base URL: {settings.llm_base_url}")
    print(f"Model: {settings.llm_model}")
    if settings.llm_provider.lower() == "ollama":
        print(f"num_ctx: {settings.ollama_num_ctx}")
    reply = client.test_connection()
    print(f"Response: {reply}")


def run_llm_probe() -> None:
    client = LLMClient(
        provider=settings.llm_provider,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=settings.request_timeout,
        ollama_num_ctx=settings.ollama_num_ctx,
    )
    service = LLMProbeService(client, settings.data_dir / "reports")
    result = service.run()
    print_llm_probe(result.report, result.output_path)


def run_runtime_prompt_probe() -> None:
    client = LLMClient(
        provider=settings.llm_provider,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=settings.request_timeout,
        ollama_num_ctx=settings.ollama_num_ctx,
    )
    memory_store = MemoryStore(settings.memory_path)
    service = RuntimePromptProbeService(
        llm=client,
        prompt_builder=PromptBuilder(settings.prompts_dir),
        mode_router=ModeRouter(),
        memory_reader=MemoryReader(memory_store, max_items=settings.max_memory_items),
        diary_store=DiaryStore(settings.diary_dir),
        reports_dir=settings.data_dir / "reports",
    )
    result = service.run()
    print_runtime_probe(result.report, result.output_path)


def run_diary_sleep() -> None:
    client = LLMClient(
        provider=settings.llm_provider,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=settings.request_timeout,
        ollama_num_ctx=settings.ollama_num_ctx,
    )
    service = SleepConsolidationService(
        DiaryStore(settings.diary_dir),
        MemoryStore(settings.memory_path),
    )
    result = service.run_diary_sleep(client, dry_run=True)
    print("Diary sleep preview complete.")
    print(f"Entries seen: {result.entries_seen}")
    print(f"Groups consolidated: {result.group_count}")
    print(f"Kept entries: {result.kept_count}")
    print(f"Dropped preview entries: {result.dropped_count}")
    print(f"Output: {result.output_path}")


def _llm_client_for_model(model: str) -> LLMClient:
    return LLMClient(
        provider=settings.llm_provider,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=model,
        timeout=settings.request_timeout,
        ollama_num_ctx=settings.ollama_num_ctx,
    )


def run_sleep_processing_preview() -> None:
    service = SleepProcessingService(
        diary_store=DiaryStore(settings.diary_dir),
        memory_store=MemoryStore(settings.memory_path),
        reports_dir=settings.data_dir / "reports",
        backups_dir=settings.data_dir / "backups",
        draft_llm=_llm_client_for_model(settings.sleep_fast_model),
        approval_llm=_llm_client_for_model(settings.llm_model),
    )
    result = service.preview()
    print_sleep_processing_preview(result.preview, result.output_path)


def run_sleep_processing_apply(preview_path: str) -> None:
    service = SleepProcessingService(
        diary_store=DiaryStore(settings.diary_dir),
        memory_store=MemoryStore(settings.memory_path),
        reports_dir=settings.data_dir / "reports",
        backups_dir=settings.data_dir / "backups",
        draft_llm=_llm_client_for_model(settings.sleep_fast_model),
        approval_llm=_llm_client_for_model(settings.llm_model),
    )
    result = service.apply(Path(preview_path))
    print_sleep_processing_apply(result)


def run_memory_report() -> None:
    reporter = MemoryInspectionReporter(
        MemoryStore(settings.memory_path),
        settings.data_dir / "reports",
    )
    result = reporter.run()
    print_memory_report(result.report, result.output_path)


def run_memory_cleanup_preview() -> None:
    service = MemoryCleanupService(
        MemoryStore(settings.memory_path),
        settings.data_dir / "reports",
        settings.data_dir / "backups",
    )
    result = service.preview()
    print_cleanup_preview(result.preview, result.output_path)


def run_memory_cleanup_apply(preview_path: str) -> None:
    service = MemoryCleanupService(
        MemoryStore(settings.memory_path),
        settings.data_dir / "reports",
        settings.data_dir / "backups",
    )
    result = service.apply(Path(preview_path))
    print_cleanup_apply(result)


def run_memory_rewrite(rewrite_path: str) -> None:
    service = MemoryCleanupService(
        MemoryStore(settings.memory_path),
        settings.data_dir / "reports",
        settings.data_dir / "backups",
    )
    result = service.rewrite(Path(rewrite_path))
    print_memory_rewrite(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirabel local CLI")
    parser.add_argument("--demo", action="store_true", help="Run 3 example prompts and exit.")
    parser.add_argument("--benchmark", action="store_true", help="Run 3 fixed prompts for model A/B timing comparison.")
    parser.add_argument("--stress-benchmark", action="store_true", help="Run 6 Russian stress prompts for deeper model comparison.")
    parser.add_argument("--debug", action="store_true", help="Show prompt, memory, and storage debug logs.")
    parser.add_argument("--test-llm", action="store_true", help="Run a small isolated LLM diagnostics probe and exit.")
    parser.add_argument("--test-runtime-prompt", action="store_true", help="Run an isolated Mirabel runtime prompt-path probe and exit.")
    parser.add_argument("--test-live-stream", action="store_true", help="Run a small end-to-end live streaming runtime test and exit.")
    parser.add_argument("--test-ollama", action="store_true", help="Legacy alias for --test-llm.")
    parser.add_argument("--diary-sleep", action="store_true", help="Preview diary-only sleep consolidation and exit.")
    parser.add_argument("--sleep-preview", action="store_true", help="Run two-stage sleep processing preview and exit.")
    parser.add_argument("--sleep-apply", metavar="PREVIEW_JSON", help="Apply approved changes from a sleep processing preview.")
    parser.add_argument("--memory-report", action="store_true", help="Inspect durable memory quality and exit.")
    parser.add_argument("--memory-cleanup-preview", action="store_true", help="Preview durable memory cleanup actions and exit.")
    parser.add_argument("--memory-cleanup-apply", metavar="PREVIEW_JSON", help="Apply deterministic cleanup actions from a preview JSON.")
    parser.add_argument("--memory-rewrite", metavar="REWRITE_JSON", help="Apply deterministic durable memory content rewrites from an id-to-content JSON.")
    args = parser.parse_args()

    debug = args.debug or settings.debug
    configure_logging(debug)

    try:
        settings.validate()
        ensure_storage(settings)
    except Exception as exc:
        print(f"Startup error: {exc}")
        return

    if args.test_llm or args.test_ollama:
        try:
            run_llm_probe()
        except Exception as exc:
            print(f"LLM test failed: {exc}")
        return

    if args.test_runtime_prompt:
        try:
            run_runtime_prompt_probe()
        except Exception as exc:
            print(f"Runtime prompt probe failed: {exc}")
        return

    if args.test_live_stream:
        try:
            run_live_stream_test()
        except Exception as exc:
            print(f"Live stream test failed: {exc}")
        return

    if args.diary_sleep:
        try:
            run_diary_sleep()
        except Exception as exc:
            print(f"Diary sleep failed: {exc}")
        return

    if args.sleep_preview:
        try:
            run_sleep_processing_preview()
        except Exception as exc:
            print(f"Sleep processing preview failed: {exc}")
        return

    if args.sleep_apply:
        try:
            run_sleep_processing_apply(args.sleep_apply)
        except Exception as exc:
            print(f"Sleep processing apply failed: {exc}")
        return

    if args.memory_report:
        try:
            run_memory_report()
        except Exception as exc:
            print(f"Memory report failed: {exc}")
        return

    if args.memory_cleanup_preview:
        try:
            run_memory_cleanup_preview()
        except Exception as exc:
            print(f"Memory cleanup preview failed: {exc}")
        return

    if args.memory_cleanup_apply:
        try:
            run_memory_cleanup_apply(args.memory_cleanup_apply)
        except Exception as exc:
            print(f"Memory cleanup apply failed: {exc}")
        return

    if args.memory_rewrite:
        try:
            run_memory_rewrite(args.memory_rewrite)
        except Exception as exc:
            print(f"Memory rewrite failed: {exc}")
        return

    print_startup()
    application = MirabelApplication(settings)

    try:
        if args.demo:
            run_demo(application)
            return
        if args.benchmark:
            run_benchmark(application)
            return
        if args.stress_benchmark:
            run_stress_benchmark(application)
            return

        while True:
            try:
                user_message = input("\nYou: ").strip()
            except EOFError:
                break
            if not user_message:
                continue
            if user_message in {"/exit", "/quit"}:
                break
            if user_message == "/demo":
                run_demo(application)
                continue
            try:
                reply, streamed = _send_with_optional_stream(application, user_message)
            except Exception as exc:
                print(f"\nMirabel error: {exc}")
                continue
            if not streamed:
                render_cli_reply("Mirabel", reply, settings, application.logger)
    finally:
        try:
            application.close_session()
        except Exception as exc:
            print(f"\nSession post-processing failed: {exc}")


if __name__ == "__main__":
    main()
