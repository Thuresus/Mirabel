from __future__ import annotations

import re
from dataclasses import dataclass, field


TOKEN_RE = re.compile(r"[\w\u0430-\u044f\u0410-\u042f\u0451\u0401]{3,}", re.UNICODE)
PATH_RE = re.compile(
    r"(`[^`]*(?:[/\\]|\.(?:json|txt|md|py|yaml|yml|toml|ini|log|env|cfg|conf))[^`]*`|"
    r"\b(?:app|src|data|storage|logs|config|configs|notes|_notes|\.?env)(?:[/\\][\w./\\-]+|[/\\])|"
    r"\b[\w.-]+\\[\w./\\-]+\b|"
    r"\b[\w.-]+\.(?:json|txt|md|py|yaml|yml|toml|ini|log|env|cfg|conf)\b)",
    re.IGNORECASE,
)
MODEL_VERSION_RE = re.compile(r"\b(?:gigachat|llama|qwen|mistral|nemotron)\s*\d+(?:\.\d+)?\b", re.IGNORECASE)
EXACT_LIMIT_RE = re.compile(
    r"(?:~?\d+\s*(?:messages?|turns?|строк|сообщени[йя]|tokens?|токенов)|"
    r"\d+\s*[-–]\s*\d+\s*(?:minutes?|минут|сообщени[йя]))",
    re.IGNORECASE,
)
DESTRUCTIVE_RE = re.compile(
    r"\b(?:delete|remove|clear|wipe|truncate|reset|удали|удалить|очисти|очистить|сотри|стереть)\b"
    r".{0,80}\b(?:memory|diary|storage|history|context|variable|file|файл|памят|дневник|хранилищ|истори|контекст|переменн)",
    re.IGNORECASE,
)
CONFIG_KEY_RE = re.compile(r"\b[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+\b", re.IGNORECASE)
COMMAND_RE = re.compile(
    r"(`\s*(?:python|pip|git|ollama|npm|pnpm|uv|pytest|powershell|cmd)\b[^`]*`|"
    r"\b(?:python\s+-m|pip\s+install|git\s+\w+|ollama\s+(?:run|pull|list|serve|create|show|rm|cp|ps|stop|help)\b|npm\s+\w+|pnpm\s+\w+|uv\s+\w+|pytest\b))",
    re.IGNORECASE,
)
TOOL_PROVIDER_RE = re.compile(
    r"\b(?:pydub|gtts|gtts-cli|whisper|faster-whisper|kokoro|silero|xtts|coqui|coqui-tts|"
    r"ollama|lm\s+studio|llama\.cpp|llama-cpp|vllm|koboldcpp|openai|anthropic|elevenlabs|"
    r"vosk|deepspeech|pyttsx3|espeak|ffmpeg)\b",
    re.IGNORECASE,
)
DECISION_RE = re.compile(
    r"\b(?:we decided|you decided|decided to|switch(?:ed)? to|use ollama|use llama|"
    r"\u043c\u044b \u0440\u0435\u0448\u0438\u043b\u0438|\u0442\u044b \u0440\u0435\u0448\u0438\u043b|\u0440\u0435\u0448\u0438\u043b\u0438 "
    r"|\u043f\u0435\u0440\u0435\u0448\u043b\u0438 \u043d\u0430|ollama|llama\s*3)\b",
    re.IGNORECASE,
)

ADVICE_MODE_NAMES = {"advice", "planner", "coder", "compare"}
PROJECT_DEBUG_TERMS = (
    "mirabel",
    "debug",
    "project",
    "memory",
    "diary",
    "prompt",
    "config",
    "latency",
    "storage",
    "runtime",
    "tool",
    "library",
    "backend",
    "provider",
    "voice",
    "tts",
    "stt",
    "\u043f\u0440\u043e\u0435\u043a\u0442",
    "\u043f\u0430\u043c\u044f\u0442",
    "\u0434\u043d\u0435\u0432\u043d\u0438\u043a",
    "\u043f\u0440\u043e\u043c\u043f\u0442",
    "\u043a\u043e\u043d\u0444\u0438\u0433",
    "\u043d\u0430\u0441\u0442\u0440\u043e\u0439",
    "\u0433\u043e\u043b\u043e\u0441",
    "\u0431\u0438\u0431\u043b\u0438\u043e\u0442\u0435\u043a",
    "\u0431\u044d\u043a\u0435\u043d\u0434",
    "\u0431\u0435\u043a\u0435\u043d\u0434",
    "\u043f\u0440\u043e\u0432\u0430\u0439\u0434\u0435\u0440",
    "\u0438\u043d\u0441\u0442\u0440\u0443\u043c\u0435\u043d\u0442",
)


@dataclass(frozen=True)
class GroundednessResult:
    text: str
    applied: bool
    softened_count: int
    flag_types: list[str] = field(default_factory=list)


def soften_runtime_reply(
    reply: str,
    *,
    user_message: str,
    mode: str,
    support_text: str,
    force: bool = False,
) -> GroundednessResult:
    """Conservatively soften unsupported concrete project/debug advice.

    This is deliberately not a general fact-checker. It only targets the shapes
    that have caused harmful hallucinations: invented files, commands, config
    keys, exact local limits, and already-made decisions.
    """
    if not reply.strip():
        return GroundednessResult(reply, False, 0, [])
    if not force and not _should_filter(user_message, mode):
        return GroundednessResult(reply, False, 0, [])

    support = f"{user_message}\n{support_text}".casefold()
    allow_unconfirmed_tools = _user_allows_tool_suggestions(user_message)
    sentences = _split_sentences(reply)
    softened: list[str] = []
    flag_types: list[str] = []

    for sentence in sentences:
        flags = _unsupported_flags(sentence, support, allow_unconfirmed_tools=allow_unconfirmed_tools)
        if flags:
            flag_types.extend(flags)
            softened.append(_soften_sentence(sentence, flags))
        else:
            softened.append(sentence)

    if not flag_types:
        return GroundednessResult(reply, False, 0, [])

    deduped: list[str] = []
    for part in softened:
        clean = part.strip()
        if clean and clean not in deduped:
            deduped.append(clean)
    text = " ".join(deduped)
    text = re.sub(r"\s+", " ", text).strip()
    text = _humanize_filtered_reply(text, sorted(set(flag_types)))
    return GroundednessResult(text, True, len(flag_types), sorted(set(flag_types)))


def unsupported_suspicion_count(text: str, transcript: str) -> int:
    support = transcript.casefold()
    return len(_unsupported_flags(text, support))


def should_apply_runtime_groundedness(user_message: str, mode: str) -> bool:
    return _should_filter(user_message, mode)


def has_user_commitment(text: str) -> bool:
    lower = text.casefold()
    markers = (
        "i will",
        "i'll",
        "i am going to",
        "i want to",
        "let's",
        "we should do",
        "\u044f \u0441\u0434\u0435\u043b\u0430\u044e",
        "\u044f \u0441\u043e\u0431\u0438\u0440\u0430\u044e\u0441\u044c",
        "\u044f \u0445\u043e\u0447\u0443",
        "\u0434\u0430\u0432\u0430\u0439",
        "\u0441\u0434\u0435\u043b\u0430\u0435\u043c",
        "\u0437\u0430\u043f\u0443\u0449\u0443",
        "\u043f\u0440\u043e\u0432\u0435\u0440\u044e",
    )
    return any(marker in lower for marker in markers)


def text_tokens(text: str) -> set[str]:
    return {token.casefold() for token in TOKEN_RE.findall(text)}


def _should_filter(user_message: str, mode: str) -> bool:
    if mode in ADVICE_MODE_NAMES:
        return True
    lower = user_message.casefold()
    return any(term in lower for term in PROJECT_DEBUG_TERMS)


def _unsupported_flags(text: str, support: str, *, allow_unconfirmed_tools: bool = False) -> list[str]:
    flags: list[str] = []
    for name, pattern in (
        ("unsupported_file_or_path", PATH_RE),
        ("unsupported_config_key", CONFIG_KEY_RE),
        ("unsupported_command", COMMAND_RE),
        ("unsupported_tool_or_provider", TOOL_PROVIDER_RE),
        ("unsupported_decision_or_tool", DECISION_RE),
        ("unsupported_model_or_limit", MODEL_VERSION_RE),
        ("unsupported_exact_limit", EXACT_LIMIT_RE),
        ("unsupported_destructive_action", DESTRUCTIVE_RE),
    ):
        if name == "unsupported_tool_or_provider" and allow_unconfirmed_tools:
            continue
        for match in pattern.findall(text):
            value = match if isinstance(match, str) else " ".join(match)
            cleaned = value.strip("` ").casefold()
            if cleaned and cleaned not in support:
                flags.append(name)
                break
    return flags


def _user_allows_tool_suggestions(user_message: str) -> bool:
    lower = user_message.casefold()
    tool_terms = (
        "tool",
        "library",
        "backend",
        "provider",
        "framework",
        "model",
        "tts",
        "stt",
        "\u0431\u0438\u0431\u043b\u0438\u043e\u0442\u0435\u043a",
        "\u0438\u043d\u0441\u0442\u0440\u0443\u043c\u0435\u043d\u0442",
        "\u0431\u044d\u043a\u0435\u043d\u0434",
        "\u0431\u0435\u043a\u0435\u043d\u0434",
        "\u043f\u0440\u043e\u0432\u0430\u0439\u0434\u0435\u0440",
        "\u0444\u0440\u0435\u0439\u043c\u0432\u043e\u0440\u043a",
        "\u043c\u043e\u0434\u0435\u043b",
    )
    ask_terms = (
        "what",
        "which",
        "recommend",
        "choose",
        "use",
        "pick",
        "\u043a\u0430\u043a\u0443\u044e",
        "\u043a\u0430\u043a\u043e\u0439",
        "\u043a\u0430\u043a\u0438\u0435",
        "\u0447\u0442\u043e \u0438\u0441\u043f\u043e\u043b\u044c\u0437\u043e\u0432\u0430\u0442\u044c",
        "\u0447\u0442\u043e \u0432\u044b\u0431\u0440\u0430\u0442\u044c",
        "\u043f\u043e\u0441\u043e\u0432\u0435\u0442\u0443\u0439",
        "\u0432\u044b\u0431\u0435\u0440\u0438",
        "\u0441\u0442\u043e\u0438\u0442 \u0432\u0437\u044f\u0442\u044c",
    )
    return any(tool in lower for tool in tool_terms) and any(ask in lower for ask in ask_terms)


def _soften_sentence(sentence: str, flags: list[str]) -> str:
    original_lower = sentence.casefold()
    if "unsupported_destructive_action" in flags:
        if any(term in original_lower for term in ("delete", "remove", "clear", "wipe", "reset", "\u0443\u0434\u0430\u043b\u0438", "\u0443\u0434\u0430\u043b\u0438\u0442\u044c", "\u043e\u0447\u0438\u0441\u0442\u0438", "\u043e\u0447\u0438\u0441\u0442\u0438\u0442\u044c")):
            return "\u042f \u0431\u044b \u043f\u043e\u043a\u0430 \u043d\u0438\u0447\u0435\u0433\u043e \u043d\u0435 \u0443\u0434\u0430\u043b\u044f\u043b\u0430. \u0421\u043d\u0430\u0447\u0430\u043b\u0430 \u043b\u0443\u0447\u0448\u0435 \u0441\u043f\u043e\u043a\u043e\u0439\u043d\u043e \u0441\u0443\u0437\u0438\u0442\u044c \u043c\u0435\u0441\u0442\u043e \u0441\u0431\u043e\u044f: \u0447\u0442\u043e \u0438\u043c\u0435\u043d\u043d\u043e \u043b\u043e\u043c\u0430\u0435\u0442\u0441\u044f, \u043f\u043e\u0441\u043b\u0435 \u043a\u0430\u043a\u043e\u0433\u043e \u0448\u0430\u0433\u0430 \u0438 \u0447\u0435\u043c \u044d\u0442\u043e \u043f\u043e\u0434\u0442\u0432\u0435\u0440\u0436\u0434\u0430\u0435\u0442\u0441\u044f."
        return "\u0421 \u0440\u0435\u0437\u043a\u0438\u043c\u0438 \u043f\u0440\u0430\u0432\u043a\u0430\u043c\u0438 \u044f \u0431\u044b \u043d\u0435 \u0441\u043f\u0435\u0448\u0438\u043b\u0430. \u0421\u043d\u0430\u0447\u0430\u043b\u0430 \u0441\u0442\u043e\u0438\u0442 \u043f\u043e\u043d\u044f\u0442\u044c, \u0433\u0434\u0435 \u043f\u0440\u043e\u0431\u043b\u0435\u043c\u0430 \u043d\u0430\u0447\u0438\u043d\u0430\u0435\u0442\u0441\u044f, \u0438 \u0442\u043e\u043b\u044c\u043a\u043e \u043f\u043e\u0442\u043e\u043c \u0440\u0435\u0448\u0430\u0442\u044c, \u043d\u0443\u0436\u043d\u0430 \u043b\u0438 \u0440\u0443\u0447\u043d\u0430\u044f \u0447\u0438\u0441\u0442\u043a\u0430."
    if "unsupported_file_or_path" in flags or "unsupported_config_key" in flags:
        if any(term in original_lower for term in ("file", "\u0444\u0430\u0439\u043b", "path", "\u043f\u0443\u0442\u044c", "note", "\u0437\u0430\u043c\u0435\u0442")):
            return "\u0415\u0441\u043b\u0438 \u0442\u0430\u043a\u043e\u0439 \u0444\u0430\u0439\u043b \u0438\u043b\u0438 \u0437\u0430\u043c\u0435\u0442\u043a\u0430 \u0443 \u0442\u0435\u0431\u044f \u043f\u0440\u0430\u0432\u0434\u0430 \u0435\u0441\u0442\u044c, \u043c\u043e\u0436\u043d\u043e \u043f\u043e\u0441\u043c\u043e\u0442\u0440\u0435\u0442\u044c \u0435\u0451. \u0415\u0441\u043b\u0438 \u043d\u0435\u0442, \u044f \u0431\u044b \u043d\u0435 \u0441\u0442\u0440\u043e\u0438\u043b\u0430 \u0441\u043b\u0435\u0434\u0443\u044e\u0449\u0438\u0439 \u0448\u0430\u0433 \u0432\u043e\u043a\u0440\u0443\u0433 \u043f\u0440\u0438\u0434\u0443\u043c\u0430\u043d\u043d\u043e\u0439 \u0442\u043e\u0447\u043a\u0438 \u0445\u0440\u0430\u043d\u0435\u043d\u0438\u044f."
        return "\u042f \u0431\u044b \u0441\u043d\u0430\u0447\u0430\u043b\u0430 \u043f\u0440\u043e\u0432\u0435\u0440\u0438\u043b\u0430, \u0441\u0443\u0449\u0435\u0441\u0442\u0432\u0443\u0435\u0442 \u043b\u0438 \u0442\u0430\u043a\u0430\u044f \u043d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0430 \u0432 \u0442\u0435\u043a\u0443\u0449\u0435\u043c \u043f\u0440\u043e\u0435\u043a\u0442\u0435. \u0415\u0441\u043b\u0438 \u0434\u0430, \u0442\u0440\u043e\u0433\u0430\u0442\u044c \u0435\u0451 \u0442\u043e\u0447\u0435\u0447\u043d\u043e; \u0435\u0441\u043b\u0438 \u043d\u0435\u0442, \u043d\u0435 \u043f\u0440\u0438\u0432\u044f\u0437\u044b\u0432\u0430\u0442\u044c \u043f\u043b\u0430\u043d \u043a \u0432\u044b\u0434\u0443\u043c\u0430\u043d\u043d\u043e\u0439 \u0434\u0435\u0442\u0430\u043b\u0438."
    if "unsupported_command" in flags:
        if any(term in original_lower for term in ("install", "pip", "python", "git", "npm", "ollama")):
            return "\u041a\u043e\u043c\u0430\u043d\u0434\u0443 \u043b\u0443\u0447\u0448\u0435 \u043d\u0435 \u0437\u0430\u043f\u0443\u0441\u043a\u0430\u0442\u044c \u043d\u0430\u0443\u0433\u0430\u0434. \u0421\u043d\u0430\u0447\u0430\u043b\u0430 \u043f\u0440\u043e\u0432\u0435\u0440\u044c, \u0447\u0442\u043e \u044d\u0442\u043e\u0442 \u0438\u043d\u0441\u0442\u0440\u0443\u043c\u0435\u043d\u0442 \u043f\u0440\u0430\u0432\u0434\u0430 \u0438\u0441\u043f\u043e\u043b\u044c\u0437\u0443\u0435\u0442\u0441\u044f \u0432 Mirabel, \u0438 \u0442\u043e\u043b\u044c\u043a\u043e \u043f\u043e\u0442\u043e\u043c \u0434\u0435\u043b\u0430\u0439 \u043c\u0430\u043b\u0435\u043d\u044c\u043a\u0443\u044e \u043f\u0440\u043e\u0432\u0435\u0440\u043a\u0443."
        return "\u042f \u0431\u044b \u043d\u0430\u0447\u0430\u043b\u0430 \u043d\u0435 \u0441 \u043a\u043e\u043c\u0430\u043d\u0434\u044b, \u0430 \u0441 \u0444\u0430\u043a\u0442\u0430: \u0433\u0434\u0435 \u0438\u043c\u0435\u043d\u043d\u043e \u043f\u043e\u0432\u0435\u0434\u0435\u043d\u0438\u0435 \u043b\u043e\u043c\u0430\u0435\u0442\u0441\u044f \u0438 \u0447\u0435\u043c \u044d\u0442\u043e \u0432\u0438\u0434\u043d\u043e. \u041f\u043e\u0442\u043e\u043c \u0443\u0436\u0435 \u0432\u044b\u0431\u0438\u0440\u0430\u0442\u044c \u0441\u0430\u043c\u044b\u0439 \u043c\u0430\u043b\u0435\u043d\u044c\u043a\u0438\u0439 \u0441\u043f\u043e\u0441\u043e\u0431 \u043f\u0440\u043e\u0432\u0435\u0440\u0438\u0442\u044c \u0433\u0438\u043f\u043e\u0442\u0435\u0437\u0443."
    if "unsupported_tool_or_provider" in flags:
        if any(term in original_lower for term in ("voice", "tts", "stt", "\u0433\u043e\u043b\u043e\u0441", "\u043e\u0437\u0432\u0443\u0447", "\u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u0432")):
            return "\u042f \u0431\u044b \u0441\u043d\u0430\u0447\u0430\u043b\u0430 \u0432\u044b\u0431\u0440\u0430\u043b\u0430 \u043e\u0434\u0438\u043d \u043f\u0440\u043e\u0441\u0442\u043e\u0439 backend \u0434\u043b\u044f \u0431\u0430\u0437\u043e\u0432\u043e\u0433\u043e \u0446\u0438\u043a\u043b\u0430 \u0438 \u043f\u0440\u043e\u0432\u0435\u0440\u0438\u043b\u0430, \u0447\u0442\u043e \u0442\u0435\u043a\u0441\u0442 \u043f\u0440\u0435\u0432\u0440\u0430\u0449\u0430\u0435\u0442\u0441\u044f \u0432 \u0437\u0432\u0443\u043a \u0438\u043b\u0438 \u0437\u0432\u0443\u043a \u0432 \u0442\u0435\u043a\u0441\u0442. \u041a\u043e\u043d\u043a\u0440\u0435\u0442\u043d\u0443\u044e \u0431\u0438\u0431\u043b\u0438\u043e\u0442\u0435\u043a\u0443 \u043b\u0443\u0447\u0448\u0435 \u0432\u044b\u0431\u0438\u0440\u0430\u0442\u044c \u0443\u0436\u0435 \u043f\u043e\u0441\u043b\u0435 \u044d\u0442\u043e\u0439 \u043f\u0440\u043e\u0432\u0435\u0440\u043a\u0438."
        return "\u042f \u0431\u044b \u043d\u0435 \u043f\u0440\u0438\u0432\u044f\u0437\u044b\u0432\u0430\u043b\u0430 \u044d\u0442\u043e \u043a \u043a\u043e\u043d\u043a\u0440\u0435\u0442\u043d\u043e\u043c\u0443 \u0438\u043d\u0441\u0442\u0440\u0443\u043c\u0435\u043d\u0442\u0443, \u043f\u043e\u043a\u0430 \u043e\u043d \u043d\u0435 \u043f\u043e\u0434\u0442\u0432\u0435\u0440\u0436\u0434\u0451\u043d \u0432 \u0442\u0435\u043a\u0443\u0449\u0435\u043c \u043a\u043e\u043d\u0442\u0435\u043a\u0441\u0442\u0435. \u0421\u043d\u0430\u0447\u0430\u043b\u0430 \u043b\u0443\u0447\u0448\u0435 \u043e\u043f\u0438\u0441\u0430\u0442\u044c \u043d\u0443\u0436\u043d\u044b\u0439 \u0446\u0438\u043a\u043b, \u0430 \u043a\u043e\u043d\u043a\u0440\u0435\u0442\u043d\u0443\u044e \u0431\u0438\u0431\u043b\u0438\u043e\u0442\u0435\u043a\u0443 \u0432\u044b\u0431\u0440\u0430\u0442\u044c \u043f\u043e\u0442\u043e\u043c."
    if "unsupported_model_or_limit" in flags or "unsupported_exact_limit" in flags:
        return "\u0421 \u0442\u043e\u0447\u043d\u044b\u043c\u0438 \u043b\u0438\u043c\u0438\u0442\u0430\u043c\u0438 \u0438 \u0447\u0438\u0441\u043b\u0430\u043c\u0438 \u044f \u0431\u044b \u043d\u0435 \u0433\u0430\u0434\u0430\u043b\u0430. \u041b\u0443\u0447\u0448\u0435 \u043f\u043e\u0441\u043c\u043e\u0442\u0440\u0435\u0442\u044c \u0442\u0435\u043a\u0443\u0449\u0438\u0435 \u043d\u0430\u0441\u0442\u0440\u043e\u0439\u043a\u0438 \u0438\u043b\u0438 debug-\u043b\u043e\u0433 \u0438 \u0443\u0436\u0435 \u043e\u0442\u0442\u0443\u0434\u0430 \u043f\u043e\u043d\u044f\u0442\u044c, \u0447\u0442\u043e \u0440\u0435\u0430\u043b\u044c\u043d\u043e \u043e\u0433\u0440\u0430\u043d\u0438\u0447\u0438\u0432\u0430\u0435\u0442 \u043e\u0442\u0432\u0435\u0442."
    if "unsupported_decision_or_tool" in flags:
        return "\u0415\u0441\u043b\u0438 \u044d\u0442\u043e \u0440\u0435\u0448\u0435\u043d\u0438\u0435 \u0443\u0436\u0435 \u043f\u0440\u0430\u0432\u0434\u0430 \u0431\u044b\u043b\u043e \u043f\u0440\u0438\u043d\u044f\u0442\u043e, \u043d\u0430 \u043d\u0435\u0433\u043e \u043c\u043e\u0436\u043d\u043e \u043e\u043f\u0438\u0440\u0430\u0442\u044c\u0441\u044f. \u0415\u0441\u043b\u0438 \u043d\u0435\u0442, \u044f \u0431\u044b \u043d\u0435 \u0441\u0447\u0438\u0442\u0430\u043b\u0430 \u0435\u0433\u043e \u0444\u0430\u043a\u0442\u043e\u043c \u0438 \u0441\u043d\u0430\u0447\u0430\u043b\u0430 \u043f\u043e\u0441\u043c\u043e\u0442\u0440\u0435\u043b\u0430, \u043a\u0430\u043a\u043e\u0439 \u0441\u0442\u0435\u043a \u0441\u0435\u0439\u0447\u0430\u0441 \u0440\u0435\u0430\u043b\u044c\u043d\u043e \u0438\u0441\u043f\u043e\u043b\u044c\u0437\u0443\u0435\u0442\u0441\u044f."
    return "\u042f \u0431\u044b \u0441\u043d\u0430\u0447\u0430\u043b\u0430 \u043f\u043e\u0441\u043c\u043e\u0442\u0440\u0435\u043b\u0430, \u0433\u0434\u0435 \u0438\u043c\u0435\u043d\u043d\u043e \u044d\u0442\u043e \u043d\u0430\u0447\u0438\u043d\u0430\u0435\u0442 \u043b\u043e\u043c\u0430\u0442\u044c\u0441\u044f: \u0432 prompt, \u043f\u0430\u043c\u044f\u0442\u0438, diary \u0438\u043b\u0438 runtime-\u043b\u043e\u0433\u0438\u043a\u0435. \u0411\u0435\u0437 \u0440\u0435\u0437\u043a\u0438\u0445 \u0438\u0437\u043c\u0435\u043d\u0435\u043d\u0438\u0439, \u043f\u0440\u043e\u0441\u0442\u043e \u0441\u0443\u0437\u0438\u0442\u044c \u043f\u0440\u043e\u0431\u043b\u0435\u043c\u0443."

def _humanize_filtered_reply(text: str, flag_types: list[str]) -> str:
    text = re.sub(r"^(?:Выбери одну из двух опций|Выбери один из вариантов|Вот безопасный вариант):?\s*", "", text).strip()
    text = re.sub(r"\b[12]\.\s+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(flag_types) >= 3 and any(flag in flag_types for flag in {"unsupported_command", "unsupported_file_or_path", "unsupported_config_key", "unsupported_tool_or_provider"}):
        prefix = "Я бы сделала проще: "
        if not text.startswith(prefix):
            text = prefix + text[:1].lower() + text[1:]
    return text


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?\u3002])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]
