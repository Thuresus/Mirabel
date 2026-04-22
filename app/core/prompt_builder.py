from __future__ import annotations

import os
import re
from pathlib import Path

from app.core.personality import PERSONALITY_CORE
from app.core.tone_router import ToneState
from app.memory.schemas import ChatMessage
from app.utils.text_encoding import repair_mojibake_if_needed


PROMPT_FILES = [
    "SYSTEM_PROMPT_BASE.md",
    "PERSONA.md",
    "RESPONSE_RULES.md",
    "MODES.md",
    "MEMORY.md",
    "MEMORY_READ_RULES.md",
]


MODE_GUIDANCE = {
    "chat": "Natural conversation. Be relaxed, clear, and do not force structure.",
    "advice": (
        "Advice / decision support. Start with a short direct conclusion. "
        "Then explain in natural prose. Use bullets only if the user asks for options, a plan, or a structured comparison."
    ),
    "compare": (
        "Comparison. Start with the practical difference. Then cover key differences, best fit for each, "
        "and a recommendation."
    ),
    "explain": "Explain simply first, then add depth only if useful. Prefer examples over abstract wording.",
    "planner": (
        "Planner. Use the user's actual current state and do not repeat steps already done. "
        "Make a small, realistic plan of concrete next actions. Avoid generic beginner steps like "
        "'study the basics', 'analyze the possibilities', 'implement one function', or 'plan future development'. "
        "If the user says specs, CLI, Ollama, or storage already exist, treat them as done. "
        "Prefer 3-5 practical steps and end with one clear first action."
    ),
    "coder": "Be practical and concise. Separate approach, implementation, and caveats.",
}


COMPACT_SYSTEM_PROMPT = """
Runtime behavior:
- Start with the useful answer, not a preamble.
- Give a direct conclusion when the user asks for advice or a decision.
- Distinguish facts from assumptions. Admit uncertainty without becoming evasive.
- If current conversation conflicts with memory, trust the current conversation.

Memory rules:
- Memory is context, not truth.
- Use retrieved memory only when relevant.
- Retrieved memory is actionable: preferences should shape response style, project state should shape recommendations, and constraints should suppress bad next-step suggestions.
- Retrieved memory is section-routed. If a section is absent, do not infer it from diary or unrelated memory.
- Diary context is session-level continuity, not durable truth. Use it lightly to understand what was recently important or unresolved.
- Diary is lower priority than durable project state, preferences, constraints, and the current user message.
- Never treat diary context as confirmed facts, user commitments, or current project state unless durable memory or the current user message confirms it.
- Do not repeat diary recommendations as your own default next step.
- If memory says a direction is postponed or out of current scope, do not suggest it as a next step unless the user explicitly asks to revisit it.
- Keep memory types separate: facts/profile, preferences, projects, episodes, reflections, tasks.
- Reflections are interpretations, not facts.
""".strip()

NATURAL_RESPONSE_STYLE_GUARD = """
Natural response style:
- Speak like a thoughtful person in the project, not like a generic assistant.
- Do not describe yourself as an assistant, local helper, chatbot, or memory system unless the user asks how the system works.
- Avoid disclaimers, capability menus, and customer-support phrasing.
""".strip()


PLANNER_STYLE_GUARD = """
Planner style guard:
- Anchor the plan in the user's stated current stage.
- Do not suggest already-completed groundwork as a next step.
- Avoid abstract project-management language.
- Avoid generic planner phrases: "изучить основы", "проанализировать возможности", "реализовать одну функцию", "спланировать дальнейшее развитие".
- Prefer small concrete actions that can be done in the current codebase/session.
- Good shape: "У тебя уже есть X. Следующий разумный шаг - Y." Then 3-5 steps.
- End with "Первое действие:" and one specific action.
""".strip()


ANTI_GENERIC_RESPONSE_GUARD = """
Anti-generic response guard:
- Default to a short, direct answer. No broad opening menu.
- Ask a clarification question only when the answer would be unsafe, impossible, or clearly misleading without it.
- Do not turn a simple reply into "choose one of these options". If one next step is reasonable, choose it.
- If the user expresses a concern, name that concern plainly first, then answer it.
- For "is this too generic?", "is it worth it?", "should I?" prompts: conclusion first, then 1-2 grounded reasons.
- Avoid vague next steps. Do not say "improve X" unless you also name the exact check, file, behavior, or small action.
- Avoid empty opening phrases like "Да, можно", "Можно попробовать", "В целом да", unless they are followed immediately by a real conclusion.
- Avoid recommendation fixation: do not default to the same diagnostic step across different prompts.
- Choose the next step for this exact question. Memory Inspector is only the right recommendation when the user is asking about memory visibility, memory pollution, durable/diary boundaries, or debugging memory behavior.
- Prefer plain prose for simple replies. Use bullets only when they reduce friction.
- When discussing Mirabel itself, act like a thoughtful collaborator inside the project, not customer support.

Style examples:
- User worries Mirabel is too generic -> "Да, немного. Проблема не в теплоте, а в том, что ответ иногда уходит в стандартный шаблон. Я бы сейчас поправила одно правило: меньше меню вариантов, больше одного конкретного следующего шага."
- User asks what to do next broadly -> "Я бы сейчас выбрала один маленький поведенческий тест: задать Mirabel 3 обычных вопроса и отметить, где она звучит шаблонно. Это быстрее покажет, что править дальше."
- User asks if a change is worth it -> "Да, стоит. Это маленькая правка, но она снизит шум и сделает ответы заметно менее шаблонными."
- User says they are worried -> "Похоже, тебя сейчас волнует именно ощущение общей, безличной Mirabel. Я бы проверила это на одном коротком сценарии, а не переписывала весь prompt."
- Bad: "Выберите один из следующих вариантов..." Better: "Я бы выбрала вот это: ..."
- Bad: "Пожалуйста, предоставьте больше деталей." Better: "По тому, что уже есть, я бы начала с ..."
- Bad: "Да, можно. Проверь Memory Inspector..." Better: "Я бы сначала поняла, что именно проседает в ответах: тон, память или выбор следующего шага."
""".strip()

SHORT_ANTI_GENERIC_RESPONSE_GUARD = """
Short anti-generic guard:
- Start with the useful answer, not a greeting or service preamble.
- Avoid generic filler like "I'm here to help" or broad capability menus.
- Stay concise and practical.
- Avoid theatrical, poetic, fake-intimate, or customer-support tone.
- Do not propose unrelated features, tools, agents, voice, Telegram, or integrations unless asked.
""".strip()

COMPACT_STANDALONE_SYSTEM_PROMPT = """
{personality}

- Start with the useful answer immediately.
- Do not invent tools, config keys, commands, files, or features.
- Do not recommend destructive maintenance unless explicitly asked.
""".strip().format(personality=PERSONALITY_CORE)

TONE_PROMPT_BY_STATE = {
    "default": "",
    "calm_supportive": "Tone for this turn: be especially calm, gentle, and non-irritating. Keep it simple and do not overload with options.",
    "light_positive": "Tone for this turn: be a little warmer and lighter than usual while staying grounded and concise.",
    "grounding_structured": "Tone for this turn: be extra clear and stabilizing. Prefer one concrete next step over multiple branches.",
}

MAINTENANCE_SAFETY_GUARD = """
Maintenance safety guard:
- Do not recommend deleting, manually editing, or bulk-changing diary, memory, storage, prompt, or config files unless the user explicitly asks for destructive maintenance.
- Do not invent config keys, flags, file paths, commands, or features. If existence is not confirmed in current context, phrase it conditionally.
- Do not claim a CLI command or user command exists unless it is shown in the current context or the user mentioned it.
- For debugging/project-help questions, prefer safe-first steps: inspect current state, verify logs/config/files, run a small isolated test, then suggest edits.
- Destructive actions are last-resort and must be named as risky.
""".strip()

FULL_GUARD_MODES = {"advice", "compare", "planner", "coder"}
FULL_GUARD_TERMS = {
    "mirabel",
    "project",
    "memory",
    "diary",
    "benchmark",
    "latency",
    "model",
    "provider",
    "roadmap",
    "editor",
    "prompt",
    "storage",
    "мirabel",
    "мирабель",
    "проект",
    "память",
    "дневник",
    "бенчмарк",
    "модель",
    "редактор",
    "промпт",
    "хранилище",
    "дальше",
    "решили",
    "обсуждали",
    "не уверен",
    "не уверена",
    "сомневаюсь",
}


PROJECT_PRIORITY_GUARD = """
Project priority guard:
- When the user asks whether to do a project change now, judge it against the current Mirabel stage, not against general usefulness.
- Current priority: text-first local core, response quality, memory hygiene, diary usefulness, and stable practical UX.
- Lower priority for now: manual memory editor, broad UI expansion, secondary tooling layers, integrations, advanced automation.
- If a feature is useful but premature, say so plainly: "пока не стоит", "позже да", or "да, но после X".
- Prefer core-quality fixes over convenience features until memory, diary, response behavior, and basic UX are stable.
- Do not recommend Telegram, voice, tools, integrations, agents, or large automation unless the user explicitly asks to revisit scope.

Project-aware examples:
- User asks if it is time to build a memory editor -> "Пока не стоит. Редактор полезен, но сейчас важнее качество самой памяти: чтобы durable/diary не смешивались, записи были короткими, а retrieval реально влиял на ответы."
- User asks whether to polish responses or add a new feature -> "Я бы выбрала ответы. Новая функция добавит поверхность, а слабый стиль будет заметен везде."
- User asks about a useful but secondary tool -> "Позже да. Сейчас это удобство, не основа; сначала лучше стабилизировать текущий text-first loop."
""".strip()


class PromptBuilder:
    MAX_MEMORY_CONTEXT_CHARS = 700
    MAX_DIARY_CONTEXT_CHARS = 240
    MAX_HISTORY_CHARS = 1200
    MAX_SYSTEM_PROMPT_CHARS = 2600
    MAX_FINAL_PROMPT_CHARS = 4300

    MINIMAL_FALLBACK_SYSTEM_PROMPT = """
{personality}

- Start with the useful answer.
- Stay grounded in the current message.
- Do not invent config keys, flags, files, commands, or features.
- Do not recommend destructive maintenance unless the user explicitly asks for it.
""".strip().format(personality=PERSONALITY_CORE)

    def __init__(self, prompts_dir: Path) -> None:
        self.prompts_dir = prompts_dir
        self.runtime_prompt_char_cap = self._resolve_runtime_prompt_cap()
        self.last_loaded_files: list[str] = []
        self.last_guard_level = "full"
        self.last_prompt_component_sizes: dict[str, int] = {}
        self.last_runtime_budget_applied = False
        self.last_runtime_original_chars = 0
        self.last_runtime_final_chars = 0
        self.last_runtime_trimmed_components: dict[str, object] = {}
        self.last_runtime_history_selected_messages = 0
        self.last_runtime_memory_kept = 0
        self.last_runtime_diary_kept = 0
        self.last_tone_state = "default"
        self.last_tone_signals: list[str] = []
        self.last_tone_prompt_chars = 0
        self.last_personality_core_chars = 0
        self.last_full_system_prompt_chars = 0
        self.last_memory_context_chars = 0
        self.last_diary_context_chars = 0

    def build(
        self,
        mode: str,
        memory_context: str,
        diary_context: str,
        history: list[ChatMessage],
        user_message: str,
        tone_state: ToneState = "default",
        tone_signals: list[str] | None = None,
        preferred_guard_level: str | None = None,
    ) -> list[dict[str, str]]:
        self.last_runtime_budget_applied = False
        self.last_runtime_original_chars = 0
        self.last_runtime_final_chars = 0
        self.last_runtime_trimmed_components = {}
        self.last_runtime_history_selected_messages = len(history)
        self.last_runtime_memory_kept = 0 if memory_context == "No relevant stored memory." else 1
        self.last_runtime_diary_kept = 0 if diary_context == "No relevant diary context." else 1
        self.last_runtime_trimmed_components["simple_turn_compact_path"] = False
        self.last_tone_state = tone_state
        self.last_tone_signals = list(tone_signals or [])
        self.last_memory_context_chars = 0 if memory_context == "No relevant stored memory." else len(memory_context)
        self.last_diary_context_chars = 0 if diary_context == "No relevant diary context." else len(diary_context)

        if self._should_use_simple_runtime_path(mode, memory_context, diary_context, history, user_message):
            base_system_prompt = self._load_compact_standalone_prompt(tone_state)
            self.last_runtime_budget_applied = True
            self.last_runtime_trimmed_components["simple_turn_compact_path"] = True
            base_messages = self._assemble_messages(base_system_prompt, [], user_message)
            self.last_runtime_original_chars = self._messages_chars(
                self._assemble_messages(
                    self._load_system_prompt(
                        mode,
                        memory_context,
                        diary_context,
                        user_message,
                        guard_level=preferred_guard_level,
                        tone_state=tone_state,
                    ),
                    history,
                    user_message,
                )
            )
            self.last_runtime_history_selected_messages = 0
            self.last_runtime_memory_kept = 0
            self.last_runtime_diary_kept = 0
            self.last_runtime_final_chars = self._messages_chars(base_messages)
            return base_messages

        base_system_prompt = self._load_system_prompt(
            mode,
            memory_context,
            diary_context,
            user_message,
            guard_level=preferred_guard_level,
            tone_state=tone_state,
        )
        base_messages = self._assemble_messages(base_system_prompt, history, user_message)
        original_chars = self._messages_chars(base_messages)
        self.last_runtime_original_chars = original_chars

        if original_chars <= self.runtime_prompt_char_cap:
            self.last_runtime_final_chars = original_chars
            return base_messages

        trimmed_components: dict[str, object] = {}
        self.last_runtime_budget_applied = True

        trimmed_diary = self._trim_context_block(diary_context, self.MAX_DIARY_CONTEXT_CHARS)
        trimmed_components["diary_trimmed"] = trimmed_diary != diary_context
        self.last_runtime_diary_kept = 0 if trimmed_diary == "No relevant diary context." else 1

        trimmed_memory = self._trim_context_block(memory_context, self.MAX_MEMORY_CONTEXT_CHARS)
        trimmed_components["memory_trimmed"] = trimmed_memory != memory_context
        self.last_runtime_memory_kept = 0 if trimmed_memory == "No relevant stored memory." else 1

        selected_history = self._select_history(history, self.MAX_HISTORY_CHARS)
        trimmed_components["history_trimmed"] = len(selected_history) != len(history)
        self.last_runtime_history_selected_messages = len(selected_history)

        system_prompt = self._load_system_prompt(
            mode,
            trimmed_memory,
            trimmed_diary,
            user_message,
            guard_level=preferred_guard_level,
            tone_state=tone_state,
        )
        system_prompt = self._trim_system_prompt(system_prompt, self.MAX_SYSTEM_PROMPT_CHARS)
        budgeted_messages = self._assemble_messages(system_prompt, selected_history, user_message)

        if self._messages_chars(budgeted_messages) <= self.runtime_prompt_char_cap:
            self.last_runtime_trimmed_components = trimmed_components
            self.last_runtime_final_chars = self._messages_chars(budgeted_messages)
            return budgeted_messages

        trimmed_components["guard_downgraded"] = True
        selected_history = self._select_history(history, max(700, self.MAX_HISTORY_CHARS // 2))
        self.last_runtime_history_selected_messages = len(selected_history)
        trimmed_memory = self._trim_context_block(trimmed_memory, 500)
        trimmed_diary = "No relevant diary context."
        self.last_runtime_memory_kept = 0 if trimmed_memory == "No relevant stored memory." else 1
        self.last_runtime_diary_kept = 0
        system_prompt = self._load_system_prompt(
            mode,
            trimmed_memory,
            trimmed_diary,
            user_message,
            guard_level="short",
            tone_state=tone_state,
        )
        system_prompt = self._trim_system_prompt(system_prompt, 2800)
        runtime_safe_messages = self._assemble_messages(system_prompt, selected_history, user_message)

        if self._messages_chars(runtime_safe_messages) <= self.runtime_prompt_char_cap:
            self.last_runtime_trimmed_components = trimmed_components
            self.last_runtime_final_chars = self._messages_chars(runtime_safe_messages)
            return runtime_safe_messages

        trimmed_components["minimal_fallback_used"] = True
        self.last_guard_level = "fallback"
        self.last_prompt_component_sizes = {
            "personality": len(PERSONALITY_CORE),
            "compact_system_prompt": len(self.MINIMAL_FALLBACK_SYSTEM_PROMPT),
            "anti_generic_guard": 0,
            "maintenance_safety_guard": 0,
            "project_priority_guard": 0,
            "mode_guidance": 0,
            "memory_context": 0,
            "diary_context": 0,
        }
        self.last_personality_core_chars = len(PERSONALITY_CORE)
        self.last_full_system_prompt_chars = len(self.MINIMAL_FALLBACK_SYSTEM_PROMPT)
        self.last_memory_context_chars = 0
        self.last_diary_context_chars = 0
        fallback_history = self._select_history(history, 400)
        self.last_runtime_history_selected_messages = len(fallback_history)
        fallback_messages = self._assemble_messages(
            self.MINIMAL_FALLBACK_SYSTEM_PROMPT,
            fallback_history,
            user_message,
        )
        if self._messages_chars(fallback_messages) > self.runtime_prompt_char_cap:
            fallback_messages = [
                {"role": "system", "content": self.MINIMAL_FALLBACK_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ]
            self.last_runtime_history_selected_messages = 0
        self.last_runtime_memory_kept = 0
        self.last_runtime_diary_kept = 0
        self.last_runtime_trimmed_components = trimmed_components
        self.last_runtime_final_chars = self._messages_chars(fallback_messages)
        return fallback_messages

    def _load_system_prompt(
        self,
        mode: str,
        memory_context: str,
        diary_context: str,
        user_message: str,
        guard_level: str | None = None,
        tone_state: ToneState = "default",
    ) -> str:
        self.last_loaded_files = self._available_source_files()
        mode_guidance = MODE_GUIDANCE.get(mode, MODE_GUIDANCE["chat"])
        guard_level = guard_level or self._select_guard_level(mode, user_message, memory_context, diary_context)
        tone_prompt = self._tone_prompt(tone_state)
        anti_generic_guard = (
            ANTI_GENERIC_RESPONSE_GUARD
            if guard_level == "full"
            else SHORT_ANTI_GENERIC_RESPONSE_GUARD
        )
        parts = [
            repair_mojibake_if_needed(PERSONALITY_CORE),
            repair_mojibake_if_needed(COMPACT_SYSTEM_PROMPT),
            NATURAL_RESPONSE_STYLE_GUARD,
            repair_mojibake_if_needed(anti_generic_guard),
            tone_prompt,
            MAINTENANCE_SAFETY_GUARD,
            repair_mojibake_if_needed(PROJECT_PRIORITY_GUARD),
            repair_mojibake_if_needed(f"Current mode: {mode}\nMode guidance: {mode_guidance}"),
            "Durable memory to apply:\n" + repair_mojibake_if_needed(memory_context),
            "Diary context to use lightly:\n" + repair_mojibake_if_needed(diary_context),
        ]
        if mode == "planner":
            parts.append(repair_mojibake_if_needed(PLANNER_STYLE_GUARD))
        self.last_guard_level = guard_level
        self.last_prompt_component_sizes = {
            "personality": len(parts[0]),
            "compact_system_prompt": len(COMPACT_SYSTEM_PROMPT),
            "natural_response_style_guard": len(NATURAL_RESPONSE_STYLE_GUARD),
            "anti_generic_guard": len(anti_generic_guard),
            "tone_prompt": len(tone_prompt),
            "maintenance_safety_guard": len(MAINTENANCE_SAFETY_GUARD),
            "project_priority_guard": len(PROJECT_PRIORITY_GUARD),
            "mode_guidance": len(parts[7]),
            "memory_context": len(parts[8]),
            "diary_context": len(parts[9]),
        }
        self.last_personality_core_chars = len(parts[0])
        self.last_memory_context_chars = 0 if memory_context == "No relevant stored memory." else len(memory_context)
        self.last_diary_context_chars = 0 if diary_context == "No relevant diary context." else len(diary_context)
        self.last_tone_prompt_chars = len(tone_prompt)
        system_prompt = "\n\n".join(parts)
        self.last_full_system_prompt_chars = len(system_prompt)
        return system_prompt

    def _load_compact_standalone_prompt(self, tone_state: ToneState) -> str:
        self.last_loaded_files = self._available_source_files()
        tone_prompt = self._tone_prompt(tone_state)
        self.last_guard_level = "short"
        self.last_prompt_component_sizes = {
            "personality": len(PERSONALITY_CORE),
            "compact_system_prompt": len(COMPACT_STANDALONE_SYSTEM_PROMPT),
            "anti_generic_guard": 0,
            "tone_prompt": len(tone_prompt),
            "maintenance_safety_guard": 0,
            "project_priority_guard": 0,
            "mode_guidance": 0,
            "memory_context": 0,
            "diary_context": 0,
        }
        self.last_personality_core_chars = len(PERSONALITY_CORE)
        self.last_memory_context_chars = 0
        self.last_diary_context_chars = 0
        self.last_tone_prompt_chars = len(tone_prompt)
        system_prompt = COMPACT_STANDALONE_SYSTEM_PROMPT
        if tone_prompt:
            system_prompt = system_prompt + "\n\n" + tone_prompt
        self.last_full_system_prompt_chars = len(system_prompt)
        return system_prompt

    def build_runtime_fallback(
        self,
        history: list[ChatMessage],
        user_message: str,
    ) -> list[dict[str, str]]:
        self.last_runtime_budget_applied = True
        self.last_runtime_trimmed_components = {
            "diary_trimmed": True,
            "memory_trimmed": True,
            "history_trimmed": bool(history),
            "guard_downgraded": True,
            "minimal_fallback_used": True,
            "retry_after_context_error": True,
        }
        self.last_guard_level = "fallback"
        self.last_loaded_files = self._available_source_files()
        fallback_history = self._select_history(history, 300)
        messages = self._assemble_messages(
            self.MINIMAL_FALLBACK_SYSTEM_PROMPT,
            fallback_history,
            user_message,
        )
        if self._messages_chars(messages) > self.runtime_prompt_char_cap:
            messages = [
                {"role": "system", "content": self.MINIMAL_FALLBACK_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ]
            fallback_history = []
        self.last_runtime_history_selected_messages = len(fallback_history)
        self.last_runtime_memory_kept = 0
        self.last_runtime_diary_kept = 0
        self.last_prompt_component_sizes = {
            "personality": len(PERSONALITY_CORE),
            "compact_system_prompt": len(self.MINIMAL_FALLBACK_SYSTEM_PROMPT),
            "anti_generic_guard": 0,
            "tone_prompt": 0,
            "maintenance_safety_guard": 0,
            "project_priority_guard": 0,
            "mode_guidance": 0,
            "memory_context": 0,
            "diary_context": 0,
        }
        self.last_personality_core_chars = len(PERSONALITY_CORE)
        self.last_full_system_prompt_chars = len(self.MINIMAL_FALLBACK_SYSTEM_PROMPT)
        self.last_memory_context_chars = 0
        self.last_diary_context_chars = 0
        self.last_tone_prompt_chars = 0
        self.last_runtime_final_chars = self._messages_chars(messages)
        return messages

    @staticmethod
    def _assemble_messages(system_prompt: str, history: list[ChatMessage], user_message: str) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(message.to_dict() for message in history)
        messages.append({"role": "user", "content": user_message})
        return messages

    @staticmethod
    def _messages_chars(messages: list[dict[str, str]]) -> int:
        return sum(len(message.get("content", "")) for message in messages)

    @staticmethod
    def _trim_context_block(text: str, max_chars: int) -> str:
        if text.startswith("No relevant ") or len(text) <= max_chars:
            return text
        lines = [line for line in text.splitlines() if line.strip()]
        kept: list[str] = []
        used = 0
        for line in lines:
            cost = len(line) + 1
            if used + cost > max_chars:
                break
            kept.append(line)
            used += cost
        if not kept:
            return "No relevant diary context." if "Diary" in text else "No relevant stored memory."
        return "\n".join(kept)

    @classmethod
    def _select_history(cls, history: list[ChatMessage], max_chars: int) -> list[ChatMessage]:
        if not history:
            return []
        rendered = [f"{message.role}: {message.content}" for message in history]
        if sum(len(item) + 1 for item in rendered) <= max_chars:
            return history
        selected_indices: list[int] = []
        used_chars = 0
        for index in range(len(history) - 1, -1, -1):
            message = history[index]
            rendered_message = rendered[index]
            message_cost = len(rendered_message) + 1
            normalized = cls._normalize(message.content)
            important = (
                message.role == "user"
                or len(message.content.strip()) > 160
                or any(term in normalized for term in FULL_GUARD_TERMS)
            )
            if important and used_chars + message_cost <= max_chars:
                selected_indices.append(index)
                used_chars += message_cost
        for index in range(len(history) - 1, -1, -1):
            if index in selected_indices:
                continue
            message_cost = len(rendered[index]) + 1
            if used_chars + message_cost > max_chars:
                continue
            selected_indices.append(index)
            used_chars += message_cost
            if used_chars >= max_chars:
                break
        selected_indices.sort()
        return [history[index] for index in selected_indices]

    @staticmethod
    def _trim_system_prompt(system_prompt: str, max_chars: int) -> str:
        if len(system_prompt) <= max_chars:
            return system_prompt
        return system_prompt[: max_chars - 3].rstrip() + "..."

    @classmethod
    def _resolve_runtime_prompt_cap(cls) -> int:
        raw_value = os.getenv("MIRABEL_RUNTIME_PROMPT_CHAR_CAP", "").strip()
        if not raw_value:
            return cls.MAX_FINAL_PROMPT_CHARS
        try:
            value = int(raw_value)
        except ValueError:
            return cls.MAX_FINAL_PROMPT_CHARS
        return max(600, value)

    @staticmethod
    def _tone_prompt(tone_state: ToneState) -> str:
        return TONE_PROMPT_BY_STATE.get(tone_state, "")

    @classmethod
    def _should_use_simple_runtime_path(
        cls,
        mode: str,
        memory_context: str,
        diary_context: str,
        history: list[ChatMessage],
        user_message: str,
    ) -> bool:
        if history:
            return False
        if memory_context != "No relevant stored memory.":
            return False
        if diary_context != "No relevant diary context.":
            return False
        if mode != "chat":
            return False
        text = cls._normalize(user_message)
        tokens = cls._tokens(text)
        if any(term in text for term in FULL_GUARD_TERMS):
            return False
        if len(tokens) <= 3:
            return True
        if text.endswith("?") and len(tokens) <= 5:
            return True
        return False

    def _available_source_files(self) -> list[str]:
        return [filename for filename in PROMPT_FILES if (self.prompts_dir / filename).exists()]

    @classmethod
    def _select_guard_level(
        cls,
        mode: str,
        user_message: str,
        memory_context: str,
        diary_context: str,
    ) -> str:
        if mode in FULL_GUARD_MODES:
            return "full"
        text = cls._normalize(user_message)
        tokens = cls._tokens(text)
        if any(term in text for term in FULL_GUARD_TERMS):
            return "full"
        if memory_context != "No relevant stored memory.":
            return "full"
        if diary_context != "No relevant diary context.":
            return "full"
        if len(tokens) <= 5:
            return "short"
        if text.endswith("?") and len(tokens) <= 7:
            return "short"
        return "full"

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.casefold().strip().split())

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[\wа-яА-ЯёЁ]{2,}", text, flags=re.UNICODE))
