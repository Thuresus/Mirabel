from __future__ import annotations

from app.memory.schemas import ChatMessage
from app.models.llm_client import LLMClient


class Summarizer:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def summarize(self, messages: list[ChatMessage]) -> str:
        transcript = "\n".join(f"{message.role}: {message.content}" for message in messages)
        prompt = f"""
Summarize this Mirabel session in English.

Keep it concise, practical, and non-dramatic.
Maximum length: 180 words.
Include:
- Summary: 1-3 bullets
- Decisions: only concrete decisions
- Open questions: only if any
- Follow-up tasks: only if any

Transcript:
{transcript}
""".strip()
        return self.llm.complete(
            [
                {"role": "system", "content": "You write concise post-dialogue summaries."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
