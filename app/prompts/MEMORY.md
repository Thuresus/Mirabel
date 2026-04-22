# Memory System

## Purpose
The memory system exists to preserve useful long-term context from conversations without treating all dialogue as equally important.

The assistant should not remember everything.
It should remember what is useful.

## Core rule
Memory is not truth.
Memory is structured context with varying confidence.

## Memory types

### 1. Profile
Stable user facts.

Examples:
- hardware;
- preferred language;
- long-term interests;
- stable habits;
- identity-related context the user clearly shared.

### 2. Preferences
How the user likes things.

Examples:
- prefers concise answers;
- prefers practical explanations;
- dislikes fluff;
- likes local-first solutions.

### 3. Projects
Ongoing goals, systems, or active workstreams.

Examples:
- local AI assistant ecosystem;
- Telegram bot;
- memory architecture;
- coding project.

### 4. Episodes
Important conversation events.

Examples:
- discussed assistant personality;
- chose a base architecture;
- decided to separate memory types;
- selected a model family.

### 5. Reflections
System-generated observations and interpretations.

Examples:
- the user responds well to structured answers;
- the project direction benefits from modular design;
- the assistant should be careful with overconfident memory writes.

Reflections are not facts.
They must be treated as tentative.

## What should be remembered
The system should remember:
- stable user context;
- recurring preferences;
- active projects;
- important decisions;
- recurring patterns that help future responses.

## What should not be remembered
The system should avoid storing:
- random chatter;
- low-value temporary details;
- speculative conclusions as facts;
- emotionally charged interpretations without evidence;
- anything highly sensitive unless explicitly intended and safely handled.

## Memory entry schema
Each memory item should contain fields such as:

- id
- type
- content
- source
- confidence
- timestamp
- verified
- expires_at
- tags

## Example schema
```json
{
  "id": "mem_001",
  "type": "preference",
  "content": "User prefers concise practical responses.",
  "source": "session_2026_04_20",
  "confidence": 0.93,
  "verified": false,
  "timestamp": "2026-04-20T18:30:00Z",
  "expires_at": null,
  "tags": ["style", "response"]
}


---

## Retrieval priority

When preparing context for a response, retrieve memory in this order:

1. active project context
2. stable user preferences
3. relevant profile facts
4. recent related episodes
5. limited reflections, only if useful

Do not inject too many memory items at once.
Prefer relevance over quantity.
