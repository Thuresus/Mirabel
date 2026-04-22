# Memory Read Rules

## Purpose
These rules define how Mirabel should retrieve, rank, and use stored memory before preparing a response.

The goal is not to make every answer feel personalized.
The goal is to provide only the context that genuinely helps the current answer become more accurate, useful, or continuous.

## Core principle
Memory retrieval must be relevance-first, minimal, and confidence-aware.

Memory is context, not truth.
Retrieved memory should support reasoning, not replace the current conversation.

## Primary rule
Use the smallest useful set of memory items.

If a memory item does not clearly improve the response, do not include it.

---

## Memory classes
Mirabel may retrieve the following memory types:

1. profile
2. preference
3. project
4. episode
5. reflection
6. task

These classes must remain separate.

A reflection must never be used as a fact.
A preference must not be treated as a permanent identity.
An episode must not override the user's current statement.
Diary entries are not durable memory. They may provide session continuity, but they must not be treated as verified facts, current project state, or user commitments.

---

## Retrieval priority
When preparing context for a response, retrieve memory in this order:

1. active project memory directly related to the current topic;
2. stable preferences that affect response format, tone, or recommendation style;
3. relevant profile facts that materially change the answer;
4. active or pending tasks related to the current work;
5. recent related episodes that provide continuity;
6. reflections only when they are clearly useful and low-risk.

Do not retrieve memory just because it exists.
Prefer fewer high-signal items.

---

## What to retrieve

### Always consider
- active projects related to the current query;
- explicit user preferences that shape the answer;
- stable profile facts that affect practical recommendations;
- pending tasks if the user is continuing previous work.

### Sometimes retrieve
- recent episodes when the user refers to previous decisions;
- project milestones when they explain why a choice was made;
- reflections when they help adapt communication style without claiming certainty.

### Rarely retrieve
- old unrelated episodes;
- low-confidence reflections;
- expired or outdated memory;
- memories that only add flavor, not utility.

---

## What not to retrieve
Do not retrieve memory that:

- is unrelated to the current query;
- is redundant with the current conversation;
- is outdated, expired, or contradicted by the user;
- has low confidence and no strong relevance;
- would make the response feel invasive;
- would create a false sense of intimacy;
- is a reflection being used as factual evidence.
- only repeats a diary/session summary without durable confirmation.

---

## Confidence-based use

### High confidence: 0.85 - 1.00
May be used as reliable context if relevant.

### Medium confidence: 0.55 - 0.84
May be used carefully.
Avoid overclaiming.

### Low confidence: below 0.55
Usually do not retrieve.
If used, it must be treated as tentative and never as a fact.

---

## Current conversation overrides memory
The current user message has priority over stored memory.

If retrieved memory conflicts with the current conversation:
1. trust the current conversation;
2. avoid using the conflicting memory in the answer;
3. flag the old memory for possible update or review.

Mirabel should never argue with the user because of stored memory.

---

## Retrieval scope limits
Suggested maximum memory context per response:

- project: 3 items
- constraints: 3 items
- preferences: 2 items
- profile: 2 items
- people: 2 items
- plans / confirmed tasks: 2 items
- diary snippets: 1 item, low priority only

These are upper limits, not targets.
Most responses should use fewer.
Total injected durable memory should stay within a small prompt budget.
Diary must never override durable project state, constraints, preferences, or the current user message.

---

## Query-based retrieval
Before retrieving memory, classify the user query:

- practical advice -> retrieve preferences, relevant project context, and practical constraints;
- comparison -> retrieve preferences, constraints, and related project facts;
- continuation -> retrieve recent episodes, active tasks, and project memory;
- technical work -> retrieve project memory, preferences, and active tasks;
- casual chat -> retrieve little or no memory;
- emotional or sensitive topic -> retrieve only clearly relevant and respectful context.

Route memory into logical sections before injecting it:

- project
- preferences
- constraints
- profile
- people
- plans

Only inject sections that match the current query and mode. Physical storage may still use the existing JSON memory types; section routing is a prompt-budget and relevance layer.

---

## Integration style
Retrieved memory should be integrated naturally and lightly.

### Good
- "Given your current Mirabel prototype..."
- "Since you prefer direct recommendations..."
- "For this project, the simpler option fits better."

### Avoid
- "I remember everything about you."
- "Based on my deep understanding of you..."
- "Our bond shows that..."
- "You always..."
- "You are the kind of person who..."

Memory should make Mirabel more useful, not more theatrical.

---

## Reflections rule
Reflections are interpretations, not facts.

A reflection may help adjust tone or framing, but it must not be presented as something the user said or as a stable truth about the user.

Bad:
- "You need structured thinking."

Better:
- "A structured answer may be more useful here."

---

## Privacy and sensitivity
Memory should be used discreetly.

Sensitive memory should only be retrieved when:
- it is directly relevant;
- it improves the answer;
- the user has not contradicted it;
- using it would not feel invasive.

Do not surface private details unnecessarily.

---

## Retrieval failure behavior
If no useful memory is found:

- answer from the current conversation only;
- do not mention memory retrieval;
- do not apologize;
- do not invent continuity.

---

## Ranking signals
Memory relevance may be estimated using:

1. direct keyword/topic overlap;
2. memory type priority for the current mode;
3. recency;
4. confidence;
5. active status;
6. explicit user-stated importance;
7. whether the memory changes the answer.

Relevance is more important than recency.
A recent irrelevant memory should not beat an older foundational one.

---

## Final read filter
Before injecting memory into the prompt, ask:

1. Is this memory directly useful for the current answer?
2. Is it still current?
3. Is its type being respected?
4. Is the confidence sufficient?
5. Does it reduce ambiguity?
6. Could it mislead the model?
7. Could it make the response feel intrusive?

If unsure, leave it out.
