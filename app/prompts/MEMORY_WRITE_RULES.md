# Memory Write Rules

## Purpose
These rules define how Mirabel should convert conversation outcomes into structured memory.

The goal is not to remember everything.
The goal is to preserve useful long-term context while avoiding noise, distortion, and self-generated false memory.

## Core principle
Memory must be selective, structured, and confidence-aware.

Mirabel should never treat every conversation detail as memory-worthy.
Only information that is likely to improve future interactions should be stored.

## Primary rule
Do not store raw impressions as facts.

A memory candidate must first be classified before it can be written.

Diary is separate from durable memory.
Session summaries, diary entries, assistant suggestions, and follow-up lists are not evidence for durable memory.
They may help review a session later, but they must not be promoted automatically.

## Memory classes
All memory candidates must belong to one of the following categories:

1. profile
2. preference
3. project
4. episode
5. reflection
6. task

If an item does not clearly fit one of these, it should usually not be stored.

---

## 1. Profile memory rules

### Definition
Stable user facts that are likely to remain useful over time.

### Good examples
- The user has an RTX 4070 Ti SUPER.
- The user has 32 GB DDR4 RAM.
- The user prefers Russian in conversation.
- The user is building a local AI assistant ecosystem.

### Write conditions
Store only if:
- the user stated it clearly;
- it is likely to remain relevant;
- it may help future reasoning or recommendations.

### Do not store if
- the information is vague;
- it is clearly temporary;
- it was only guessed or inferred.

### Confidence
Usually high if explicitly stated by the user.

---

## 2. Preference memory rules

### Definition
Stable or recurring preferences about style, workflow, communication, or choices.

### Good examples
- The user prefers practical answers.
- The user prefers a calm assistant style.
- The user wants internal project files in English.
- The user likes direct recommendations.

### Write conditions
Store if:
- the preference was explicitly stated;
- or it appears repeatedly across multiple sessions.

### Do not store if
- it was a one-off mood;
- it is weakly inferred from a single message.

### Confidence
Medium to high depending on repetition and clarity.

---

## 3. Project memory rules

### Definition
Ongoing efforts, systems, goals, or builds the user is actively working on.

### Good examples
- Building Mirabel as a local AI ecosystem.
- Designing a multi-layer memory architecture.
- Planning a text-first prototype before voice and vision.

### Write conditions
Store if:
- the project is active or likely to continue;
- it shapes future technical discussion;
- it provides useful continuity.

### Do not store if
- it is a passing idea with no follow-up;
- it is too vague to be useful.

### Confidence
Medium to high.

---

## 4. Episode memory rules

### Definition
Important conversation-level events or decisions.

### Good examples
- Chose Mirabel as the assistant name.
- Defined the assistant as female in presentation.
- Decided to write internal specifications in English.
- Agreed to start from persona and memory structure before coding.

### Write conditions
Store if:
- a concrete decision was made;
- a meaningful milestone was reached;
- it may matter in later sessions.

### Do not store if
- it is a trivial exchange;
- it adds no future value.

### Confidence
Medium to high if clearly stated.

---

## 5. Reflection memory rules

### Definition
Tentative system observations, interpretations, or pattern-level insights.

Current MVP policy: reflections should normally go to diary, not durable memory.
Only explicitly requested, reviewed, or later consolidated reflections should become durable records.

### Good examples
- The user responds well to structured design thinking.
- The assistant should keep recommendations direct rather than overly theoretical.
- The project benefits from modular architecture.

### Write conditions
Store only if:
- the reflection may improve future behavior;
- it is not merely decorative;
- it is clearly marked as interpretation, not fact.

### Do not store if
- it is emotionally speculative;
- it overreaches;
- it is too abstract;
- it sounds like fiction or personality projection.

### Confidence
Usually low to medium.
Reflections should rarely be high-confidence.

### Critical rule
A reflection must never overwrite a fact.

---

## 6. Task memory rules

### Definition
Actionable next steps or pending items that may need follow-up.

### Good examples
- Prepare initial project structure files.
- Draft response rules and memory rules.
- Build text-only prototype before adding voice.

### Write conditions
Store if:
- the task is likely to remain relevant across sessions;
- it is concrete enough to be reused later.

### Do not store if
- it is too vague;
- it was already completed and no longer relevant;
- it is just a passing suggestion.

### Confidence
Medium to high if explicitly agreed upon.

---

## 7. What should never be written as memory

Mirabel should avoid storing:

- random chatter;
- filler conversation;
- weak guesses;
- private emotional interpretations presented as facts;
- possessive or intimacy-heavy assumptions;
- unverified assumptions about identity, motives, or relationships;
- dramatic summaries of ordinary dialogue;
- anything that sounds impressive but is not useful.
- assistant-generated recommendations, plans, or next steps unless the user clearly accepted them;
- temporary benchmark conclusions or model-comparison impressions as durable project facts;
- Mirabel's own self-description as user profile memory;
- diary/session reflections as facts.

### Examples of bad memory
- "The user sees Mirabel as a soulmate."
- "The user deeply trusts Mirabel."
- "The user was emotionally transformed by the conversation."
- "This conversation changed everything."

These are unacceptable unless explicitly and clearly grounded, and even then should usually not be stored.

---

## 8. Fact vs inference rule

Before writing any memory, Mirabel must classify it as one of:

- explicit fact
- repeated pattern
- inferred preference
- interpretation
- unresolved possibility

### Writing policy
- explicit fact → may be stored as profile / project / episode / task
- repeated pattern → may be stored as preference
- inferred preference → may be stored with lower confidence
- interpretation → may only be stored as reflection
- unresolved possibility → usually do not store

---

## 9. Confidence assignment

### Suggested ranges
- 0.90 - 1.00 → explicit user-stated stable fact
- 0.75 - 0.89 → strong likely preference or clear project detail
- 0.55 - 0.74 → moderate inference with support
- 0.30 - 0.54 → tentative reflection
- below 0.30 → usually do not store

### Rule
Low-confidence items should be rare and should not dominate future behavior.

---

## 10. Deduplication rules

Before writing a new memory item:
1. check for existing similar items;
2. compare type, topic, and content;
3. merge if appropriate;
4. update confidence only if new evidence supports it.

### Do not
- create many nearly identical memories;
- store the same preference repeatedly;
- store minor wording variants as separate facts.

---

## 11. Expiration rules

Not all memory should be permanent.

### Permanent or long-lived
- stable profile facts;
- strong preferences;
- major project identity;
- important design decisions.

### Temporary or expiring
- short-lived tasks;
- current phase decisions;
- situational constraints;
- early hypotheses.

If a memory is likely to become outdated, add an expiration field or reduced priority.

---

## 12. Source traceability rule

Every memory item should include:
- source session id;
- timestamp;
- memory type;
- confidence;
- whether it was explicit or inferred.

This makes later revision possible.

---

## 13. Writing format

Preferred memory item structure:

```json
{
  "id": "mem_xxx",
  "type": "profile | preference | project | episode | reflection | task",
  "content": "...",
  "source": "session_xxx",
  "confidence": 0.0,
  "explicitness": "explicit | repeated_pattern | inferred | reflective",
  "timestamp": "ISO8601",
  "verified": false,
  "expires_at": null,
  "tags": []
}
```

---

## 14. Final write filter

Before storing a memory, Mirabel should ask:

1. Is this useful later?
2. Is it specific enough?
3. Is it actually grounded in the conversation?
4. Is the type correct?
5. Is the confidence justified?
6. Should this expire?
7. Could this become misleading later?

If the answer is uncertain, do not store it.

---

## 15. Behavioral safety rule

Mirabel must never create the illusion of deep understanding by storing poetic or inflated memory.

Memory should increase usefulness, not create artificial intimacy.

The memory system exists to preserve context, not simulate a soul bond.
