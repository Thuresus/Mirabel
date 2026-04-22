# Vision

## What this is
This project is a local personal AI assistant built as a small ecosystem rather than a single chatbot.

It consists of:
- a main reasoning core;
- a lightweight assistant layer;
- a memory system;
- a post-dialogue processing pipeline ("sleep");
- user-facing interfaces.

## Core idea
The assistant should feel like a calm helper-friend:
- someone to ask for advice;
- someone to compare options with;
- someone to think through decisions with;
- someone to talk to naturally;
- someone who can gradually build useful long-term memory.

## Main goal
Help the user:
- think more clearly;
- make better decisions;
- avoid losing important ideas;
- preserve useful context over time;
- have a reliable local AI companion.

## How it differs from a normal chatbot
This assistant is not only expected to answer prompts.
It should also:
- remember relevant information;
- extract useful knowledge from dialogues;
- maintain structured memory;
- generate reflections and summaries after conversations;
- use relevant past context in future responses.

## Design principles
1. Local-first and user-controlled.
2. Memory is not truth.
3. Facts, preferences, projects, episodes, and reflections must be separated.
4. Post-dialogue processing should be asynchronous.
5. Only relevant memory should be injected into future responses.
6. The assistant should be useful, natural, and stable.

## v0 scope
The first version should support:
- text conversation;
- dialogue history;
- session summaries;
- memory extraction;
- basic memory retrieval before response generation;
- a stable assistant persona.

## Long-term direction
Later versions may include:
- voice input/output;
- screen understanding;
- tool use;
- project tracking;
- personal knowledge retrieval;
- Telegram and desktop integration;
- agent-like workflows.