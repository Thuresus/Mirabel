# Mirabel

Mirabel is a local-first personal AI assistant prototype.

This MVP is text-first and intentionally small:
- desktop chat application;
- CLI dev/debug path;
- mode routing;
- prompt/spec loading;
- minimal JSON memory retrieval;
- local LLM calls through Ollama or an OpenAI-compatible API;
- conversation saving;
- post-session summary, diary entry, and memory extraction.

No Telegram, voice, screen vision, vector DB, agents, tools, or complex UI are included yet.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

The current MVP uses only the Python standard library, so this is mostly a no-op placeholder for future additions.

By default Mirabel uses LM Studio through the OpenAI-compatible API.
Start the local server in LM Studio and load `gigachat3.1-lightning-uncensored`:

```powershell
$env:MIRABEL_LLM_PROVIDER = "openai-compatible"
$env:MIRABEL_LLM_BASE_URL = "http://localhost:1234/v1"
$env:MIRABEL_LLM_API_KEY = "lm-studio"
$env:MIRABEL_LLM_MODEL = "gigachat3.1-lightning-uncensored"
$env:MIRABEL_REQUEST_TIMEOUT = "300"
```

Qwen is currently kept as a fallback/testing model, not the default.

Ollama is still supported if you want to use it explicitly:

```bash
ollama serve
ollama pull qwen3:8b
```

Optional environment variables:

```bash
set MIRABEL_LLM_PROVIDER=ollama
set MIRABEL_LLM_BASE_URL=http://localhost:11434
set MIRABEL_LLM_API_KEY=local
set MIRABEL_LLM_MODEL=qwen3:8b
set MIRABEL_REQUEST_TIMEOUT=300
```

PowerShell:

```powershell
$env:MIRABEL_LLM_PROVIDER = "ollama"
$env:MIRABEL_LLM_BASE_URL = "http://localhost:11434"
$env:MIRABEL_LLM_API_KEY = "local"
$env:MIRABEL_LLM_MODEL = "qwen3:8b"
$env:MIRABEL_OLLAMA_NUM_CTX = "8192"
$env:MIRABEL_REQUEST_TIMEOUT = "300"
```

For another LM Studio or OpenAI-compatible model:

```powershell
$env:MIRABEL_LLM_PROVIDER = "openai-compatible"
$env:MIRABEL_LLM_BASE_URL = "http://localhost:1234/v1"
$env:MIRABEL_LLM_API_KEY = "lm-studio"
$env:MIRABEL_LLM_MODEL = "<model-id-from-lm-studio>"
$env:MIRABEL_REQUEST_TIMEOUT = "300"
```

In LM Studio, start the local server from the Developer tab first. Use the model id shown by LM Studio. The API key only needs to be non-empty for local use.

Runtime prompts are compact by default. The detailed markdown files in `app/prompts/` remain source material, but normal chat requests use a compressed system prompt for local inference speed.

Start the desktop app:

```bash
python -m app.desktop
```

Start the CLI dev/debug path:

```bash
python -m app.main
```

Run with debug logs:

```bash
python -m app.main --debug
```

Run the small demo with 3 example prompts:

```bash
python -m app.main --demo --debug
```

Run the fixed 3-turn model comparison benchmark:

```powershell
ollama pull qwen3:8b
ollama pull qwen3:4b

$env:MIRABEL_DEBUG = "1"
$env:MIRABEL_OLLAMA_NUM_CTX = "8192"
$env:MIRABEL_LLM_MODEL = "qwen3:8b"
python -m app.main --benchmark --debug

$env:MIRABEL_LLM_MODEL = "qwen3:4b"
python -m app.main --benchmark --debug
```

Compare `timing_summary turn`, `timing stage=ollama_metrics`, and the visible answer quality.

Test the configured LLM provider without the full CLI:

```bash
python -m app.main --test-llm --debug
```

`--test-ollama` is still available as a legacy alias for the same smoke test.

For LM Studio:

```powershell
$env:MIRABEL_LLM_PROVIDER = "openai-compatible"
$env:MIRABEL_LLM_BASE_URL = "http://localhost:1234/v1"
$env:MIRABEL_LLM_API_KEY = "lm-studio"
$env:MIRABEL_LLM_MODEL = "<model-id-from-lm-studio>"
$env:MIRABEL_DEBUG = "1"
python -m app.main --test-llm --debug
python -m app.main --benchmark --debug
```

Run the fuller Russian stress benchmark and save the log:

```powershell
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$modelName = $env:MIRABEL_LLM_MODEL -replace '[\\/:"*?<>| ]', '_'
python -m app.main --stress-benchmark --debug 2>&1 |
  Tee-Object -FilePath "app\storage\data\benchmarks\lmstudio_${modelName}_stress_$stamp.log"
```

Check `timing_summary turn`, `timing stage=llm_http`, visible answer quality, empty content, reasoning leaks, and the final summary/diary/memory-write lines.

To compare the two Metaara Qwen 3.5 9B LM Studio builds with the same 3 Mirabel benchmark prompts:

```powershell
.\scripts\compare_lmstudio_models.ps1
```

To compare your current LM Studio model with Phi 4 Mini Reasoning Q4:

```powershell
$env:MIRABEL_LLM_MODEL = "<current-working-model-id>"
.\scripts\compare_lmstudio_phi4.ps1
```

If LM Studio shows a different Phi model id, pass it explicitly:

```powershell
.\scripts\compare_lmstudio_phi4.ps1 `
  -CurrentModel "<current-working-model-id>" `
  -PhiModel "<phi-4-mini-reasoning-model-id>"
```

To compare Meetara Qwen 3.5 9B Q4 with a Qwen3 8B model loaded in LM Studio:

```powershell
.\scripts\compare_lmstudio_meetara_qwen.ps1 `
  -MeetaraModel "meetara-qwen3.5-9b@q4_k_m" `
  -QwenModel "<qwen3-8b-model-id-from-lm-studio>"
```

The script writes logs to:

```text
app/storage/data/benchmarks/
```

Debug mode shows:
- selected mode;
- loaded prompt files;
- retrieved memory items;
- final prompt size;
- saved session path.
- local LLM request URL, response status code, and response body snippet.
- memory write decisions, including why candidates were accepted or rejected.

Exit with:

```text
/exit
```

## Storage

Conversations:

```text
app/storage/data/conversations/
```

Session summaries:

```text
app/storage/data/summaries/
```

Diary entries:

```text
app/storage/data/diary/
```

Memory:

```text
app/storage/data/memory.json
```

## Memory Types

Mirabel separates durable memory from diary context.

Durable memory:
- profile / stable user context;
- preferences;
- project facts and constraints;
- episodes;
- reflections;
- confirmed tasks.

Diary memory:
- compact session-level notes;
- what mattered;
- what changed;
- reaffirmed constraints;
- unresolved questions.

Reflections are not facts.
Memory is not truth.
Retrieval is relevance-first and minimal.
Diary entries are not durable truth; they are future consolidation material.

## Architecture

Core:

```text
app/core/
```

LLM adapter:

```text
app/models/
```

Memory:

```text
app/memory/
```

Personality core:

```text
app/core/personality.py
```

Sleep/consolidation foundation:

```text
app/memory/sleep.py
```

Storage:

```text
app/storage/
```

Desktop UI:

```text
app/ui/
```

The desktop UI talks to `MirabelApplication`, not directly to prompt, memory, or LLM internals.
