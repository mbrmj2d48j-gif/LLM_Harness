# Ollama Chat (GUI) — Canvas First / Physical Reset

A single-window, standard-library-only chat client for a local Ollama model.
Every turn runs a **project-scoped multi-file file-tool loop** against an active
project folder, and an **engineering SIM** records ratings, distills lessons,
and injects the most relevant ones back into future prompts.

Designed to make sustained local coding practical on memory-constrained hardware:
work incrementally, preserve progress between tasks, and renew the context when
needed instead of treating a full context window as the end of a project.

No third-party Python packages are required (tkinter + urllib and other standard
library modules). Ollama and a compatible model are required separately.

## Run

* Windows: double-click `launch.bat`, or run `py -3 gui.py` from this folder.
* macOS / Linux: from the harness folder, run `python3 gui.py` with Python,
Tkinter and Ollama installed. These platforms have not been tested with this
build; `launch.bat` is Windows-only.
* Python 3.10+ recommended.
* Node.js LTS must be installed and available on `PATH` to use `run\\\\\\\_javascript`.
* Run regression tests with `py -3 -m unittest discover -s tests` on Windows,
or `python3 -m unittest discover -s tests` on macOS / Linux. The suite includes
core file/SIM tests and mocked Ollama unload tests.
* Ollama must be running and reachable, for example via `ollama serve` in a
terminal (if an Ollama server is not already running). The default endpoint is `http://localhost:11434`;
a custom host/port can be set on the **Settings** page (persisted to
`bench\\\\\\\_settings.json`). The `OLLAMA\\\\\\\_HOST` environment variable takes
precedence over the saved host setting when present.

## Project layout

Live modules loaded by the GUI:

* `gui.py` — the app: chat window, inline rating bar, and in-window pages for
Project, SIM, and Settings (no pop-ups), a day/night theme toggle, and a
live context meter, memory controls, and per-answer stats line (tokens, tok/s,
GPU/CPU split when reported). Owns the streamed tool loop, emergency handoffs,
voluntary context resets, and physical unload/reload orchestration. Entry point.
* `multi\\\\\\\_file\\\\\\\_mode.py` — always-on file-tool loop, project scanner/state,
project-root-confined file tools, Python/Node.js test runners, Canvas First
project instructions, streamed tool-argument reconstruction, and transcript
persistence.
* `sim\\\\\\\_memory.py` — engineering SIM: ratings, compact retrospectives, diary,
summary regeneration, and relevance-gated lesson injection.
* `ollama\\\\\\\_client.py` — shared Ollama HTTP transport (streaming line iterator +
non-streaming call), server status probe, model-info endpoint (`/api/show`),
host configuration, connection-error detection, and verified model unloading
(`/api/generate` with `keep\\\\\\\_alive: 0`, followed by `/api/ps`).
* `paths.py` — central project-root paths for all persistent data files.
* `storage.py` — atomic text writes and JSONL persistence helpers.
* `source\\\\\\\_manager.py` — removes any leftover legacy single-file source-memory file.

## Data location

Settings and application data are saved beside `gui.py`; Multi-file transcripts
and their archives are grouped in `multi\\\\\\\_file\\\\\\\_memory/`:

* `bench\\\\\\\_settings.json` — model, server host, sampling options, system prompt,
night mode, Continuous Loop Mode, and all SIM settings.
* `sim\\\\\\\_diary.jsonl` — one JSON record per rated generation (rating first, then
the retrospective's lessons once it completes).
* `sim\\\\\\\_summary.txt` — a small, deduplicated, frequency-ranked distillation of
the diary; this is what gets injected into prompts.
* `sim\\\\\\\_error.txt` — diagnostics for a failed retrospective call.
* `multi\\\\\\\_file\\\\\\\_memory/multi\\\\\\\_file\\\\\\\_state.json` — active project root and the current
active conversation/tool transcript or latest handoff. It is saved but never
restored automatically;
use **Load memory** to import an older JSON archive manually. Previous sessions
and pre-reset transcripts are kept as timestamped JSON archives in the same
folder. Existing root-level `multi\\\\\\\_file\\\\\\\_state\\\\\\\*.json` files are migrated there
automatically on startup without overwriting files.
* `bench\\\\\\\_source\\\\\\\_context.txt` — legacy single-file source memory from the old
mode; deleted when a project session starts.

## Engineering SIM

After each answer, an inline rating bar appears at the bottom of the chat:
a 1–4 score plus an optional note. The flow is:

1. **Rating saved first.** The score and note are written to `sim\\\\\\\_diary.jsonl`
before any model call, so a failed review never loses your feedback.
2. **Compact retrospective.** A short, token-bounded Ollama call reviews the
final answer and returns a small JSON object of
evidence, likely causes, successful methods, and concrete lessons. The
diary entry is updated and `sim\\\\\\\_summary.txt` is regenerated with the most
repeated lessons ranked by frequency.
3. **Relevance-gated injection.** On each new prompt, `retrieve\\\\\\\_sim\\\\\\\_lessons()`
reads **only** the "MOST REPEATED LESSONS" section of `sim\\\\\\\_summary.txt` and
scores each lesson against keywords in the current prompt. Only lessons that
actually match are injected (frequency breaks ties), capped by *max lessons
injected* and *max lesson characters*; if nothing matches, nothing is
injected so those tokens stay available for context. It does not load
full-sized reflections from the diary, so prompt context stays small no
matter how many entries exist.

SIM can be turned on/off from the **Settings** page; injection limits and the
retrospective token budget are adjustable there too. A **SIM…** page in the
top bar shows rating statistics and the ten most recent diary entries.

SIM is feedback-based memory, not model fine-tuning. Model weights are unchanged.
The retrospective is a separate bounded request after a rating, not a background
summarizer running during coding.

## Canvas First workflow

The project instructions encourage the model to think about intent and architecture
in natural language, write concrete implementations directly into project files,
and refine them through targeted edits. Files serve as the working canvas rather
than a separate scratch-memory system. Batch editing remains available, but the
model is not instructed to delay useful work to prepare a batch.

## Multi-file project mode

Multi-file mode is **always on** in this client. Every chat turn runs the
file-tool loop against the active project folder (it defaults to the app's own
folder; use **Project…** in the top bar to point it at a different one). The
model receives these tools (file operations are confined to the selected folder):

* `list\\\\\\\_project\\\\\\\_files` — list files relative to the root (build/dependency/VCS
directories excluded).
* `read\\\\\\\_file` — read a text file with explicit completion/EOF reporting. Files under
100,000 characters are read normally; files at or above 100,000 characters
default to two balanced parts split near the character midpoint, preferring a
nearby line boundary when one is available. Request `part=2` to retrieve the
second half. Explicit line ranges remain available.
* `search\\\\\\\_project` — case-insensitive literal search across text files.
* `write\\\\\\\_file` — create a new file anywhere under the root (parent folders are
created automatically), or replace an existing one with `overwrite=true`.
Writes are atomic.
* `replace\\\\\\\_in\\\\\\\_file` — replace an exact text block (preferred for small edits;
by default the target must occur exactly once, or set `replace\\\\\\\_all=true`).
* `batch\\\\\\\_edit\\\\\\\_files` — apply many exact-block replacements in a single call,
across any number of files. Edits are staged in order per file and committed
with one atomic write only when every edit for that file succeeds. A failed
edit rolls back that file's staged changes; other files remain independent.
Results identify applied, failed, rolled-back, and skipped edits.
* `run\\\\\\\_python` — execute a Python snippet in the project with the same
interpreter and print stdout/stderr and the exit code (with a timeout).
* `run\\\\\\\_javascript` — execute a project-relative JavaScript file or inline
JavaScript with Node.js, optional script arguments, captured output, and a timeout.

The file tools block absolute paths, directory traversal, symlink escapes, and excluded dependency
directories. **Important:** Python and Node.js subprocess execution is not sandboxed; code runs with the same OS permissions as the harness and can access files outside the active project. Only run trusted project code and inspect scripts before executing them.
Complete tool-call/tool-result pairs are persisted after each tool round for
manual recovery. A new application instance always starts with empty chat
history; use **Load memory** when you explicitly want to resume an older JSON
transcript.

## Renewable context and Continuous Loop Mode

The live meter estimates context from serialized messages and tool definitions
(roughly three characters per token, plus a 128-token allowance) and streamed
thinking, content and tool-call data. Thinking counts even if hidden in the UI.
The meter is refreshed during generation and uses Ollama's reported prompt and
output counts when available at completion. No tokenizer dependency or Ollama
console-log monitor is required.

There are two planned reset paths:

* **Voluntary reset:** the model calls `reset\\\\\\\_context` at a useful task boundary.
It supplies its own handoff, then continues with the remaining work.
* **Emergency handoff:** with **Continuous Loop Mode** enabled, the harness
checks the estimated context before requests and during streaming. At the
configured safety margin, it interrupts the stream, preserves available partial
output, and sends an emergency instruction to the same model with the current
conversation. Tools and thinking are disabled for this handoff request; its
output budget adapts to the estimated space remaining (up to 4,096 tokens).
The outgoing context selects what its successor needs to know.

For either path, the harness:

1. Persists and archives the previous transcript before replacing it.
2. Saves the handoff and original user requests as the new active history,
retaining the current system instructions and project root.
3. Closes the stream and requests a physical model unload via Ollama's
`/api/generate` endpoint with `keep\\\\\\\_alive: 0`.
4. Waits for `/api/ps` to confirm that the selected model is no longer loaded
(90-second default timeout; Stop can cancel the wait). The Ollama server
itself is not restarted.
5. Continues the same turn; the next chat request reloads the model using the
compact handoff. The successor may reread relevant files as needed.

The physical reset is intended to reclaim runner allocations between contexts.
It adds model reload time but no extra generated tokens by itself. Confirmation
from `/api/ps` is not a measurement of physical RAM or VRAM reclamation. An
unload or persistence failure stops automatic continuation; the saved handoff
or archive is available for recovery.

An eligible unexpected stream failure can also trigger one automatic recovery
per user turn when Continuous Loop is enabled. This path carries forward the
partial output already generated (including thinking) rather than requesting
another summary. Incomplete tool calls are not executed. A server that is
unreachable or a failed emergency handoff is not automatically retried in this
way. A 50-reset guard limits repeated resets in a single turn.

There is no separate Condense Chat feature. **Load memory** remains available
for explicit import of a previous transcript. Clearing the visible chat is not
the same as clearing the active context.

### Tuning the emergency margin

The archived Canvas First Physical Reset source uses a 5,000-token safety
margin in `gui.py` (`ChatApp.worker`). The margin is not a Settings field.
To change it, adjust both checks (`base >= limit - 5000` and
`used >= limit - 5000`) and the matching warning text. The context window
itself is adjustable in Settings (`num\\\\\\\_ctx`).

On the developer's RX 6800 XT (16 GB), a 3K margin successfully completed a
Wishlist across two contexts with normal RAM usage after physical reset.
A 45K window with a 3.5K margin was also tried; 42K with a 1K margin is a
proposed speed-oriented experiment, not a verified default. Choose a context
size and safety margin appropriate to your model and hardware. Smaller margins
reduce the room for estimation errors and handoff generation. Extremely large
tool results or accumulated history can leave insufficient space for a safe
handoff; in that case the harness stops and retains history.

Continuous Loop extends the duration of a project, not the model's actual
context capacity. Handoffs are lossy, and individual tasks must still fit into
a usable context. Long-run reliability and cross-platform behavior require
further testing.

## Known bugs

### Window focus changes during generation (Windows / AMD)

Switching focus between windows or tabs while the model is generating has been
observed to coincide with Ollama/GGML graph reallocation messages and inconsistent
generation speed on the developer's RX 6800 XT. One observed console message:

```text
sched_graph_realloc: graph reallocation: nodes = 4013 (changed = 0), splits = 2, n_same = 1, n_diff = 0
```

**Recommended workaround:** Start the task, leave the harness running unfocused
in the background, and continue using another application. Avoid repeatedly
switching focus back and forth during active generation.

The underlying cause has not been confirmed. The log message alone does not
establish a fault or prove that window focus causes graph reallocation. This
behavior has not been verified on other GPUs or operating systems.

## Settings page fields

Ollama server address with a live reachability probe, model, context
(`num\\\\\\\_ctx`), temperature, top-p, repeat penalty, max output tokens, system
prompt, SIM enabled, show thinking stream, SIM retrospective tokens, SIM max
lessons injected, and SIM max lesson characters. A **Night** toggle in the top
bar switches the whole window between day/night themes (persisted as
`night\\\\\\\_mode`). After each answer, a stats line shows token count, tok/s, and
the GPU/CPU layer split when available from Ollama's `/api/show`. Continuous
Loop Mode is toggled in the chat window and persisted in settings.

