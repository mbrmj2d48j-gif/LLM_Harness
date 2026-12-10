# Ollama Chat (GUI) — multi-file coding harness

A single-window, standard-library-only chat client for a local Ollama model.
Every turn runs an isolated **multi-file file-tool loop** against an active
project folder, and an **engineering SIM** records ratings, distills lessons,
and injects the most relevant ones back into future prompts.

No third-party Python packages are required (tkinter + urllib only).

## Run

- Windows: double-click `launch.bat`, or run `py -3 gui.py` from this folder.
- Python 3.10+ recommended.
- Ollama must be running locally, typically an elevated/admin command window
  running `ollama serve`. The default endpoint is `http://localhost:11434`;
a custom host/port can be set on the **Settings** page (persisted to
  `bench_settings.json`). If no host is saved in settings, the `OLLAMA_HOST`
  environment variable is used.

## Project layout

Live modules loaded by the GUI:

- `gui.py` — the app: chat window, inline rating bar, and in-window pages for
  Project, SIM, and Settings (no pop-ups), a day/night theme toggle, and a
  per-answer stats line (tokens, tok/s, GPU/CPU split). Entry point.
- `multi_file_mode.py` — always-on file-tool loop, project scanner/state,
  root-confined tools, repeated-call guard, and persisted tool transcript.
- `sim_memory.py` — engineering SIM: ratings, compact retrospectives, diary,
  summary regeneration, and relevance-gated lesson injection.
- `ollama_client.py` — shared Ollama HTTP transport (streaming line iterator +
  non-streaming call), server status probe, model-info endpoint (`/api/show`),
  host configuration, and connection-error detection.
- `paths.py` — central project-root paths for all persistent data files.
- `storage.py` — atomic text writes and JSONL persistence helpers.
- `source_manager.py` — legacy single-file source memory plus a clear/tombstone
  used when a project session starts.

## Data location

Everything is saved beside `gui.py`:

- `bench_settings.json` — model, server host, sampling options, system prompt,
  night mode, and all SIM settings.
- `sim_diary.jsonl` — one JSON record per rated generation (rating first, then
  the retrospective's lessons once it completes).
- `sim_summary.txt` — a small, deduplicated, frequency-ranked distillation of
  the diary; this is what gets injected into prompts.
- `sim_error.txt` — diagnostics for a failed retrospective call.
- `multi_file_state.json` — active project root and the current full tool
  transcript. The transcript is saved but never restored automatically;
  use **Load memory** to import an older JSON archive manually. Previous
  sessions and pre-condense transcripts are kept as timestamped JSON archives.
- `bench_source_context.txt` — legacy single-file source memory from the old
  mode; deleted when a project session starts.
- `.source_context_cleared` — tombstone recording that clear, so later
  instances do not migrate the old copy back in.

## Engineering SIM

After each answer, an inline rating bar appears at the bottom of the chat:
a 1–4 score plus an optional note. The flow is:

1. **Rating saved first.** The score and note are written to `sim_diary.jsonl`
   before any model call, so a failed review never loses your feedback.
2. **Compact retrospective.** A short, token-bounded Ollama call reviews the
   final answer (and optional source) and returns a small JSON object of
   evidence, likely causes, successful methods, and concrete lessons. The
   diary entry is updated and `sim_summary.txt` is regenerated with the most
   repeated lessons ranked by frequency.
3. **Relevance-gated injection.** On each new prompt, `retrieve_sim_lessons()`
   reads **only** the "MOST REPEATED LESSONS" section of `sim_summary.txt` and
   scores each lesson against keywords in the current prompt. Only lessons that
   actually match are injected (frequency breaks ties), capped by *max lessons
   injected* and *max lesson characters*; if nothing matches, nothing is
   injected so those tokens stay available for context. It does not load
   full-sized reflections from the diary, so prompt context stays small no
   matter how many entries exist.

SIM can be turned on/off from the **Settings** page; injection limits and the
retrospective token budget are adjustable there too. A **SIM…** page in the
top bar shows rating statistics and the ten most recent diary entries.

## Multi-file project mode

Multi-file mode is **always on** in this client. Every chat turn runs the
file-tool loop against the active project folder (it defaults to the app's own
folder; use **Project…** in the top bar to point it at a different one). The
model receives these tools, confined to the selected folder:

- `list_project_files` — list files relative to the root (build/dependency/VCS
  directories excluded).
- `read_file` — read a text file, with explicit line ranges for large files.
- `search_project` — case-insensitive literal search across text files.
- `write_file` — create a new file anywhere under the root (parent folders are
  created automatically), or replace an existing one with `overwrite=true`.
  Writes are atomic.
- `replace_in_file` — replace an exact text block (preferred for small edits;
  by default the target must occur exactly once, or set `replace_all=true`).
- `batch_edit_files` — apply many exact-block replacements in a single call,
  across any number of files. Edits are applied in order and independently:
  every edit is attempted, and the result reports each failed block so it can
  be retried individually while successful edits stay applied. Writes remain
  atomic per file.
- `run_python` — execute a Python snippet in the project with the same
  interpreter and print stdout/stderr and the exit code (with a timeout).

Absolute paths, directory traversal, symlink escapes, and excluded dependency
directories are blocked. A repeated-identical-call guard warns the model, then
aborts prolonged no-progress repetition. Complete tool-call/tool-result pairs are persisted after each tool round
for manual recovery. A new application instance always starts with empty chat
history; use **Load memory** when you explicitly want to resume an older JSON
transcript. **Condense chat** manually replaces the active transcript with a
continuation memory while archiving the original JSON.

## Settings page fields

Ollama server address with a live reachability probe, model, context
(`num_ctx`), temperature, top-p, repeat penalty, max output tokens, system
prompt, SIM enabled, show thinking stream, SIM retrospective tokens, SIM max
lessons injected, and SIM max lesson characters. A **Night** toggle in the top
bar switches the whole window between day/night themes (persisted as
`night_mode`). After each answer, a stats line shows token count, tok/s, and
the GPU/CPU layer split reported by Ollama's `/api/show`.
