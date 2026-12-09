# Ollama Chat (GUI) — multi-file coding harness

A single-window, standard-library-only chat client for a local Ollama model.
Every turn runs an isolated **multi-file file-tool loop** against an active
project folder, and an **engineering SIM** records ratings, distills lessons,
and injects the most useful ones back into future prompts.

No third-party Python packages are required (tkinter + urllib only).

## Run

- Windows: double-click `launch.bat`, or run `py -3 gui.py` from this folder.
- Python 3.10+ recommended.
- Ollama must be running locally. The default endpoint is
  `http://localhost:11434`; a custom host/port can be set on the **Settings**
  page (persisted to `bench_settings.json`) or via the `OLLAMA_HOST`
  environment variable, which takes precedence.

## Project layout

Live modules loaded by the GUI:

- `gui.py` — the app: chat window, inline rating bar, and in-window pages for
  Project, SIM, and Settings (no pop-ups). Entry point.
- `multi_file_mode.py` — always-on file-tool loop, project scanner/state,
  root-confined tools, repeated-call guard, and persisted tool transcript.
- `sim_memory.py` — engineering SIM: ratings, compact retrospectives, diary,
  summary regeneration, and lesson injection.
- `ollama_client.py` — shared Ollama HTTP transport (streaming line iterator +
  non-streaming call), server status probe, host configuration.
- `paths.py` — central project-root paths for all persistent data files.
- `storage.py` — atomic text writes and JSONL persistence helpers.
- `source_manager.py` — legacy single-file source memory plus a clear/tombstone
  used when a project session starts.
- `diagnostics.py` — crash-report collection and Ollama reachability check.

## Data location

Everything is saved beside `gui.py`:

- `bench_settings.json` — model, server host, sampling options, system prompt,
  and all SIM settings.
- `sim_diary.jsonl` — one JSON record per rated generation (rating first, then
  the retrospective's lessons once it completes).
- `sim_summary.txt` — a small, deduplicated, frequency-ranked distillation of
  the diary; this is what gets injected into prompts.
- `sim_error.txt` — diagnostics for a failed retrospective call.
- `multi_file_state.json` — active project root and the full tool transcript
  (restored on restart).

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
3. **Injection.** On each new prompt, `retrieve_sim_lessons()` reads **only**
   the "MOST REPEATED LESSONS" section of `sim_summary.txt` — a handful of
   short, deduplicated lesson lines (capped by *max lessons injected* and
   *max lesson characters*) — and merges them into the single system message.
   It does not load full-sized reflections from the diary, so prompt context
   stays small no matter how many entries exist.

SIM can be turned on/off from the **Settings** page; injection limits and the
retrospective token budget are adjustable there too.

## Multi-file project mode

Multi-file mode is **always on** in this client. Every chat turn runs the
file-tool loop against the active project folder (it defaults to the app's own
folder; use **Project…** in the top bar to point it at a different one). The
model receives these tools, confined to the selected folder:

- `list_project_files` — list files relative to the root (build/dependency/VCS
  directories excluded).
- `read_file` — read a text file, with explicit line ranges for large files.
- `search_project` — case-insensitive literal search across text files.
- `write_file` — create or overwrite a file anywhere under the root (atomic).
- `replace_in_file` — replace an exact text block (preferred for small edits;
  by default the target must occur exactly once).
- `replace_file` — fully rewrite an existing file in the root folder.
- `batch_edit_files` — apply several write/replace operations in one call to
  save round trips, reporting each as OK or FAILED.
- `run_python` — execute a Python snippet in the project with the same
  interpreter and print stdout/stderr and the exit code.

Absolute paths, directory traversal, symlink escapes, and excluded dependency
directories are blocked. A repeated-identical-call guard warns the model, then
aborts prolonged no-progress repetition. Complete tool-call/tool-result pairs
are persisted between rounds and across restarts, so an interrupted task can
resume without repeating work.

## Settings page fields

Model, Ollama host, context (`num_ctx`), temperature, top-p, repeat penalty,
max output tokens, system prompt, SIM enabled, show thinking stream, SIM
retrospective tokens, SIM max lessons injected, and SIM max lesson characters.
A live reachability probe shows the server status without blocking the window.
