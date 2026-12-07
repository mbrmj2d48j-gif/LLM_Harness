[readme.txt](https://github.com/user-attachments/files/36009270/readme.txt)
====================================================================
 BABY HARNESS 2.0 — Simple LLM Harness (chat + file tools + SIM)
====================================================================

A single-file, standard-library-only Python harness for chatting with a
local Ollama model, editing project files through AI tool calls, and
learning from your feedback via the built-in "SIM" memory system.

--------------------------------------------------------------------
 REQUIREMENTS
--------------------------------------------------------------------
  * Python 3 (any recent version — no third-party packages needed)
  * Ollama running locally at http://localhost:11434
      - Install: https://ollama.com
      - Pull a model, e.g.:  ollama pull <model-tag>
      - The exact model tag is configurable in /settings (see below)

--------------------------------------------------------------------
 HOW TO RUN
--------------------------------------------------------------------
  Windows:  double-click launch.bat
            (it runs "python simple_harness.py" from the script folder,
             falling back to the "py" launcher if needed)

  Any OS:   python simple_harness.py

The program is interactive. Type a prompt and press Enter, or use one of
the slash commands below.

--------------------------------------------------------------------
 COMMANDS (inside the chat)
--------------------------------------------------------------------
  /multifile <folder>   Enter multi-file project mode for a folder.
                        The AI gains confined file tools: list, read,
                        search, write, replace — all restricted to that
                        folder (dependency/build dirs are excluded).
  /mf exit              Leave project mode (back to normal chat)
  /settings             Change model, context size, temperature, top_p,
                        repeat penalty, max output tokens, system prompt,
                        SIM on/off, and how many lessons get injected.
                        Includes presets:
                          P1. Master Coder   (temp=0.15, focused code)
                          P2. Clever Writer  (temp=0.80, creative text)
                          P3. Balanced Hybrid(temp=0.55, all-round)
                        R = reset defaults, B = back (saves).
  /sim                  Show SIM statistics (entry count, average rating,
                        recent lessons, latest self-reflections)
  /clear                Clear chat history
  /exit                 Quit

--------------------------------------------------------------------
 THE SIM — SELF-IMPROVING MEMORY
--------------------------------------------------------------------
  After EVERY prompt you are asked to rate the result:
      1. Didn't even run / poor result
      2. Partially useful, mostly broken
      3. Almost right, minor issues remain
      4. Perfect; worked as intended
    (Press Enter to skip.)

  If you give a rating, optionally add a note, and the AI self-reflects:
  it saves 1-3 short reusable "lessons" plus a one-line reflection to
  sim_memory.jsonl (one JSON object per line).

  On each new prompt, the harness scores ALL stored entries against your
  message by token overlap (higher-rated and more recent entries break
  ties) and injects the top N most relevant lessons into the system
  prompt. N is set in /settings option 9 ("SIM lesson count"). Memory
  grows without limit; injection stays bounded and focused.

  Toggle SIM on/off with /settings option 8.

--------------------------------------------------------------------
 DIAGNOSTICS
--------------------------------------------------------------------
  * Per-prompt report (normal chat): model, GPU/CPU split, wall time,
    time-to-first-token, thinking duration, prompt/output tokens and
    tok/s. Printed to the console AND saved to ollama_report.txt.
  * Context-limit warning when a prompt approaches ~85% of num_ctx.
  * Crash log: failed requests/exceptions are appended to crash_log.txt
    with a timestamp, model, and details.

--------------------------------------------------------------------
 FILES IN THIS FOLDER
--------------------------------------------------------------------
  simple_harness.py      The entire program (standard library only)
  launch.bat             Windows double-click launcher
  bench_settings.json    Your saved settings (model, ctx, temp, etc.) —
                         created/updated automatically by /settings
  sim_memory.jsonl       SIM learning entries (one JSON per line). Safe to
                         delete to reset the AI's memory.
  sim_summary.txt        A generated summary of SIM ratings and lessons.
  ollama_report.txt      Latest diagnostic report (auto-generated)
  crash_log.txt          Append-only crash log (auto-generated on errors)

--------------------------------------------------------------------
 TIPS
--------------------------------------------------------------------
  * If nothing responds, check that Ollama is running and the model tag
    in bench_settings.json matches a model you have pulled.
  * Large num_ctx values need enough RAM/VRAM; lower it if responses are
    very slow or Ollama runs out of memory.
  * In project mode, absolute paths and paths outside the chosen folder
    are blocked to keep edits confined.
