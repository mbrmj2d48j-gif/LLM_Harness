"""Simplest-form LLM harness — single file, standard library only.

Recreates the core of the modular harness:
  * streaming chat with Ollama
  * multi-file project mode with confined file tools
    (list / read / search / write / replace)
  * simple SIM with unlimited memory: after every prompt the user rates
    the result 1-4 and the AI self-reflects, saving reusable lessons to
    sim_memory.jsonl; on each new prompt the most relevant lessons from
    ALL stored entries are selected (count set in /settings) and injected
  * diagnostics: per-prompt timing/tok/s report (saved to ollama_report.txt),
    context-limit warnings, and a crash log (crash_log.txt)

Requires Ollama running at http://localhost:11434.

Commands:
  /multifile <folder>   Enter multi-file project mode for a folder
  /mf exit              Leave project mode (back to normal chat)
  /settings             Change model settings, presets, system prompt, SIM on/off
  /sim                  Show SIM statistics
  /clear                Clear chat history
  /exit                 Quit
"""
import json
import os
import re
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OLLAMA_URL = "http://localhost:11434/api/chat"
PS_URL = "http://localhost:11434/api/ps"
ROOT = Path(__file__).resolve().parent
SIM_FILE = ROOT / "sim_memory.jsonl"
SETTINGS_FILE = ROOT / "bench_settings.json"
REPORT_FILE = ROOT / "ollama_report.txt"
CRASH_FILE = ROOT / "crash_log.txt"

IGNORED_DIRS = {".git", ".hg", ".svn", ".idea", ".vscode", "__pycache__",
                ".venv", "venv", "env", "node_modules", "dist", "build",
                "bin", "obj", ".next", "target"}

BASE_SYSTEM_PROMPT = (
    "You are a helpful, sharp assistant skilled in precise technical logic and "
    "engaging writing. For coding tasks, prioritize complete, working, "
    "maintainable solutions."
)

DEFAULTS = {
    "model": "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-IQ3_S",
    "num_ctx": 16384,
    "temperature": 0.55,
    "top_p": 0.90,
    "repeat_penalty": 1.08,
    "num_predict": -1,
    "sim_enabled": True,
    "sim_lesson_count": 20,
}

PRESETS = {
    "p1": {
        "name": "Master Coder",
        "temperature": 0.15,
        "top_p": 0.85,
        "repeat_penalty": 1.05,
        "system_prompt": (
            "You are an expert software engineer. Write complete, robust code. "
            "Preserve existing behavior and interfaces unless a change is "
            "required. Avoid placeholders and unnecessary rewrites."
        ),
    },
    "p2": {
        "name": "Clever Writer",
        "temperature": 0.80,
        "top_p": 0.95,
        "repeat_penalty": 1.12,
        "system_prompt": (
            "You are a clever, perceptive writer with sharp wit, vivid imagery, "
            "and natural dialogue."
        ),
    },
    "p3": {
        "name": "Balanced Hybrid",
        "temperature": 0.55,
        "top_p": 0.90,
        "repeat_penalty": 1.08,
        "system_prompt": BASE_SYSTEM_PROMPT,
    },
}

CFG = dict(DEFAULTS)


# ---------------- settings ----------------

def load_cfg():
    cfg = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception as e:
            print(f"[!] Settings load failed, using defaults: {e}")
    return cfg


def save_cfg(cfg):
    atomic_write(SETTINGS_FILE, json.dumps(cfg, indent=2, ensure_ascii=False))


def settings_menu():
    while True:
        print(
            f"\n--- SETTINGS ---\n"
            f"1. Model: {CFG['model']}\n"
            f"2. Context (num_ctx): {CFG['num_ctx']}\n"
            f"3. Temperature: {CFG['temperature']}\n"
            f"4. Top P: {CFG['top_p']}\n"
            f"5. Repeat Penalty: {CFG['repeat_penalty']}\n"
            f"6. Max Output: {CFG['num_predict']}\n"
            f"7. System Prompt\n"
            f"8. SIM enabled: {CFG.get('sim_enabled', True)}\n"
            f"9. SIM lesson count (relevant per prompt): {CFG.get('sim_lesson_count', 20)}\n"
            f"--- PRESETS ---\n"
            f"P1. Master Coder (temp=0.15, top_p=0.85, rep=1.05)\n"
            f"P2. Clever Writer (temp=0.80, top_p=0.95, rep=1.12)\n"
            f"P3. Balanced Hybrid (temp=0.55, top_p=0.90, rep=1.08)\n"
            f"R. Reset Defaults | B. Back"
        )
        choice = input("Choice: ").strip().lower()

        if choice in ("b", ""):
            save_cfg(CFG)
            print("[OK] Saved.")
            break
        elif choice in PRESETS:
            preset = PRESETS[choice]
            CFG.update({
                "temperature": preset["temperature"],
                "top_p": preset["top_p"],
                "repeat_penalty": preset["repeat_penalty"],
                "system_prompt": preset["system_prompt"],
            })
            save_cfg(CFG)
            print(f"[OK] Loaded preset: {preset['name']} (history kept)")
        elif choice == "r":
            CFG.clear()
            CFG.update(DEFAULTS.copy())
            save_cfg(CFG)
            print("[OK] Reset to defaults.")
        elif choice == "1":
            value = input("Model tag: ").strip()
            if value:
                CFG["model"] = value
        elif choice == "2":
            value = input("num_ctx: ").strip()
            if value.isdigit() and int(value) >= 2048:
                CFG["num_ctx"] = int(value)
            else:
                print("[!] Context must be an integer of at least 2048.")
        elif choice == "3":
            try:
                CFG["temperature"] = max(0.0, min(2.0, float(input("Temperature: "))))
            except ValueError:
                print("[!] Invalid number.")
        elif choice == "4":
            try:
                CFG["top_p"] = max(0.01, min(1.0, float(input("Top P: "))))
            except ValueError:
                print("[!] Invalid number.")
        elif choice == "5":
            try:
                CFG["repeat_penalty"] = max(0.5, min(2.0, float(input("Repeat penalty: "))))
            except ValueError:
                print("[!] Invalid number.")
        elif choice == "6":
            try:
                CFG["num_predict"] = int(input("Max output tokens (-1 unlimited): "))
            except ValueError:
                print("[!] Invalid integer.")
        elif choice == "7":
            value = input("System prompt (type CLEAR for blank): ").strip()
            if value.upper() == "CLEAR":
                CFG["system_prompt"] = ""
                save_cfg(CFG)
                print("[OK] System prompt cleared and saved immediately.")
            elif value:
                CFG["system_prompt"] = value
                save_cfg(CFG)
                print("[OK] System prompt saved immediately.")
        elif choice == "8":
            CFG["sim_enabled"] = not bool(CFG.get("sim_enabled", True))
            print(f"[SIM] {'Enabled' if CFG['sim_enabled'] else 'Disabled'}.")
        elif choice == "9":
            value = input("Relevant lessons to inject per prompt (0-500): ").strip()
            if value.isdigit() and int(value) <= 500:
                CFG["sim_lesson_count"] = int(value)
                save_cfg(CFG)
                print(f"[OK] SIM will now select up to {CFG['sim_lesson_count']} "
                      f"relevant lessons from all stored entries per prompt.")
            else:
                print("[!] Enter a whole number between 0 and 500.")
        else:
            print("[!] Unknown choice.")


# ---------------- Ollama ----------------

def _payload(messages, tools=None, stream=True, max_tokens=None):
    options = {k: CFG[k] for k in ("num_ctx", "temperature", "top_p",
                                   "repeat_penalty", "num_predict")}
    if max_tokens is not None:
        options["num_predict"] = max_tokens
        options["temperature"] = 0.10
        options["top_p"] = 0.80
        options["repeat_penalty"] = 1.05
    payload = {"model": CFG["model"], "messages": messages,
               "stream": stream, "options": options}
    if tools:
        payload["tools"] = tools
    return payload


def _post(payload):
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=3600)


def ollama_stream(messages, tools=None):
    """Stream one assistant message. Returns (content, tool_calls, stats)."""
    start = time.perf_counter()
    first_token_time = None
    thinking_end_time = None
    thinking = False
    done_stats = {}
    with _post(_payload(messages, tools=tools, stream=True)) as resp:
        content_parts = []
        tool_calls = None
        for line in resp:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line.decode("utf-8", "replace"))
            if "error" in data:
                raise RuntimeError(data["error"])
            msg = data.get("message") or {}
            think_text = msg.get("thinking", "")
            text = msg.get("content", "")
            now = time.perf_counter()
            if (think_text or text) and first_token_time is None:
                first_token_time = now
            if think_text:
                if not thinking:
                    print("[Thinking...] ", end="", flush=True)
                    thinking = True
                print(think_text, end="", flush=True)
            if text:
                if thinking:
                    print("\n\n[Answer]\n", end="", flush=True)
                    thinking = False
                    thinking_end_time = now
                print(text, end="", flush=True)
                content_parts.append(text)
            if msg.get("tool_calls"):
                tool_calls = msg["tool_calls"]
            if data.get("done"):
                done_stats = data
    stats = {
        "start": start,
        "end": time.perf_counter(),
        "first_token_time": first_token_time,
        "thinking_end_time": thinking_end_time,
        "load_duration": done_stats.get("load_duration", 0),
        "prompt_eval_count": done_stats.get("prompt_eval_count", 0),
        "prompt_eval_duration": done_stats.get("prompt_eval_duration", 0),
        "eval_count": done_stats.get("eval_count", 0),
        "eval_duration": done_stats.get("eval_duration", 0),
    }
    return "".join(content_parts), tool_calls, stats


def ollama_json(messages, max_tokens=600):
    """Non-streaming call that returns a parsed JSON object (SIM review)."""
    payload = _payload(messages, stream=False, max_tokens=max_tokens)
    payload["format"] = "json"
    payload["think"] = False
    with urllib.request.urlopen(
            urllib.request.Request(OLLAMA_URL,
                                   data=json.dumps(payload).encode("utf-8"),
                                   headers={"Content-Type": "application/json"}),
            timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    content = (data.get("message") or {}).get("content", "")
    return json.loads(content)


# ---------------- diagnostics ----------------

def estimate_tokens(messages):
    """Rough token estimate from character count (no tokenizer dependency)."""
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    return int(chars / 3.4) + 300


def get_ps():
    """Report Ollama's active model processor split (GPU/CPU), if available."""
    try:
        with urllib.request.urlopen(PS_URL, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models") or []
        if not models:
            return "no active model"
        parts = [f"{m.get('name', '?')} ({m.get('processor', 'n/a')})"
                for m in models]
        return "; ".join(parts)
    except Exception as e:
        return f"unavailable ({type(e).__name__})"


def save_crash(cfg, reason, details=""):
    """Append a timestamped entry to the crash log (best effort)."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    entry = (f"[{stamp}] model={cfg.get('model')} | {reason}\n"
             f"{str(details)[:2000]}\n" + "-" * 60 + "\n\n")
    try:
        with open(CRASH_FILE, "a", encoding="utf-8") as f:
            f.write(entry)
    except Exception:
        pass


def warn_context(messages):
    estimated = estimate_tokens(messages)
    limit = CFG.get("num_ctx", 0)
    if limit and estimated > limit * 0.85:
        print(f"\n[WARNING] Prompt is ~{estimated:,} tokens; approaching the "
              f"configured context limit ({limit:,}).")


def format_report(cfg, messages, stats, prompt, reply):
    load_seconds = stats.get("load_duration", 0) / 1e9
    prompt_tokens = stats.get("prompt_eval_count", 0)
    prompt_seconds = stats.get("prompt_eval_duration", 0) / 1e9
    output_tokens = stats.get("eval_count", 0)
    output_seconds = stats.get("eval_duration", 0) / 1e9
    start = stats.get("start", 0)
    end = stats.get("end", 0)
    first_token_time = stats.get("first_token_time")
    thinking_end_time = stats.get("thinking_end_time")
    return (
        "\n==========================================\n"
        "       OLLAMA DIAGNOSTIC REPORT           \n"
        "==========================================\n"
        f"Model:             {cfg['model']}\n"
        f"Hardware Split:    {get_ps()}\n"
        f"Settings:          ctx={cfg['num_ctx']} | temp={cfg['temperature']} | "
        f"top_p={cfg['top_p']} | rep={cfg['repeat_penalty']}\n"
        f"History Messages:  {len(messages)}\n"
        f"Total Wall Time:   {end - start:.2f} s\n"
        f"Model Load Time:   {load_seconds:.2f} s\n"
        f"Time to 1st Token: "
        f"{(first_token_time - start) if first_token_time else 0:.2f} s\n"
        f"Thinking Duration: "
        f"{((thinking_end_time - first_token_time) if (thinking_end_time and first_token_time) else 0):.2f} s\n"
        f"Prompt Tokens:     {prompt_tokens} "
        f"({prompt_tokens / prompt_seconds if prompt_seconds > 0 else 0:.1f} tok/s)\n"
        f"Output Tokens:     {output_tokens} "
        f"({output_tokens / output_seconds if output_seconds > 0 else 0:.1f} tok/s)\n"
        "------------------------------------------\n"
        f"Prompt Asked:      {prompt[:1000]}\n"
        f"Output Preview:    {reply[:350]}...\n"
        "==========================================\n"
    )


def print_report(cfg, messages, stats, prompt, reply):
    report = format_report(cfg, messages, stats, prompt, reply)
    print(report)
    try:
        atomic_write(REPORT_FILE, report)
    except Exception as e:
        print(f"[!] Could not save diagnostic report: {e}")


def perf_line(stats):
    wall = stats.get("end", 0) - stats.get("start", 0)
    out_tok = stats.get("eval_count", 0)
    return f"[PERF] {wall:.2f}s wall | {out_tok} output tokens"


def _stream_safe(messages, tools=None):
    """Stream one assistant message with crash logging.

    Returns (content, tool_calls, stats), or None on failure.
    """
    try:
        return ollama_stream(messages, tools=tools)
    except urllib.error.HTTPError as e:
        details = ""
        try:
            details = e.read().decode("utf-8", "replace")
        except Exception:
            pass
        save_crash(CFG, f"HTTP {e.code}: {e.reason}", details)
        print(f"\n[ERROR] Ollama HTTP error {e.code}: {e.reason}")
        if details:
            print(details[:2000])
    except Exception:
        trace = traceback.format_exc()
        save_crash(CFG, "Exception during streaming", trace)
        print("\n" + trace)
    return None


# ---------------- simple SIM ----------------

def load_sim_entries():
    if not SIM_FILE.exists():
        return []
    entries = []
    for line in SIM_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                entries.append(item)
        except json.JSONDecodeError:
            continue
    return entries


def _tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if len(w) > 2 and w not in {"the", "and", "for",
                "with", "that", "this", "from", "into", "use", "used",
                "using", "your", "you", "are", "was", "were", "will"}]


def _entry_text(entry):
    return " ".join([str(entry.get("request", "")), str(entry.get("note", ""))]
                    + [str(l) for l in (entry.get("lessons") or [])])


def sim_lessons_text(prompt=""):
    """Select the most relevant lessons from ALL stored entries.

    Every saved entry is scored against the current prompt by token overlap;
    the top `sim_lesson_count` lessons are injected into the system prompt,
    so memory grows without limit while injection stays focused and bounded.
    """
    entries = load_sim_entries()
    if not entries:
        return ""

    count = CFG.get("sim_lesson_count", 20)
    try:
        count = max(0, min(int(count), 500))
    except (TypeError, ValueError):
        count = 20
    if count == 0:
        return ""

    p_tokens = set(_tokenize(prompt))
    scored = []
    for idx, entry in enumerate(entries):
        lessons = [str(l).strip() for l in (entry.get("lessons") or [])
                   if str(l).strip()]
        if not lessons:
            continue
        e_tokens = set(_tokenize(_entry_text(entry)))
        overlap = len(p_tokens & e_tokens)
        rating = entry.get("rating", 3)
        try:
            quality = max(0, min(4, float(rating))) / 4.0
        except (TypeError, ValueError):
            quality = 0.5
        # Relevance first; higher-rated and more recent entries break ties.
        score = overlap * 10.0 + quality * 2.0 + idx / max(1, len(entries))
        for lesson in lessons:
            scored.append((score, f"- {lesson} [rating {rating}/4]"))

    if not scored:
        return ""

    # Stable sort keeps higher-rated/recent entries first within equal scores.
    scored.sort(key=lambda item: -item[0])
    selected = [line for score, line in scored[:count] if len(line) < 500]
    if not selected:
        return ""
    header = (f"SIM ENGINEERING MEMORY — {len(selected)} most relevant lessons "
              f"selected from {len(entries)} stored entries; apply only when "
              "relevant; these are experience-based heuristics, not absolute laws:\n")
    return header + "\n".join(selected)


def ask_rating():
    print("\n" + "=" * 46)
    print("SIM: RATE THE RESULT (1-4)")
    print("  1. Didn't even run / poor result")
    print("  2. Partially useful, mostly broken")
    print("  3. Almost right, minor issues remain")
    print("  4. Perfect; worked as intended")
    value = input("Your rating (1-4), Enter to skip: ").strip()
    return int(value) if value in ("1", "2", "3", "4") else None


def run_sim(prompt, response, rating, note):
    print("\n[SIM] Self-reflecting on the result and saving lessons...")
    messages = [
        {"role": "system", "content": (
            "You are a concise engineering reviewer performing SELF-REFLECTION. "
            "Given the user's request, your final answer, and the user's 1-4 "
            "outcome rating, reflect on how you did: what to repeat, what went "
            "wrong, and how to improve next time. Return JSON with exactly two "
            'keys: {"lessons": ["...", "..."], "reflection": "one short sentence'
            '"}. lessons = 1-3 short actionable rules (general enough to apply '
            "to future tasks). No prose outside the JSON.")},
        {"role": "user", "content": (
            f"RATING: {rating}/4\nNOTE: {note or '(none)'}\n\n"
            f"REQUEST:\n{prompt[:2000]}\n\nFINAL ANSWER:\n{response[:8000]}")},
    ]
    try:
        data = ollama_json(messages, max_tokens=900)
        lessons = [str(x).strip() for x in data.get("lessons", [])
                   if str(x).strip()]
        reflection = str(data.get("reflection", "")).strip()
    except Exception as e:
        print(f"[SIM] Review failed ({e}); rating saved without lessons.")
        lessons, reflection = [], ""
    entry = {"rating": rating, "note": note, "request": prompt[:500],
             "lessons": lessons, "reflection": reflection}
    with open(SIM_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[SIM] Saved {len(lessons)} lesson(s) to {SIM_FILE.name}.")
    for lesson in lessons:
        print(f"  - {lesson}")
    if reflection:
        print(f"[SIM] Self-reflection: {reflection}")


def sim_status():
    entries = load_sim_entries()
    if not entries:
        print("\n[SIM] No learning entries yet.")
        return
    ratings = [int(e.get("rating", 0)) for e in entries]
    avg = sum(ratings) / len(ratings)
    print(f"\n[SIM] Entries: {len(entries)} | Average rating: {avg:.2f}/4")
    for score in range(1, 5):
        print(f"  Rating {score}: {ratings.count(score)}")
    recent = [l for e in entries[-5:] for l in (e.get("lessons") or [])[:3]]
    if recent:
        print("[SIM] Recent lessons:")
        for lesson in recent:
            print(f"  - {lesson}")
    reflections = [str(e.get("reflection", "")).strip()
                  for e in reversed(entries)
                  if str(e.get("reflection", "")).strip()]
    if reflections:
        print("[SIM] Latest self-reflections:")
        for r in reflections[:3]:
            print(f"  - {r}")


# ---------------- multi-file tools ----------------

TOOLS = [
    {"type": "function", "function": {
        "name": "list_project_files",
        "description": "List project files relative to the active project root. Hidden build, dependency, and version-control directories are excluded.",
        "parameters": {"type": "object", "properties": {
            "subdirectory": {"type": "string", "description": "Optional relative subdirectory; use . for the root."}
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file inside the active project. Use line ranges for large files.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "minimum": 1},
            "end_line": {"type": "integer", "minimum": 1}
        }, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "search_project",
        "description": "Search text files in the active project for a literal, case-insensitive string. Returns matching paths and line numbers.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 100}
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create or replace a text file inside the active project root. Set overwrite=true to replace an existing file. Writes are atomic.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "overwrite": {"type": "boolean"}
        }, "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "replace_in_file",
        "description": "Replace an exact text block in an existing file. This is preferred over rewriting an entire file for small edits. By default the old text must occur exactly once.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
            "replace_all": {"type": "boolean"}
        }, "required": ["path", "old_text", "new_text"]}}}
]


def atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def safe_path(root, relative):
    """Resolve a model-supplied path, confined to the project root."""
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("A non-empty relative path is required.")
    candidate = Path(relative)
    if candidate.is_absolute() or re.match(r"^[A-Za-z]:", relative):
        raise ValueError("Absolute paths are not allowed; use a path relative to the project root.")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    try:
        rel_parts = resolved.relative_to(resolved_root).parts
    except ValueError:
        raise ValueError("Path escapes the active project folder; operation blocked.")
    if any(part in IGNORED_DIRS for part in rel_parts):
        raise ValueError("This path is inside an excluded dependency/build directory.")
    return resolved


def _read_text(path):
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        raise ValueError("Binary file; text reading is unavailable.")
    return raw.decode("utf-8-sig")


def _iter_files(base):
    for current, dirs, names in os.walk(base, followlinks=False):
        dirs[:] = sorted(d for d in dirs
                         if d not in IGNORED_DIRS
                         and not (Path(current) / d).is_symlink())
        for name in sorted(names):
            path = Path(current) / name
            if not path.is_symlink():
                yield path


def tool_list(root, args):
    base = safe_path(root, args.get("subdirectory", "."))
    if not base.is_dir():
        raise ValueError("Requested subdirectory does not exist.")
    results = []
    for path in _iter_files(base):
        try:
            rel = path.relative_to(root).as_posix()
            results.append(f"{rel} ({path.stat().st_size} bytes)")
        except OSError:
            continue
    return "\n".join(results) if results else "No files found."


def tool_read(root, args):
    path = safe_path(root, args.get("path", ""))
    if not path.is_file():
        raise ValueError("File does not exist.")
    lines = _read_text(path).splitlines()
    start = max(1, int(args.get("start_line", 1)))
    end = min(len(lines), int(args.get("end_line", len(lines))))
    if end < start:
        raise ValueError("end_line must be greater than or equal to start_line.")
    selected = "\n".join(lines[start - 1:end])
    return (f"FILE: {path.relative_to(root).as_posix()} | "
            f"lines {start}-{end} of {len(lines)}\n{selected}")


def tool_search(root, args):
    query = str(args.get("query", ""))
    if not query:
        raise ValueError("Search query cannot be empty.")
    limit = max(1, min(100, int(args.get("max_results", 50))))
    q = query.casefold()
    matches = []
    for path in _iter_files(root):
        try:
            content = _read_text(path)
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        rel = path.relative_to(root).as_posix()
        for number, line in enumerate(content.splitlines(), 1):
            if q in line.casefold():
                matches.append(f"{rel}:{number}: {line.strip()[:350]}")
                if len(matches) >= limit:
                    return "\n".join(matches) + "\n[RESULT LIMIT REACHED]"
    return "\n".join(matches) if matches else "No matches found."


def tool_write(root, args):
    path = safe_path(root, args.get("path", ""))
    content = args.get("content")
    if not isinstance(content, str):
        raise ValueError("content must be a string.")
    if path.exists() and not args.get("overwrite", False):
        raise ValueError("File already exists. Set overwrite=true to replace it.")
    atomic_write(path, content)
    return f"Wrote {path.relative_to(root).as_posix()} ({len(content):,} characters)."


def tool_replace(root, args):
    path = safe_path(root, args.get("path", ""))
    if not path.is_file():
        raise ValueError("File does not exist.")
    old = args.get("old_text")
    new = args.get("new_text")
    if not isinstance(old, str) or not old:
        raise ValueError("old_text must be a non-empty string.")
    if not isinstance(new, str):
        raise ValueError("new_text must be a string.")
    content = _read_text(path)
    newline = "\r\n" if "\r\n" in content else "\n"
    norm = content.replace("\r\n", "\n")
    old_n = old.replace("\r\n", "\n")
    new_n = new.replace("\r\n", "\n")
    count = norm.count(old_n)
    if count == 0:
        raise ValueError("Exact old_text was not found; read the current file and retry.")
    if count > 1 and not args.get("replace_all", False):
        raise ValueError(f"old_text occurs {count} times; provide a more specific block or set replace_all=true.")
    updated = (norm.replace(old_n, new_n) if args.get("replace_all", False)
               else norm.replace(old_n, new_n, 1))
    if newline == "\r\n":
        updated = updated.replace("\n", "\r\n")
    atomic_write(path, updated)
    return (f"Updated {path.relative_to(root).as_posix()} "
            f"({count if args.get('replace_all', False) else 1} replacement(s)).")


def execute_tool(name, args, root):
    try:
        if name == "list_project_files":
            return tool_list(root, args)
        if name == "read_file":
            return tool_read(root, args)
        if name == "search_project":
            return tool_search(root, args)
        if name == "write_file":
            return tool_write(root, args)
        if name == "replace_in_file":
            return tool_replace(root, args)
        return f"Unknown tool: {name}"
    except Exception as exc:
        return f"TOOL ERROR: {type(exc).__name__}: {exc}"


# ---------------- turns ----------------

def base_prompt():
    return CFG.get("system_prompt") or BASE_SYSTEM_PROMPT


def project_system_prompt(session, prompt=""):
    lessons = sim_lessons_text(prompt)
    return (
        base_prompt() +
        ("\n\n" + lessons if lessons else "") +
        "\n\nYou are operating in MULTI-FILE PROJECT MODE. The active project is "
        "the only workspace you may read or modify.\n\n"
        "Use list/search/read tools to locate and inspect the specific files needed "
        "for the user's requested change. Inspect current file contents before "
        "editing. Use replace_in_file for precise edits and write_file for new "
        "files or full rewrites. After edits, reread changed sections to verify "
        "them. Never claim a change was made unless a tool confirms it.\n\n"
        "ACTIVE PROJECT ROOT: " + str(session["root"])
    )


def run_project_turn(prompt, session):
    messages = [{"role": "system", "content": project_system_prompt(session, prompt)}]
    messages.extend(session.get("history", []))
    messages.append({"role": "user", "content": prompt})
    print("\n--- MULTI-FILE PROJECT RESPONSE ---")

    warn_context(messages)
    last_fp, repeats = None, 0
    while True:
        result = _stream_safe(messages, tools=TOOLS)
        if result is None:
            session["history"] = messages[1:]
            return ""
        content, tool_calls, stats = result
        if not tool_calls:
            session["history"] = messages[1:]
            print("\n" + perf_line(stats))
            return content.strip()
        assistant_msg = {"role": "assistant", "content": content}
        assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)
        for call in tool_calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            fingerprint = name + "|" + json.dumps(
                args, sort_keys=True, default=str)
            repeats = repeats + 1 if fingerprint == last_fp else 1
            last_fp = fingerprint
            if repeats >= 5:
                result = ("TOOL LOOP GUARD: the same tool call has been repeated "
                          "without progress. Use a different strategy.")
            else:
                result = execute_tool(name, args if isinstance(args, dict) else {},
                                      session["root"])
            print(f"\n[FILE TOOL] {name}: {result.splitlines()[0][:220]}")
            messages.append({"role": "tool", "tool_name": name, "content": result})
        # Persist the full paired transcript each round so an interrupted turn
        # can resume without repeating tool calls.
        session["history"] = messages[1:]


def run_chat(prompt, history):
    lessons = sim_lessons_text(prompt)
    system = base_prompt() + ("\n\n" + lessons if lessons else "")
    messages = [{"role": "system", "content": system}]
    messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    warn_context(messages)
    print("\n--- AI RESPONSE ---")
    result = _stream_safe(messages)  # no tools in normal chat
    if result is None:
        return
    content, _, stats = result
    reply = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if not reply:
        print("\n[WARNING] Empty response; not added to history.")
        return

    history.append({"role": "user", "content": prompt})
    history.append({"role": "assistant", "content": reply})

    # Diagnostics for every completed normal-chat generation.
    print_report(CFG, messages, stats, prompt, reply)

    # SIM feedback after EVERY prompt (not just code-like ones)
    if CFG.get("sim_enabled", True):
        rating = ask_rating()
        if rating is not None:
            note = input("Optional note (what worked/failed), Enter to skip: ").strip()
            run_sim(prompt, reply, rating, note)


# ---------------- main loop ----------------

def main():
    global CFG
    CFG = load_cfg()
    history = []
    session = None

    print("\n=== SIMPLE LLM HARNESS (chat + multi-file tools + SIM) ===")
    print(f"Model: {CFG['model']}")
    print(f"SIM memory: {len(load_sim_entries())} entries ({SIM_FILE.name})")
    print("""
Commands:
  /multifile <folder>   Enter multi-file project mode (file tools enabled)
  /mf exit              Leave project mode
  /settings             Change model settings (presets, system prompt, SIM on/off)
  /sim                  Show SIM statistics
  /clear                Clear chat history
  /exit                 Quit""")

    while True:
        try:
            user_input = input("\nPrompt (or enter a command): ").strip()
            if not user_input:
                continue
            low = user_input.lower()
            if low in ("/exit", "/quit", "/bye"):
                break
            elif low == "/clear":
                (session["history"] if session else history).clear()
                print("[OK] History cleared.")
            elif low == "/sim":
                sim_status()
            elif low == "/settings":
                settings_menu()
            elif low in ("/multifile", "/mf") or low.startswith("/multifile ") \
                    or low.startswith("/mf "):
                parts = user_input.split(maxsplit=1)
                arg = parts[1].strip().strip('"') if len(parts) > 1 else ""
                if arg.lower() in ("exit", "off", "close"):
                    session = None
                    print("[MULTI-FILE] Exited project mode. Normal chat is active again.")
                elif session is not None:
                    print(f"[MULTI-FILE] Already active: {session['root']}. Use /mf exit to leave.")
                else:
                    if not arg:
                        arg = input("Project folder path: ").strip().strip('"')
                    root = Path(arg).expanduser()
                    if not root.is_dir():
                        print(f"[MULTI-FILE] Folder not found: {arg}")
                    else:
                        session = {"root": root.resolve(), "history": []}
                        history.clear()
                        print(f"[MULTI-FILE] Active project: {session['root']}")
                        print("[MULTI-FILE] File tools enabled: list, read, search, write, replace.")
            elif session is not None:
                reply = run_project_turn(user_input, session)
                if CFG.get("sim_enabled", True):
                    rating = ask_rating()
                    if rating is not None:
                        note = input("Optional note (what worked/failed), Enter to skip: ").strip()
                        run_sim(user_input, reply, rating, note)
            else:
                run_chat(user_input, history)
        except KeyboardInterrupt:
            print("\n[INFO] Use /exit to close the program.")
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
