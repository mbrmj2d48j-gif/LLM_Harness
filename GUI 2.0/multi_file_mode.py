"""Isolated multi-file project mode with local file tools."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from storage import atomic_write
from paths import MULTI_FILE_STATE_FILE
from source_manager import clear_source_context

IGNORED_DIRS = {
    ".git", ".hg", ".svn", ".idea", ".vscode", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".venv",
    "venv", "env", "node_modules", "dist", "build", "coverage",
    ".next", ".nuxt", "target", "bin", "obj"
}
REPEATED_TOOL_CALL_WARNING = 4
REPEATED_TOOL_CALL_ABORT = 7

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "list_project_files",
            "description": "List project files relative to the active project root. Hidden build, dependency, and version-control directories are excluded.",
            "parameters": {"type": "object", "properties": {
                "subdirectory": {"type": "string", "description": "Optional relative subdirectory; use . for the root."}
            }, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the active project. Use line ranges for large files.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1}
            }, "required": ["path"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_project",
            "description": "Search text files in the active project for a literal, case-insensitive string. Returns matching paths and line numbers.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 100}
            }, "required": ["query"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": ("Create a NEW file anywhere under the active project root (parent folders are "
                            "created automatically, including new subdirectories) or replace an existing one. "
                            "Use it to add files you deem necessary for the task -- new modules, helpers, tests, "
                            "config, data, etc. Set overwrite=true to replace an existing file. Writes are atomic."),
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean"}
            }, "required": ["path", "content"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "replace_in_file",
            "description": "Replace an exact text block in an existing file. This is preferred over rewriting an entire file for small edits. By default the old text must occur exactly once.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "replace_all": {"type": "boolean"}
            }, "required": ["path", "old_text", "new_text"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "batch_edit_files",
            "description": ("Apply MULTIPLE exact text-block replacements in one call, across any number of "
                            "files under the active project root. Use it whenever a task touches several files "
                            "(or several blocks at once) instead of issuing many replace_in_file calls. Edits are "
                            "applied in order; every edit is attempted independently, and the result reports each "
                            "edit's outcome so failed blocks can be retried individually while successful ones "
                            "stay applied. Writes are atomic per file."),
            "parameters": {"type": "object", "properties": {
                "edits": {
                    "type": "array",
                    "description": "Ordered list of edits to apply.",
                    "items": {"type": "object", "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                        "replace_all": {"type": "boolean"}
                    }, "required": ["path", "old_text", "new_text"]}
                }
            }, "required": ["edits"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run a Python code snippet in the active project folder using the same interpreter as this program. Use it to test imports, run scripts, inspect values, or verify behavior. Prints stdout/stderr and the exit code.",
            "parameters": {"type": "object", "properties": {
                "code": {"type": "string", "description": "Python source code to execute."},
                "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300}
            }, "required": ["code"]}
        }
    }
]


def _ignored(path: Path, root: Path) -> bool:
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return True
    return any(part in IGNORED_DIRS for part in parts)


def _safe_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("A non-empty relative path is required.")
    candidate = Path(relative)
    if candidate.is_absolute() or re.match(r"^[A-Za-z]:", relative):
        raise ValueError("Absolute paths are not allowed; use a path relative to the project root.")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError:
        raise ValueError("Path escapes the active project folder; operation blocked.")
    if _ignored(resolved, resolved_root):
        raise ValueError("This path is inside an excluded dependency/build directory.")
    return resolved


def _read_text(path: Path) -> str:
    with path.open("rb") as stream:
        sample = stream.read(8192)
        if b"\x00" in sample:
            raise ValueError("Binary file; text reading is unavailable.")
        raw = sample + stream.read()
    # Collapse doubled carriage returns left behind by an earlier CRLF
    # double-translation bug (a \r\n line ending becoming \r\r\n). Without this,
    # reads show a blank line between every real line and the file looks ~2x
    # its size; collapsing it also lets replace_in_file heal such files on edit.
    return raw.decode("utf-8-sig").replace("\r\r\n", "\r\n")


def save_project_state(root: Path, history=None):
    state = {
        "project_root": str(root.resolve()),
        "history": history if isinstance(history, list) else [],
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    atomic_write(MULTI_FILE_STATE_FILE, json.dumps(state, indent=2, ensure_ascii=False))
    return state


def load_project_state():
    """Load the persisted session. Returns the same shape as start_project_mode:
    {"root": Path, "history": list, "state": dict} or None if unavailable."""
    try:
        data = json.loads(Path(MULTI_FILE_STATE_FILE).read_text(encoding="utf-8"))
        root = Path(data["project_root"]).resolve()
        if not root.is_dir():
            return None
        history = data.get("history", [])
        if not isinstance(history, list):
            history = []
        state = {
            "project_root": str(root),
            "history": history,
            "updated_at": data.get("updated_at", "")
        }
        return {"root": root, "history": history, "state": state}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def start_project_mode(folder):
    root = Path(folder).expanduser().resolve()
    # Clear the old single-file source before starting so it cannot be reloaded
    # by a second process if the session is interrupted. Project files are untouched.
    if not clear_source_context():
        raise RuntimeError("Could not clear persistent single-file source memory; project mode was not started.")
    state = save_project_state(root, history=[])
    print(f"[MULTI-FILE] Project mode active: {root}")
    return {"root": root, "history": [], "state": state}


def _apply_block_replace(path: Path, old: str, new: str, replace_all: bool):
    """Replace an exact text block in one file (atomic write).

    Returns the number of replacements made. Raises ValueError when the file
    is missing, the block is absent, or it occurs more than once without
    replace_all. Line endings are preserved.
    """
    if not path.is_file():
        raise ValueError("File does not exist.")
    content = _read_text(path)
    newline = "\r\n" if "\r\n" in content else "\n"
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    old_normalized = old.replace("\r\n", "\n").replace("\r", "\n")
    new_normalized = new.replace("\r\n", "\n").replace("\r", "\n")
    count = normalized.count(old_normalized)
    if count == 0:
        raise ValueError("Exact old_text was not found; read the current file and retry.")
    if count > 1 and not replace_all:
        raise ValueError(f"old_text occurs {count} times; provide a more specific block or set replace_all=true.")
    updated = (normalized.replace(old_normalized, new_normalized) if replace_all
               else normalized.replace(old_normalized, new_normalized, 1))
    if newline == "\r\n":
        updated = updated.replace("\n", "\r\n")
    atomic_write(path, updated)
    return count


def _list_files(root: Path, subdirectory="."):
    base = _safe_path(root, subdirectory)
    if not base.is_dir():
        raise ValueError("Requested subdirectory does not exist.")
    results = []
    for current, dirs, names in os.walk(base, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not (Path(current) / d).is_symlink())
        for name in sorted(names):
            path = Path(current) / name
            if path.is_symlink():
                continue
            try:
                rel = path.relative_to(root).as_posix()
                results.append(f"{rel} ({path.stat().st_size} bytes)")
            except OSError:
                continue
    return "\n".join(results) if results else "No files found."


def _execute_tool(name, args, root: Path):
    try:
        if name == "list_project_files":
            return _list_files(root, args.get("subdirectory", "."))
        if name == "read_file":
            path = _safe_path(root, args.get("path", ""))
            if not path.is_file():
                raise ValueError("File does not exist.")
            content = _read_text(path)
            lines = content.splitlines()
            start = max(1, int(args.get("start_line", 1)))
            end = int(args.get("end_line", len(lines)))
            if end < start:
                raise ValueError("end_line must be greater than or equal to start_line.")
            selected = "\n".join(lines[start - 1:min(end, len(lines))])
            return f"FILE: {path.relative_to(root).as_posix()} | lines {start}-{min(end, len(lines))} of {len(lines)}\n{selected}"
        if name == "search_project":
            query = str(args.get("query", ""))
            if not query:
                raise ValueError("Search query cannot be empty.")
            limit = max(1, min(100, int(args.get("max_results", 50))))
            matches, q = [], query.casefold()
            for current, dirs, names in os.walk(root, followlinks=False):
                dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not (Path(current) / d).is_symlink()]
                for filename in names:
                    path = Path(current) / filename
                    if path.is_symlink():
                        continue
                    try:
                        content = _read_text(path)
                    except (OSError, UnicodeDecodeError, ValueError):
                        continue
                    for number, line in enumerate(content.splitlines(), 1):
                        if q in line.casefold():
                            rel = path.relative_to(root).as_posix()
                            matches.append(f"{rel}:{number}: {line.strip()[:350]}")
                            if len(matches) >= limit:
                                return "\n".join(matches) + "\n[RESULT LIMIT REACHED]"
            return "\n".join(matches) if matches else "No matches found."
        if name == "write_file":
            path = _safe_path(root, args.get("path", ""))
            content = args.get("content")
            if not isinstance(content, str):
                raise ValueError("content must be a string.")
            # Never persist doubled CRLF, even if the caller sends it.
            content = content.replace("\r\r\n", "\r\n")
            if path.exists() and not args.get("overwrite", False):
                raise ValueError("File already exists. Set overwrite=true to replace it.")
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(path, content)
            return f"Wrote {path.relative_to(root).as_posix()} ({len(content):,} characters)."
        if name == "replace_in_file":
            path = _safe_path(root, args.get("path", ""))
            if not path.is_file():
                raise ValueError("File does not exist.")
            old, new = args.get("old_text"), args.get("new_text")
            if not isinstance(old, str) or not old:
                raise ValueError("old_text must be a non-empty string.")
            if not isinstance(new, str):
                raise ValueError("new_text must be a string.")
            count = _apply_block_replace(
                path, old, new, bool(args.get("replace_all", False)))
            return f"Updated {path.relative_to(root).as_posix()} ({count if args.get('replace_all', False) else 1} replacement(s))."
        if name == "batch_edit_files":
            edits = args.get("edits")
            if not isinstance(edits, list) or not edits:
                raise ValueError("edits must be a non-empty list of {path, old_text, new_text[, replace_all]} objects.")
            results, failures = [], []
            for i, edit in enumerate(edits):
                if not isinstance(edit, dict):
                    failures.append((i, "edit entry is not an object"))
                    continue
                e_path = str(edit.get("path", ""))
                e_old, e_new = edit.get("old_text"), edit.get("new_text")
                try:
                    resolved = _safe_path(root, e_path)
                    if not isinstance(e_old, str) or not e_old:
                        raise ValueError("old_text must be a non-empty string.")
                    if not isinstance(e_new, str):
                        raise ValueError("new_text must be a string.")
                    count = _apply_block_replace(
                        resolved, e_old, e_new, bool(edit.get("replace_all", False)))
                    results.append(f"OK {resolved.relative_to(root).as_posix()} ({count} replacement(s))")
                except Exception as exc:
                    failures.append((i, f"{e_path or '<no path>'}: {type(exc).__name__}: {exc}"))
            if not results and failures:
                raise ValueError("No edits were applied. " + "; ".join(
                    f"edit {i}: {msg}" for i, msg in failures[:5]))
            lines = [f"BATCH EDIT: {len(results)} of {len(edits)} edit(s) applied successfully."]
            if failures:
                for i, msg in failures[:10]:
                    lines.append(f"FAILED edit {i}: {msg}")
                if len(failures) > 10:
                    lines.append(f"... and {len(failures) - 10} more failed edit(s).")
                lines.append("Re-read the affected files and retry only the failed blocks.")
            return "\n".join(lines)
        if name == "run_python":
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                raise ValueError("code must be a non-empty string.")
            timeout = max(1, min(300, int(args.get("timeout_seconds", 30))))
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True, text=True,
                    cwd=str(root), timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                return f"TIMEOUT after {timeout}s. The code did not finish in time."
            stdout = (proc.stdout or "").strip()
            stderr = (proc.stderr or "").strip()
            parts = [f"EXIT CODE: {proc.returncode}"]
            if stdout:
                parts.append(f"STDOUT:\n{stdout[:20000]}")
            if stderr:
                parts.append(f"STDERR:\n{stderr[:10000]}")
            if not stdout and not stderr:
                parts.append("(no output)")
            return "\n".join(parts)
        return f"Unknown tool: {name}"
    except Exception as exc:
        return f"TOOL ERROR: {type(exc).__name__}: {exc}"


def _project_system_prompt(session, cfg):
    return (
        str(cfg.get("system_prompt", "") or "") +
        "\n\nYou are operating in MULTI-FILE PROJECT MODE. The active project is the only "
        "workspace you may read or modify. No precomputed project summary is available. "
        "Discover architecture as needed using the project inventory, search, and targeted "
        "file reads. Do not scan or read the entire project without a task-specific reason."
        "\n\nUse list/search/read tools to locate and inspect the specific files and "
        "relevant sections needed for the user's requested change. Inspect the current "
        "contents of every target file and any related files needed to understand interfaces "
        "before editing. You may CREATE NEW FILES whenever you deem them necessary for the task: "
        "use write_file to add a new module/helper/test/config/data file anywhere under the project "
        "root (parent folders are created automatically, so new subdirectories are fine), and use it "
        "to fully rewrite an existing file when needed. Use replace_in_file for precise single-file "
        "edits, or batch_edit_files to apply many exact-block replacements across multiple files in a "
        "single call (each edit is applied independently; the result reports any failed blocks so you "
        "can retry just those). "
        "Use run_python to execute Python snippets in the project "
        "folder (test imports, run scripts, inspect values). Reads are not intentionally "
        "character-truncated; use line ranges when a very large file would consume excessive "
        "context. After edits, "
        "reread changed sections and check related interfaces. Never claim a change was made "
        "unless a tool confirms it. Do not use tools for unrelated locations."
        "\n\nBATCHING: You may (and should) issue MULTIPLE independent tool calls in a single "
        "response -- e.g. several read_file / search_project calls at once, or multiple edits via "
        "batch_edit_files. All calls in a round are executed and their results returned together, so "
        "group the calls you can make without waiting on each other's output into one response to work "
        "faster. Only sequence calls when a later call depends on an earlier call's result.\n\n"
        "ACTIVE PROJECT ROOT: " + str(session["root"])
    )


def _tool_call_fingerprint(call):
    function = call.get("function") or {}
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            pass
    try:
        normalized = json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        normalized = repr(arguments)
    return str(function.get("name", "")) + "|" + normalized


def _deep_merge(base, incoming):
    """Cumulatively merge two streamed argument fragments (mutates and returns base).

    Dicts are merged key by key; lists are merged element by element so fields
    arriving in separate chunks are all kept. When the shapes differ, the later fragment wins.
    """
    if isinstance(base, dict) and isinstance(incoming, dict):
        for key, value in incoming.items():
            base[key] = _deep_merge(base[key], value) if key in base else value
        return base
    if isinstance(base, list) and isinstance(incoming, list):
        append_remainder = False
        for i, item in enumerate(incoming):
            if append_remainder or i >= len(base):
                base.append(item)
                continue
            existing = base[i]
            # Streamed tool arguments can deliver either cumulative arrays
            # (same item, with its fields arriving over several chunks) or
            # incremental array entries (the next edit arrives at index 0).
            # If two object fragments share a key but disagree on its value,
            # they cannot be fragments of the same object: preserve the new
            # entry instead of merging it over the earlier batch edit.
            if isinstance(existing, dict) and isinstance(item, dict):
                overlap = existing.keys() & item.keys()
                if any(existing[key] != item[key] for key in overlap):
                    base.append(item)
                    append_remainder = True
                    continue
            base[i] = _deep_merge(existing, item)
        return base
    return incoming


def _merge_streamed_tool_calls(accumulator, chunk_calls):
    """Fold one streamed Ollama chunk into the running tool-call accumulator.

    Ollama streams ``function.arguments`` in several shapes depending on version
    and payload size: partial JSON *string* fragments spread across many chunks,
    partial *dicts* (one or more fields per chunk), or a mix of both. A naive
    implementation that keeps only the most recent chunk retains just the tail
    fragment, so large or nested payloads arrive with fields like new_text
    silently missing. To reconstruct the full arguments we therefore accumulate
    EVERY fragment per tool-call index: string pieces are concatenated in order,
    and dict pieces are merged cumulatively (later chunks may add or update keys).
    """
    for position, call in enumerate(chunk_calls):
        function = (call or {}).get("function") or {}
        name = function.get("name", "")
        args = function.get("arguments")
        index = call.get("index", position)
        entry = next((e for e in accumulator if e["_index"] == index), None)
        if entry is None:
            entry = {"_index": index, "name": "", "_arg_buffer": "", "_merged_dict": {}}
            accumulator.append(entry)
        if name:
            entry["name"] = name
        if isinstance(args, str):
            entry["_arg_buffer"] += args
        elif isinstance(args, dict):
            # Deep-merge cumulatively so no field from an earlier chunk is lost
            # when a later chunk carries only the remaining keys (or vice
            # versa), including nested structures.
            _deep_merge(entry["_merged_dict"], args)


def _materialize_tool_calls(accumulator, fallback=None):
    """Build final tool-call objects from the streaming accumulator.

    Returns the reconstructed calls (arguments as a concatenated JSON string or a
    dict), falling back to ``fallback`` when nothing was streamed. The downstream
    parser already accepts arguments as either a JSON string or a dict.

    Reconstruction strategy per call:
      1. If the accumulated string buffer parses as a complete JSON object, use it
         (this is the most faithful reconstruction of what the model emitted).
      2. Otherwise, if any dict fragments were seen, use their cumulative merge.
      3. As a last resort, fall back to the raw buffer string (the downstream
         parser will attempt json.loads on it) or an empty object.
    """
    result = []
    for entry in sorted(accumulator, key=lambda e: e["_index"]):
        buffer = entry.get("_arg_buffer") or ""
        merged_dict = entry.get("_merged_dict") or {}
        arguments = None
        if buffer:
            try:
                parsed = json.loads(buffer)
                if isinstance(parsed, dict):
                    arguments = parsed
                else:
                    # Buffer parsed but is not an object (e.g. a bare string);
                    # keep the raw buffer so the downstream parser can handle it.
                    arguments = buffer
            except (json.JSONDecodeError, ValueError):
                arguments = None
        if arguments is None and merged_dict:
            arguments = merged_dict
        if arguments is None:
            arguments = buffer if buffer else {}
        result.append({"function": {"name": entry["name"], "arguments": arguments}})
    if result:
        return result
    return list(fallback) if fallback else []


def _persist_session(session):
    """Persist full tool transcript so interrupted work can resume without repeating tools."""
    try:
        saved = save_project_state(session["root"], history=session.get("history", []))
        session["state"] = saved
    except Exception as exc:
        print(f"\n[MULTI-FILE] Warning: could not persist conversation state: {exc}", flush=True)
