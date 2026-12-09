"""Isolated multi-file project mode with local file tools."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

from ollama_client import iter_ollama_lines
from storage import atomic_write
from paths import MULTI_FILE_STATE_FILE
from diagnostics import save_crash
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
            "name": "replace_file",
            "description": ("Fully replace the contents of an existing file in the project root folder only. "
                            "The file must already exist; subdirectories are not allowed. Use this when a whole "
                            "file needs to be rewritten (unlike write_file, it cannot create new files)."),
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"}
            }, "required": ["path", "content"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "batch_edit_files",
            "description": ("Apply multiple file edits in a single tool call to save round trips and tokens. "
                            "Provide an ordered list of operations; each is a write_file, replace_in_file or "
                            "replace_file operation using that tool's arguments plus a 'tool' field naming it. "
                            "Every operation must include ALL of its required arguments (for example "
                            "replace_in_file needs old_text AND new_text). Operations run "
                            "in order (files are re-read between them, so later edits can build on earlier ones). "
                            "Every operation is attempted and the result reports each one as OK or FAILED, so a "
                            "single failure does not hide the others. Group related changes across one or more files here."),
            "parameters": {"type": "object", "properties": {
                "operations": {
                    "type": "array",
                    "description": "Ordered list of edit operations to apply.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "string", "enum": ["write_file", "replace_in_file", "replace_file"]},
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                            "overwrite": {"type": "boolean"},
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "replace_all": {"type": "boolean"}
                        },
                        "required": ["tool", "path"]
                    }
                }
            }, "required": ["operations"]}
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


def start_project_mode(folder, cfg):
    root = Path(folder).expanduser().resolve()
    # Clear legacy single-file source before starting so it cannot be reloaded
    # by a second process if the session is interrupted. Project files are untouched.
    if not clear_source_context():
        raise RuntimeError("Could not clear persistent single-file source memory; project mode was not started.")
    state = save_project_state(root, history=[])
    print(f"[MULTI-FILE] Project mode active: {root}")
    return {"root": root, "history": [], "state": state}


def resume_project_mode():
    session = load_project_state()
    if not session:
        return None
    return session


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
        if name == "replace_file":
            path = _safe_path(root, args.get("path", ""))
            # Root folder only: the file must live directly in the project root.
            if path.parent != root.resolve():
                raise ValueError("replace_file works on files in the project root folder only; subdirectories are not allowed.")
            if not path.is_file():
                raise ValueError(f"File does not exist in the project root: {path.name}. replace_file can only overwrite existing root files.")
            content = args.get("content")
            if not isinstance(content, str):
                raise ValueError("content must be a string.")
            content = content.replace("\r\r\n", "\r\n")
            atomic_write(path, content)
            return f"Replaced {path.name} in project root ({len(content):,} characters)."
        if name == "replace_in_file":
            path = _safe_path(root, args.get("path", ""))
            if not path.is_file():
                raise ValueError("File does not exist.")
            old, new = args.get("old_text"), args.get("new_text")
            if not isinstance(old, str) or not old:
                raise ValueError("old_text must be a non-empty string.")
            if not isinstance(new, str):
                raise ValueError("new_text must be a string.")
            content = _read_text(path)
            newline = "\r\n" if "\r\n" in content else "\n"
            normalized = content.replace("\r\n", "\n").replace("\r", "\n")
            old_normalized = old.replace("\r\n", "\n").replace("\r", "\n")
            new_normalized = new.replace("\r\n", "\n").replace("\r", "\n")
            count = normalized.count(old_normalized)
            if count == 0:
                raise ValueError("Exact old_text was not found; read the current file and retry.")
            if count > 1 and not args.get("replace_all", False):
                raise ValueError(f"old_text occurs {count} times; provide a more specific block or set replace_all=true.")
            updated = (normalized.replace(old_normalized, new_normalized) if args.get("replace_all", False)
                       else normalized.replace(old_normalized, new_normalized, 1))
            if newline == "\r\n":
                updated = updated.replace("\n", "\r\n")
            atomic_write(path, updated)
            return f"Updated {path.relative_to(root).as_posix()} ({count if args.get('replace_all', False) else 1} replacement(s))."
        if name == "batch_edit_files":
            operations = args.get("operations")
            if not isinstance(operations, list) or not operations:
                raise ValueError("operations must be a non-empty list of edit operations.")
            lines, ok_count = [], 0
            for index, operation in enumerate(operations, 1):
                if not isinstance(operation, dict):
                    lines.append(f"[{index}] FAILED: operation must be an object with 'tool' and 'path'.")
                    continue
                op_tool = operation.get("tool")
                if op_tool not in ("write_file", "replace_in_file", "replace_file"):
                    lines.append(f"[{index}] FAILED: tool must be 'write_file', 'replace_in_file' or 'replace_file'.")
                    continue
                # Validate required arguments up front so the model gets one clear,
                # actionable message per operation instead of a generic failure.
                missing = []
                if not isinstance(operation.get("path"), str) or not operation.get("path", "").strip():
                    missing.append("path")
                if op_tool in ("write_file", "replace_file"):
                    if not isinstance(operation.get("content"), str):
                        missing.append("content")
                if op_tool == "replace_in_file":
                    if not isinstance(operation.get("old_text"), str) or not operation.get("old_text", "").strip():
                        missing.append("old_text")
                    if not isinstance(operation.get("new_text"), str):
                        missing.append("new_text")
                if missing:
                    lines.append(f"[{index}] FAILED ({op_tool} {operation.get('path', '?')}): missing required argument(s): {', '.join(missing)}. Re-send the batch with every operation fully specified.")
                    continue
                result = _execute_tool(op_tool, {key: value for key, value in operation.items() if key != "tool"}, root)
                label = f"{op_tool} {operation.get('path', '')}"
                if isinstance(result, str) and result.startswith("TOOL ERROR"):
                    lines.append(f"[{index}] FAILED ({label}): {result}")
                else:
                    ok_count += 1
                    lines.append(f"[{index}] OK ({label}): {result}")
            return f"BATCH EDIT: {ok_count}/{len(operations)} operation(s) succeeded.\n" + "\n".join(lines)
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
        "to fully rewrite an existing file when needed. Use replace_in_file for precise edits, and "
        "replace_file to fully rewrite an EXISTING file in the "
        "project root folder only (it cannot create files or touch subdirectories). When a change "
        "touches several places (across one or more files), group those edits into a single "
        "batch_edit_files call: it applies an ordered list of write_file/replace_in_file/"
        "replace_file operations in one round, saving tokens and keeping related "
        "edits together. Every batch operation MUST be fully specified with all required arguments "
        "(e.g. a replace_in_file needs both old_text AND new_text) or it will fail. Use run_python to execute Python snippets in the project "
        "folder (test imports, run scripts, inspect values). Reads are not intentionally "
        "character-truncated; use line ranges when a very large file would consume excessive "
        "context. After edits, "
        "reread changed sections and check related interfaces. Never claim a change was made "
        "unless a tool confirms it. Do not use tools for unrelated locations.\n\n"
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


def _merge_streamed_tool_calls(accumulator, chunk_calls):
    """Fold one streamed Ollama chunk into the running tool-call accumulator.

    Ollama streams ``function.arguments`` as partial JSON string fragments spread
    across many chunks (and occasionally as partial dicts). A naive implementation
    that keeps only the most recent chunk retains just the tail fragment, so large
    or nested payloads -- such as a batch_edit_files call whose operations each
    carry old_text/new_text -- arrive with fields like new_text silently missing.
    Concatenating every fragment per tool-call index reconstructs the full JSON.
    """
    for position, call in enumerate(chunk_calls):
        function = (call or {}).get("function") or {}
        name = function.get("name", "")
        args = function.get("arguments")
        index = call.get("index", position)
        entry = next((e for e in accumulator if e["_index"] == index), None)
        if entry is None:
            entry = {"_index": index, "name": "", "_arg_buffer": "", "_last_dict": None}
            accumulator.append(entry)
        if name:
            entry["name"] = name
        if isinstance(args, str):
            entry["_arg_buffer"] += args
        elif isinstance(args, dict):
            entry["_last_dict"] = args


def _materialize_tool_calls(accumulator, fallback=None):
    """Build final tool-call objects from the streaming accumulator.

    Returns the reconstructed calls (arguments as a concatenated JSON string or a
    dict), falling back to ``fallback`` when nothing was streamed. The downstream
    parser already accepts arguments as either a JSON string or a dict.
    """
    result = []
    for entry in sorted(accumulator, key=lambda e: e["_index"]):
        if entry["_arg_buffer"]:
            arguments = entry["_arg_buffer"]
        elif entry["_last_dict"] is not None:
            arguments = entry["_last_dict"]
        else:
            arguments = {}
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


def run_project_turn(prompt, cfg, session, max_tool_rounds=None):
    # max_tool_rounds is retained as an ignored compatibility argument for older callers.
    messages = [{"role": "system", "content": _project_system_prompt(session, cfg)}]
    messages.extend(session.get("history", []))
    messages.append({"role": "user", "content": prompt})
    print("\n--- MULTI-FILE PROJECT RESPONSE ---")

    repeated_fingerprint = None
    repeated_count = 0
    while True:
        payload = {
            "model": cfg["model"], "messages": messages, "stream": True,
            "think": True, "tools": TOOL_DEFINITIONS,
            "options": {key: cfg[key] for key in ("num_ctx", "temperature", "top_p", "repeat_penalty", "num_predict")}
        }
        full_content, thinking, final_message, stats = [], False, None, {}
        streamed_tool_calls = []
        try:
            for raw in iter_ollama_lines(payload, timeout=3600):
                if not raw.strip():
                    continue
                data = json.loads(raw.decode("utf-8", errors="replace"))
                if "error" in data:
                    save_crash(cfg, data["error"], "Multi-file mode")
                    print(f"\n[MULTI-FILE ERROR] {data['error']}")
                    session["history"] = messages[1:]
                    _persist_session(session)
                    return
                message = data.get("message") or {}
                final_message = message if message else final_message
                if message.get("tool_calls"):
                    _merge_streamed_tool_calls(streamed_tool_calls, message["tool_calls"])
                thinking_text = message.get("thinking", "")
                content_text = message.get("content", "")
                if thinking_text:
                    if not thinking:
                        print("[Thinking...] ", end="", flush=True)
                        thinking = True
                    print(thinking_text, end="", flush=True)
                if content_text:
                    if thinking:
                        print("\n\n[Answer]\n", end="", flush=True)
                        thinking = False
                    print(content_text, end="", flush=True)
                    full_content.append(content_text)
                if data.get("done"):
                    stats = data
                    break
            if not stats:
                save_crash(cfg, "Multi-file stream ended without done flag", "")
                print("\n[MULTI-FILE ERROR] Stream ended before completion.")
                session["history"] = messages[1:]
                _persist_session(session)
                return
        except Exception:
            trace = traceback.format_exc()
            save_crash(cfg, "Multi-file streaming exception", trace)
            print("\n" + trace)
            session["history"] = messages[1:]
            _persist_session(session)
            return

        tool_calls = _materialize_tool_calls(streamed_tool_calls, (final_message or {}).get("tool_calls"))
        assistant_message = {"role": "assistant", "content": "".join(full_content)}
        if tool_calls:
            assistant_message["tool_calls"] = tool_calls
            messages.append(assistant_message)
            for call in tool_calls:
                fingerprint = _tool_call_fingerprint(call)
                if fingerprint == repeated_fingerprint:
                    repeated_count += 1
                else:
                    repeated_fingerprint, repeated_count = fingerprint, 1
                function = call.get("function") or {}
                name = function.get("name", "")
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                if repeated_count >= REPEATED_TOOL_CALL_ABORT:
                    result = ("TOOL LOOP GUARD: The same tool call has been repeated without progress. "
                              "Stop repeating it, use a different investigation/edit strategy, or explain the blocker.")
                    print("\n[MULTI-FILE] Repeated-call loop guard stopped an unproductive cycle.", flush=True)
                elif repeated_count >= REPEATED_TOOL_CALL_WARNING:
                    result = ("TOOL LOOP WARNING: This exact tool call has repeated several times. "
                              "Its result is unlikely to change; choose a different operation or proceed with available information.")
                else:
                    result = _execute_tool(name, arguments if isinstance(arguments, dict) else {}, session["root"])
                print(f"\n[FILE TOOL] {name}: {result.splitlines()[0][:220]}", flush=True)
                messages.append({"role": "tool", "tool_name": name, "content": result})
            # Persist after each tool round. Full assistant tool_calls and matching tool
            # results remain paired in history, including if the process is interrupted.
            session["history"] = messages[1:]
            _persist_session(session)
            continue

        reply = "".join(full_content).strip()
        if reply:
            messages.append({"role": "assistant", "content": reply})
        session["history"] = messages[1:]
        _persist_session(session)
        return


def project_mode_command(argument, cfg, session=None):
    """Handle /multifile and /mf subcommands. Returns the active session or None."""
    arg = (argument or "").strip()
    lower = arg.lower()
    if lower in ("exit", "off", "close"):
        print("[MULTI-FILE] Exited project mode. Normal chat is active again.")
        return None
    if lower == "status":
        if session:
            print(f"[MULTI-FILE] Active: {session['root']} | {len(session.get('history', []))} history messages")
        else:
            print("[MULTI-FILE] Not active.")
        return session
    if lower in ("rescan", "restart"):
        if not session:
            print("[MULTI-FILE] No active project. Use /multifile to select a folder.")
            return None
        try:
            return start_project_mode(session["root"], cfg)
        except Exception as exc:
            print(f"[MULTI-FILE] Restart failed: {exc}")
            return session
    if lower == "resume":
        resumed = resume_project_mode()
        if resumed:
            print(f"[MULTI-FILE] Resumed {resumed['root']}.")
            return resumed
        print("[MULTI-FILE] No saved project session is available.")
        return session
    if session:
        print("[MULTI-FILE] Already active. Use /mf status, /mf rescan, or /mf exit.")
        return session
    folder = arg.strip('"') if arg else input("Project folder path: ").strip().strip('"')
    if not folder:
        print("[MULTI-FILE] Cancelled.")
        return None
    try:
        return start_project_mode(folder, cfg)
    except Exception as exc:
        print(f"[MULTI-FILE] Could not start project mode: {exc}")
        return None
