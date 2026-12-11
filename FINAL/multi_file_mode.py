"""Project-scoped multi-file mode with local file tools."""
import json
import os
import re
import shutil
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
            "description": ("Read a text file inside the active project. Files under 100,000 characters "
                            "are read normally. For files at or above 100,000 characters, an "
                            "unranged read returns PART 1 OF 2; call again with part=2 to read "
                            "the second half. The split uses a reasonably balanced nearby line boundary when possible; "
                            "otherwise it uses the character midpoint. "
                            "Explicit start_line/end_line ranges are always respected."),
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
                "part": {"type": "integer", "enum": [1, 2],
                         "description": "For files >=100,000 characters, select first or second half."}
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
                "overwrite": {"type": "boolean", "description": (
                    "Set true whenever path already exists and you intend to replace its contents, "
                    "including after reading it. Omit or set false only when creating a new file."
                )}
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
                            "files under the active project root. Edits for each individual file are staged "
                            "in memory and applied in order, then that file is written once only if every edit "
                            "for it succeeds. If one edit for a file fails, all staged edits for that file are "
                            "discarded; other files remain independent. Results identify every edit and file."),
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
            "name": "run_javascript",
            "description": ("Run JavaScript with Node.js in the active project folder. Provide either a project-relative script path or inline code. "
                            "Use it to test generated JavaScript, check runtime behavior, and inspect stdout/stderr and the exit code. "
                            "Optional args are passed to a script; execution is time-limited. NOT SANDBOXED: runs with the user's OS permissions; only execute trusted task-related code."),
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string", "description": "Project-relative JavaScript file to execute (for example src/main.js)."},
                "code": {"type": "string", "description": "Inline JavaScript source; use this instead of path for a quick test."},
                "args": {"type": "array", "items": {"type": "string"}, "description": "Optional command-line arguments for a script path."},
                "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300}
            }, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run a Python code snippet in the active project folder using the same interpreter as this program. Use it to test imports, run scripts, inspect values, or verify behavior. Prints stdout/stderr and the exit code. NOT SANDBOXED: runs with the user's OS permissions; only execute trusted task-related code.",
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
    """Read UTF-8 text without changing line endings or a leading BOM."""
    with path.open("rb") as stream:
        sample = stream.read(8192)
        if b"\x00" in sample:
            raise ValueError("Binary file; text reading is unavailable.")
        raw = sample + stream.read()
    return raw.decode("utf-8-sig")


def _read_text_with_bom(path: Path):
    """Return decoded UTF-8 text and whether the original file had a UTF-8 BOM."""
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        raise ValueError("Binary file; text editing is unavailable.")
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    return raw.decode("utf-8-sig"), has_bom


def _write_text_with_bom(path: Path, content: str, has_bom: bool):
    """Atomically write UTF-8 while preserving an existing UTF-8 BOM."""
    atomic_write(path, ("\ufeff" if has_bom else "") + content)


def _normalize_newlines_with_map(text: str):
    """Normalize CRLF/CR to LF and retain offsets into the original text."""
    chars = []
    offsets = []
    i = 0
    while i < len(text):
        offsets.append(i)
        ch = text[i]
        if ch == "\r":
            chars.append("\n")
            if i + 1 < len(text) and text[i + 1] == "\n":
                i += 2
            else:
                i += 1
        else:
            chars.append(ch)
            i += 1
    return "".join(chars), offsets


def _preferred_newline(text: str, start: int = 0, end: int | None = None) -> str:
    sample = text[start:end] if end is not None else text
    crlf = sample.count("\r\n")
    lf = sample.count("\n") - crlf
    cr = sample.count("\r") - crlf
    if crlf >= lf and crlf >= cr and crlf:
        return "\r\n"
    if cr > lf and cr:
        return "\r"
    if lf:
        return "\n"
    return "\r\n" if "\r\n" in text else "\n"


def _replace_in_text(content: str, old: str, new: str, replace_all: bool):
    """Apply one exact block replacement without rewriting untouched line endings."""
    normalized, offsets = _normalize_newlines_with_map(content)
    old_normalized = old.replace("\r\n", "\n").replace("\r", "\n")
    new_normalized = new.replace("\r\n", "\n").replace("\r", "\n")
    count = normalized.count(old_normalized)
    if count == 0:
        first_anchor = next((line.strip() for line in old.splitlines() if line.strip()), "")
        detail = "Exact old_text was not found (including CRLF/LF-normalized matching)."
        if first_anchor:
            anchor = first_anchor[:100]
            anchor_index = content.find(anchor)
            if anchor_index >= 0:
                anchor_line = content.count("\n", 0, anchor_index) + 1
                detail += (f" The first non-empty line occurs at line {anchor_line}, "
                           "but the complete block differs; check the surrounding context/indentation.")
            else:
                detail += " The first non-empty line of the requested block was not found."
        detail += f" Current file: {len(content):,} characters; requested block: {len(old):,} characters. File was not changed."
        raise ValueError(detail)
    if count > 1 and not replace_all:
        raise ValueError(f"old_text occurs {count} times; provide a more specific block or set replace_all=true. File was not changed.")

    matches = []
    cursor = 0
    while True:
        found = normalized.find(old_normalized, cursor)
        if found < 0:
            break
        matches.append(found)
        cursor = found + (len(old_normalized) if replace_all else 1)
        if not replace_all:
            break

    # Replace from right to left so offsets for earlier matches remain valid.
    updated = content
    for found in reversed(matches):
        end_norm = found + len(old_normalized)
        raw_start = offsets[found]
        raw_end = offsets[end_norm] if end_norm < len(offsets) else len(content)
        newline = _preferred_newline(content, raw_start, raw_end)
        replacement = new_normalized.replace("\n", newline)
        updated = updated[:raw_start] + replacement + updated[raw_end:]
    return updated, len(matches)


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
    if not root.is_dir():
        raise NotADirectoryError(
            f"Project folder does not exist or is not a directory: {root}")
    # Remove any stale file from the retired single-file source-memory mode.
    # Project files are untouched.
    if not clear_source_context():
        raise RuntimeError("Could not clear persistent single-file source memory; project mode was not started.")
    state = save_project_state(root, history=[])
    print(f"[MULTI-FILE] Project mode active: {root}")
    return {"root": root, "history": [], "state": state}


def _apply_block_replace(path: Path, old: str, new: str, replace_all: bool):
    """Replace an exact block and atomically write only after validation."""
    if not path.is_file():
        raise ValueError("File does not exist.")
    content, has_bom = _read_text_with_bom(path)
    updated, count = _replace_in_text(content, old, new, replace_all)
    _write_text_with_bom(path, updated, has_bom)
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



def _run_process(command, root: Path, timeout: int, cancel_event=None):
    """Run a test process with bounded time and cooperative cancellation."""
    proc = subprocess.Popen(
        command, cwd=str(root), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, errors="replace"
    )
    deadline = time.monotonic() + timeout
    while True:
        if cancel_event is not None and cancel_event.is_set():
            try:
                proc.kill()
            except OSError:
                pass  # The process may have exited between the check and kill.
            stdout, stderr = proc.communicate()
            return "CANCELLED", proc.returncode, stdout or "", stderr or ""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            try:
                proc.kill()
            except OSError:
                pass
            stdout, stderr = proc.communicate()
            return "TIMEOUT", proc.returncode, stdout or "", stderr or ""
        try:
            stdout, stderr = proc.communicate(timeout=min(0.2, remaining))
            return "DONE", proc.returncode, stdout or "", stderr or ""
        except subprocess.TimeoutExpired:
            continue


def _execute_tool(name, args, root: Path, cancel_event=None):
    try:
        if name == "list_project_files":
            return _list_files(root, args.get("subdirectory", "."))
        if name == "read_file":
            path = _safe_path(root, args.get("path", ""))
            if not path.is_file():
                raise ValueError("File does not exist.")
            content = _read_text(path)
            total_chars = len(content)
            lines = content.splitlines(keepends=True)
            total_lines = len(lines)
            if total_lines == 0:
                return (f"FILE: {path.relative_to(root).as_posix()}\n"
                        f"READ STATUS: COMPLETE\nTOTAL CHARACTERS: 0\nTOTAL LINES: 0\n"
                        "END OF FILE REACHED — NO REMAINING CONTENT.")

            has_range = "start_line" in args or "end_line" in args
            part = args.get("part")
            if part is not None and has_range:
                raise ValueError("Use either part=1/2 or start_line/end_line, not both.")

            if part is not None or (not has_range and total_chars >= 100_000):
                if total_chars < 100_000:
                    raise ValueError("part=1/2 is only available for files at or above 100,000 characters.")
                if part is None:
                    part = 1
                try:
                    part = int(part)
                except (TypeError, ValueError):
                    raise ValueError("part must be 1 or 2.")
                if part not in (1, 2):
                    raise ValueError("part must be 1 or 2.")

                # Prefer a clean line boundary, but do not create wildly
                # unbalanced halves just to preserve one unusually long line.
                cumulative = []
                total = 0
                for line in lines[:-1]:
                    total += len(line)
                    cumulative.append(total)
                split_at = None
                if cumulative:
                    candidate = min(cumulative, key=lambda value: abs(value - total_chars / 2))
                    if total_chars * 0.35 <= candidate <= total_chars * 0.65:
                        split_at = candidate
                split_on_line_boundary = split_at is not None
                if split_at is None:
                    split_at = total_chars // 2
                    # Do not split the two characters of a CRLF sequence.
                    if (0 < split_at < total_chars and content[split_at - 1] == "\r"
                            and content[split_at] == "\n"):
                        split_at += 1
                first_text = content[:split_at]
                second_text = content[split_at:]
                if split_on_line_boundary:
                    first_line_count = len(first_text.splitlines())
                    if part == 1:
                        selected = first_text
                        char_start, char_end = 1, split_at
                        line_start, line_end = 1, first_line_count
                    else:
                        selected = second_text
                        char_start, char_end = split_at + 1, total_chars
                        line_start, line_end = first_line_count + 1, total_lines
                    split_note = "Split at the nearest reasonably balanced line boundary."
                else:
                    split_line = content.count("\n", 0, split_at) + 1
                    if part == 1:
                        selected = first_text
                        char_start, char_end = 1, split_at
                        line_start, line_end = 1, split_line
                    else:
                        selected = second_text
                        char_start, char_end = split_at + 1, total_chars
                        line_start, line_end = split_line, total_lines
                    split_note = (f"No reasonably balanced line boundary was available; split at the "
                                  f"character midpoint within line {split_line}.")
                status = ("PARTIAL — PART 2 OF 2 REMAINS; call read_file with part=2."
                          if part == 1 else
                          "SECOND HALF RETURNED; END OF FILE REACHED. Combine with Part 1 for full-file coverage.")
                return (f"FILE: {path.relative_to(root).as_posix()}\n"
                        f"TOTAL CHARACTERS: {total_chars:,}\nTOTAL LINES: {total_lines:,}\n"
                        f"READ MODE: TWO-PART (100,000+ CHARACTER FILE)\n"
                        f"PART {part} OF 2\nCHARACTER RANGE: {char_start:,}-{char_end:,}\n"
                        f"LINE RANGE: {line_start:,}-{line_end:,}\n"
                        f"READ STATUS: {status}\n{split_note}\n"
                        "----- SECTION CONTENT -----\n" + selected)

            start = max(1, int(args.get("start_line", 1)))
            if start > total_lines:
                raise ValueError(f"start_line {start} is beyond EOF; file has {total_lines} lines.")
            end = int(args.get("end_line", total_lines))
            if end < start:
                raise ValueError("end_line must be greater than or equal to start_line.")
            actual_end = min(end, total_lines)
            selected = "".join(lines[start - 1:actual_end])
            complete = start == 1 and actual_end == total_lines
            if complete:
                status = "COMPLETE — WHOLE FILE RETURNED; END OF FILE REACHED; NO REMAINING LINES."
            elif actual_end == total_lines:
                status = ("REQUESTED RANGE COMPLETE — END OF FILE REACHED; "
                          f"EARLIER LINES 1-{start - 1} WERE NOT INCLUDED.")
            else:
                status = (f"PARTIAL — {total_lines - actual_end:,} LINE(S) REMAIN; "
                          f"next read should start at line {actual_end + 1}.")
            return (f"FILE: {path.relative_to(root).as_posix()}\n"
                    f"READ STATUS: {status}\n"
                    f"LINES RETURNED: {start:,}-{actual_end:,} OF {total_lines:,}\n"
                    f"TOTAL CHARACTERS: {total_chars:,}\n"
                    f"COVERAGE: {'FULL FILE' if complete else 'REQUESTED RANGE ONLY'}\n"
                    "----- SECTION CONTENT -----\n" + selected)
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
                        # Search incrementally: a large log/source file should
                        # not be copied into memory just to find matching lines.
                        with path.open("r", encoding="utf-8-sig") as stream:
                            sample = stream.read(8192)
                            if "\x00" in sample:
                                continue
                            stream.seek(0)
                            for number, line in enumerate(stream, 1):
                                if "\x00" in line:
                                    break
                                if q in line.casefold():
                                    rel = path.relative_to(root).as_posix()
                                    matches.append(
                                        f"{rel}:{number}: {line.strip()[:350]}")
                                    if len(matches) >= limit:
                                        return "\n".join(matches) + "\n[RESULT LIMIT REACHED]"
                    except (OSError, UnicodeDecodeError, ValueError):
                        continue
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

            # Group by resolved path while preserving the original order within each file.
            grouped = {}
            invalid = []
            for index, edit in enumerate(edits):
                if not isinstance(edit, dict):
                    invalid.append(f"FAILED edit {index}: edit entry is not an object.")
                    continue
                raw_path = edit.get("path")
                relative = raw_path if isinstance(raw_path, str) else ""
                try:
                    if not relative.strip():
                        raise ValueError("path must be a non-empty string.")
                    resolved = _safe_path(root, relative)
                    # Keep every edit with a valid target path in that file's
                    # transaction. Argument validation happens during staging so
                    # one malformed edit cannot be silently ignored while later
                    # edits to the same file are committed.
                    grouped.setdefault(resolved, []).append((index, edit, relative))
                except Exception as exc:
                    invalid.append(f"FAILED edit {index} ({relative or '<no path>'}): {type(exc).__name__}: {exc}")

            output = [f"BATCH EDIT: {len(edits)} requested edit(s); per-file transactions."]
            output.extend(invalid)
            committed = 0
            rolled_back = 0
            for resolved, file_edits in grouped.items():
                rel = resolved.relative_to(root).as_posix()
                if not resolved.is_file():
                    for index, _edit, _relative in file_edits:
                        output.append(f"FAILED edit {index} [{rel}]: file does not exist; no changes made.")
                    continue
                try:
                    working, has_bom = _read_text_with_bom(resolved)
                except Exception as exc:
                    for index, _edit, _relative in file_edits:
                        output.append(f"FAILED edit {index} [{rel}]: could not read file: {type(exc).__name__}: {exc}")
                    continue

                staged_results = []
                failure = None
                for index, edit, _relative in file_edits:
                    try:
                        old_text = edit.get("old_text")
                        new_text = edit.get("new_text")
                        if not isinstance(old_text, str) or not old_text:
                            raise ValueError("old_text must be a non-empty string.")
                        if not isinstance(new_text, str):
                            raise ValueError("new_text must be a string.")
                        working, count = _replace_in_text(
                            working, old_text, new_text,
                            bool(edit.get("replace_all", False)))
                        staged_results.append((index, count))
                    except Exception as exc:
                        failure = (index, exc)
                        break

                if failure is not None:
                    failed_index, exc = failure
                    for index, _count in staged_results:
                        output.append(f"ROLLED BACK edit {index} [{rel}]: staged change discarded because edit {failed_index} failed.")
                        rolled_back += 1
                    output.append(f"FAILED edit {failed_index} [{rel}]: {type(exc).__name__}: {exc}")
                    for index, _edit, _relative in file_edits:
                        if index > failed_index:
                            output.append(f"SKIPPED edit {index} [{rel}]: file transaction aborted after edit {failed_index} failed.")
                    continue

                try:
                    _write_text_with_bom(resolved, working, has_bom)
                    for index, count in staged_results:
                        output.append(f"APPLIED edit {index} [{rel}]: {count} replacement(s).")
                        committed += 1
                    output.append(f"COMMITTED [{rel}]: {len(staged_results)} edit(s), one atomic file write.")
                except Exception as exc:
                    for index, _count in staged_results:
                        output.append(f"FAILED edit {index} [{rel}]: write failed; no commit confirmed: {type(exc).__name__}: {exc}")

            output.append(f"SUMMARY: {committed} edit(s) committed; {rolled_back} staged edit(s) rolled back; other failures/skips are listed above.")
            return "\n".join(output)
        if name == "run_javascript":
            code = args.get("code")
            script = args.get("path")
            if bool(code and code.strip()) == bool(script and str(script).strip()):
                raise ValueError("Provide exactly one of 'path' or non-empty 'code'.")
            node = shutil.which("node")
            if not node:
                raise RuntimeError("Node.js was not found on PATH. Install the Node.js LTS version and restart the harness.")
            command = [node]
            if script:
                script_path = _safe_path(root, script)
                if not script_path.is_file():
                    raise ValueError(f"JavaScript file does not exist: {script}")
                command.append(str(script_path))
                script_args = args.get("args", [])
                if not isinstance(script_args, list) or any(not isinstance(item, str) for item in script_args):
                    raise ValueError("args must be an array of strings.")
                command.extend(script_args)
            else:
                if args.get("args"):
                    raise ValueError("args can only be used when executing a script path.")
                command.extend(["-e", code])
            timeout = max(1, min(300, int(args.get("timeout_seconds", 30))))
            status, returncode, raw_stdout, raw_stderr = _run_process(
                command, root, timeout, cancel_event)
            stdout = raw_stdout.strip()
            stderr = raw_stderr.strip()
            if status == "CANCELLED":
                return "CANCELLED: JavaScript execution stopped by the user."
            if status == "TIMEOUT":
                status_line = f"TIMEOUT after {timeout}s"
            else:
                status_line = f"EXIT CODE: {returncode}"
            parts = [status_line, f"COMMAND: {' '.join(command[:2])}"]
            if stdout:
                parts.append(f"STDOUT:\n{stdout[:20000]}")
            if stderr:
                parts.append(f"STDERR:\n{stderr[:10000]}")
            if not stdout and not stderr:
                parts.append("(no output)")
            return "\n".join(parts)
        if name == "run_python":
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                raise ValueError("code must be a non-empty string.")
            timeout = max(1, min(300, int(args.get("timeout_seconds", 30))))
            status, returncode, raw_stdout, raw_stderr = _run_process(
                [sys.executable, "-c", code], root, timeout, cancel_event)
            stdout = raw_stdout.strip()
            stderr = raw_stderr.strip()
            if status == "CANCELLED":
                return "CANCELLED: Python execution stopped by the user."
            if status == "TIMEOUT":
                status_line = f"TIMEOUT after {timeout}s"
            else:
                status_line = f"EXIT CODE: {returncode}"
            parts = [status_line]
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
        "\n\nYou are operating in MULTI-FILE PROJECT MODE. The file tools are restricted to the active project. "
        "Python and Node.js subprocesses are NOT sandboxed and run with the user's normal OS permissions; "
        "do not access files outside the project or use the network unless the user explicitly requests it. "
        "Only execute trusted, task-related code. No precomputed project summary is available. "
        "Discover architecture as needed using the project inventory, search, and targeted "
        "file reads. Do not scan or read the entire project without a task-specific reason."
        "\n\nUse list/search/read tools to locate and inspect the specific files and "
        "relevant sections needed for the user's requested change. Inspect the current "
        "contents of every target file and any related files needed to understand interfaces "
        "before editing. You may CREATE NEW FILES whenever you deem them necessary for the task: "
        "use write_file to add a new module/helper/test/config/data file anywhere under the project "
        "root (parent folders are created automatically, so new subdirectories are fine), and use it "
        "to fully rewrite an existing file when needed. For write_file, ALWAYS set overwrite=true "
        "when the target path already exists, including when you have just read that file; omit it "
        "or set it false only for a genuinely new file. If write_file returns the specific error "
        "'File already exists. Set overwrite=true to replace it.', immediately retry the same write "
        "with the same path and content and overwrite=true. Do not reread the file or restart the "
        "editing workflow solely because of this error. Use replace_in_file for precise single-file "
        "edits, or batch_edit_files to apply many exact-block replacements across multiple files in a "
        "single call. Edits are staged in order per file and committed with one atomic write only if "
        "every edit for that file succeeds; a failed edit rolls back that file's staged changes while "
        "other files remain independent. The result identifies each applied, failed, rolled-back, or skipped edit. "
        "Use run_python to execute Python snippets in the project "
        "folder (test imports, run scripts, inspect values). Use run_javascript to execute generated JavaScript "
        "with Node.js, either by project-relative script path or inline code; it returns stdout, stderr, exit code, "
        "and enforces a timeout. Script paths must remain inside the active project. Files under 100,000 characters are read normally. "
        "For files at or above 100,000 characters, an unranged read returns Part 1 of 2; call read_file with part=2 "
        "to retrieve the second half before making whole-file decisions. The split uses a reasonably balanced line "
        "boundary near the character midpoint when available; otherwise it uses the character midpoint. Explicit "
        "line ranges are respected. "
        "Every read states whether it is complete or partial and whether EOF was reached. After edits, "
        "reread changed sections and check related interfaces. Never claim a change was made "
        "unless a tool confirms it. Do not use tools for unrelated locations."
        "\n\nBATCHING: You may (and should) issue MULTIPLE independent tool calls in a single "
        "response -- e.g. several read_file / search_project calls at once, or multiple edits via "
        "batch_edit_files. All calls in a round are executed and their results returned together, so "
        "group the calls you can make without waiting on each other's output into one response to work "
        "faster. Only sequence calls when a later call depends on an earlier call's result.\n\n"
        "ACTIVE PROJECT ROOT: " + str(session["root"])
    )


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
        for i, item in enumerate(incoming):
            if i < len(base):
                base[i] = _deep_merge(base[i], item)
            else:
                base.append(item)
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
    """Reconstruct streamed calls, preferring a complete final-message payload.

    Ollama may stream argument dictionaries in fragments or stream JSON strings.
    If the final response contains a complete, valid tool_calls array, preserve it
    (including metadata) instead of preferring a possibly incomplete accumulator.
    """
    def valid_calls(calls):
        if not isinstance(calls, list) or not calls:
            return False
        for call in calls:
            if not isinstance(call, dict):
                return False
            function = call.get("function") or {}
            if not isinstance(function, dict) or not function.get("name"):
                return False
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (json.JSONDecodeError, ValueError):
                    return False
            if not isinstance(arguments, dict):
                return False
        return True

    if valid_calls(fallback):
        return list(fallback)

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
            except (json.JSONDecodeError, ValueError):
                arguments = None
        if arguments is None and merged_dict:
            arguments = merged_dict
        if arguments is None:
            # Keep malformed non-empty data visible to the caller; it must not
            # silently become {} and execute a tool with missing arguments.
            arguments = buffer if buffer else {}
        result.append({"function": {"name": entry["name"], "arguments": arguments}})
    if result:
        return result
    return list(fallback) if fallback else []


def _persist_session(session):
    """Persist the transcript; return False rather than silently claiming success."""
    try:
        saved = save_project_state(session["root"], history=session.get("history", []))
        session["state"] = saved
        return True
    except Exception as exc:
        print(f"\n[MULTI-FILE] Warning: could not persist conversation state: {exc}", flush=True)
        return False
