"""Atomic text/JSONL persistence helpers shared by all modules."""
import json
import os


def atomic_write(path, content):
    """Write text to a file atomically so a crash never leaves a partial file.

    newline="" disables platform newline translation on write, so the exact
    string provided is what lands on disk (no silent \\n -> \\r\\n doubling).
    """
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(content)
    os.replace(tmp, path)


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def append_jsonl(path, entry):
    """Append one JSON object as a single line to a JSONL file."""
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
