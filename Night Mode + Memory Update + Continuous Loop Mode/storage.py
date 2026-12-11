"""Atomic text/JSONL persistence helpers shared by all modules."""
import json
import os
import tempfile


def atomic_write(path, content):
    """Atomically replace a text file using a unique same-directory temp file.

    Unique temporary names prevent concurrent SIM/state writes from colliding.
    The temporary file is closed before os.replace for Windows compatibility.
    """
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    prefix = f".{os.path.basename(path)}."
    fd, temporary = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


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
