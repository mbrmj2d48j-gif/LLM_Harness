"""Persistent single-file source-code memory and import helpers.

Multi-file mode clears this on start so the legacy single-file context cannot
be silently reloaded while a project is active. A tombstone records that clear
so later instances do not migrate the old copy back in.
"""
import os

from paths import SOURCE_CONTEXT_FILE, SOURCE_CLEARED_TOMBSTONE


def load_source_context():
    try:
        with open(SOURCE_CONTEXT_FILE, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


def clear_source_context():
    """Remove the legacy source file and mark it cleared. Returns success."""
    try:
        if os.path.exists(SOURCE_CONTEXT_FILE):
            os.remove(SOURCE_CONTEXT_FILE)
        with open(SOURCE_CLEARED_TOMBSTONE, "w", encoding="utf-8") as f:
            f.write("cleared\n")
        return True
    except OSError:
        return False
