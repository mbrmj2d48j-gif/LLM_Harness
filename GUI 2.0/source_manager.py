"""Persistent single-file source-code memory and import helpers.

Multi-file mode clears this on start so the old single-file context cannot
be silently reloaded while a project is active. A tombstone records that clear
so later instances do not migrate the old copy back in.
"""
import os

from paths import SOURCE_CONTEXT_FILE, SOURCE_CLEARED_TOMBSTONE


def clear_source_context():
    """Remove the old source file and mark it cleared. Returns success."""
    try:
        if os.path.exists(SOURCE_CONTEXT_FILE):
            os.remove(SOURCE_CONTEXT_FILE)
        with open(SOURCE_CLEARED_TOMBSTONE, "w", encoding="utf-8") as f:
            f.write("cleared\n")
        return True
    except OSError:
        return False
