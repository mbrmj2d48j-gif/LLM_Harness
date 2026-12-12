"""Cleanup for the retired single-file source-memory format."""
import os

from paths import SOURCE_CONTEXT_FILE


def clear_source_context():
    """Remove any leftover legacy source file. Returns success."""
    try:
        if os.path.exists(SOURCE_CONTEXT_FILE):
            os.remove(SOURCE_CONTEXT_FILE)
        return True
    except OSError:
        return False
