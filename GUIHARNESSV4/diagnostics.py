"""Ollama process status and crash report collection."""
from datetime import datetime
import os
import urllib.request

from paths import CRASH_REPORT_FILE
from ollama_client import tags_url


def save_crash(cfg, message, context=""):
    """Append a timestamped crash/report record. Never raises."""
    try:
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        block = (
            f"--- {stamp} ---\n"
            f"Model: {cfg.get('model', '(unknown)')}\n"
            f"Context: {context or '(none)'}\n"
            f"Message: {message}\n\n"
        )
        with open(CRASH_REPORT_FILE, "a", encoding="utf-8") as f:
            f.write(block)
    except Exception:
        pass


def ollama_reachable(timeout=3):
    """Return True if the configured Ollama server answers a health check."""
    try:
        with urllib.request.urlopen(
            tags_url(), timeout=timeout
        ) as response:
            return response.status == 200
    except Exception:
        return False
