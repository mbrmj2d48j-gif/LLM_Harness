"""Central project-root paths for all persistent harness data files.

Every data file lives beside this module (the project folder) so the GUI,
console and worker threads all agree on one location.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Settings shared by every entry point.
SETTINGS_FILE = os.path.join(BASE_DIR, "bench_settings.json")

# Legacy single-file source memory (cleared when multi-file mode starts).
SOURCE_CONTEXT_FILE = os.path.join(BASE_DIR, "bench_source_context.txt")
SOURCE_CLEARED_TOMBSTONE = os.path.join(BASE_DIR, ".source_context_cleared")

# Engineering SIM (ratings, retrospectives, diary, summary).
SIM_DIARY_FILE = os.path.join(BASE_DIR, "sim_diary.jsonl")
SIM_SUMMARY_FILE = os.path.join(BASE_DIR, "sim_summary.txt")
SIM_ERROR_FILE = os.path.join(BASE_DIR, "sim_error.txt")

# Multi-file project mode state and compact summary.
MULTI_FILE_STATE_FILE = os.path.join(BASE_DIR, "multi_file_state.json")
MULTI_FILE_SUMMARY_FILE = os.path.join(BASE_DIR, "multi_file_summary.txt")

# Diagnostics.
CRASH_REPORT_FILE = os.path.join(BASE_DIR, "crash_report.txt")
