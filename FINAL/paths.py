"""Central project-root paths for all persistent harness data files.

Application settings and SIM data live beside this module; multi-file state
and transcript archives are grouped in a dedicated subfolder.
"""
import os
import glob
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Settings shared by every entry point.
SETTINGS_FILE = os.path.join(BASE_DIR, "bench_settings.json")

# Single-file source memory (cleared when multi-file mode starts).
SOURCE_CONTEXT_FILE = os.path.join(BASE_DIR, "bench_source_context.txt")

# Engineering SIM (ratings, retrospectives, diary, summary).
SIM_DIARY_FILE = os.path.join(BASE_DIR, "sim_diary.jsonl")
SIM_SUMMARY_FILE = os.path.join(BASE_DIR, "sim_summary.txt")
SIM_ERROR_FILE = os.path.join(BASE_DIR, "sim_error.txt")

# Multi-file project mode state and timestamped conversation archives.
# Keep these together so the harness root does not accumulate JSON snapshots.
MULTI_FILE_DATA_DIR = os.path.join(BASE_DIR, "multi_file_memory")
os.makedirs(MULTI_FILE_DATA_DIR, exist_ok=True)
MULTI_FILE_STATE_FILE = os.path.join(MULTI_FILE_DATA_DIR, "multi_file_state.json")

def _migrate_multi_file_jsons():
    """Move legacy root-level multi-file state/archive JSONs into their folder.

    Never overwrite an existing destination; preserve both files on collision.
    """
    pattern = os.path.join(BASE_DIR, "multi_file_state*.json")
    for source in glob.glob(pattern):
        destination = os.path.join(MULTI_FILE_DATA_DIR, os.path.basename(source))
        if os.path.abspath(source) == os.path.abspath(destination):
            continue
        if os.path.exists(destination):
            stem, ext = os.path.splitext(os.path.basename(source))
            suffix = 1
            while os.path.exists(destination):
                destination = os.path.join(
                    MULTI_FILE_DATA_DIR, f"{stem}_migrated_{suffix}{ext}")
                suffix += 1
        try:
            shutil.move(source, destination)
        except OSError as exc:
            print(f"[PATHS] Could not move {source} into multi_file_memory: {exc}")

_migrate_multi_file_jsons()
