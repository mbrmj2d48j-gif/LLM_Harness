"""Focused regression tests for the harness's highest-risk core behavior."""
import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import multi_file_mode as project
import sim_memory
import paths
from storage import atomic_write


class HarnessCoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()

    def tearDown(self):
        self.temp.cleanup()

    def test_project_paths_reject_escape(self):
        with self.assertRaises(ValueError):
            project._safe_path(self.root, "../outside.txt")

    def test_legacy_multi_file_jsons_migrate_without_overwrite(self):
        data_dir = self.root / "multi_file_memory"
        data_dir.mkdir()
        legacy = self.root / "multi_file_state.json"
        legacy.write_text("legacy", encoding="utf-8")
        existing = data_dir / "multi_file_state.json"
        existing.write_text("current", encoding="utf-8")
        archive = self.root / "multi_file_state_archive_old.json"
        archive.write_text("archive", encoding="utf-8")
        with patch.object(paths, "BASE_DIR", str(self.root)), \
             patch.object(paths, "MULTI_FILE_DATA_DIR", str(data_dir)):
            paths._migrate_multi_file_jsons()
        self.assertFalse(legacy.exists())
        self.assertEqual(existing.read_text(encoding="utf-8"), "current")
        self.assertEqual(
            (data_dir / "multi_file_state_migrated_1.json").read_text(encoding="utf-8"),
            "legacy")
        self.assertEqual(
            (data_dir / "multi_file_state_archive_old.json").read_text(encoding="utf-8"),
            "archive")

    def test_replace_preserves_existing_newline_style(self):
        path = self.root / "mixed.txt"
        path.write_bytes(b"first\r\nold\r\nlast\n")
        result = project._execute_tool(
            "replace_in_file",
            {"path": "mixed.txt", "old_text": "old", "new_text": "new"},
            self.root,
        )
        self.assertIn("Updated", result)
        self.assertEqual(path.read_bytes(), b"first\r\nnew\r\nlast\n")

    def test_batch_edit_rolls_back_entire_file_on_invalid_edit(self):
        path = self.root / "batch.txt"
        path.write_text("alpha\nbeta", encoding="utf-8")
        result = project._execute_tool(
            "batch_edit_files",
            {"edits": [
                {"path": "batch.txt", "old_text": "alpha", "new_text": "A"},
                {"path": "batch.txt", "old_text": "", "new_text": "INVALID"},
                {"path": "batch.txt", "old_text": "beta", "new_text": "B"},
            ]},
            self.root,
        )
        self.assertIn("ROLLED BACK edit 0", result)
        self.assertIn("FAILED edit 1", result)
        self.assertIn("SKIPPED edit 2", result)
        self.assertEqual(path.read_text(encoding="utf-8"), "alpha\nbeta")

    def test_streamed_tool_arguments_are_reconstructed(self):
        accumulator = []
        project._merge_streamed_tool_calls(accumulator, [{
            "index": 0,
            "function": {"name": "write_file", "arguments": '{"path":"a.js",'},
        }])
        project._merge_streamed_tool_calls(accumulator, [{
            "index": 0,
            "function": {"arguments": '"content":"ok"}'},
        }])
        calls = project._materialize_tool_calls(accumulator)
        self.assertEqual(calls[0]["function"]["arguments"],
                         {"path": "a.js", "content": "ok"})

    def test_atomic_write_handles_concurrent_writers(self):
        path = self.root / "atomic.txt"
        payloads = [f"{index}:" + (str(index) * 10000) for index in range(8)]
        errors = []
        def write(payload):
            try:
                atomic_write(path, payload)
            except Exception as exc:
                errors.append(exc)
        threads = [threading.Thread(target=write, args=(payload,))
                   for payload in payloads]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertIn(path.read_text(encoding="utf-8"), payloads)
        self.assertEqual(list(self.root.glob(".atomic.txt.*.tmp")), [])

    def test_sim_retrospective_parser_accepts_fenced_json(self):
        result = sim_memory.parse_retrospective(
            '```json\n{"outcome":"ok","lessons":["test"],"confidence":"high"}\n```'
        )
        self.assertEqual(result["outcome"], "ok")
        self.assertEqual(result["lessons"], ["test"])

    def test_sim_summary_ignores_malformed_diary_entries(self):
        diary = self.root / "diary.jsonl"
        summary = self.root / "summary.txt"
        diary.write_text(
            json.dumps({"rating": "broken", "lessons": ["bad lesson"]}) + "\n"
            + json.dumps({"rating": 4, "lessons": ["keep this lesson"]}) + "\n",
            encoding="utf-8",
        )
        with patch.object(sim_memory, "SIM_DIARY_FILE", str(diary)), \
             patch.object(sim_memory, "SIM_SUMMARY_FILE", str(summary)):
            sim_memory.refresh_sim_summary()
        content = summary.read_text(encoding="utf-8")
        self.assertIn("Rated generations: 1", content)
        self.assertIn("keep this lesson", content)
        self.assertNotIn("bad lesson", content)

    def test_sim_concurrent_entry_updates_are_not_lost(self):
        diary = self.root / "diary.jsonl"
        with patch.object(sim_memory, "SIM_DIARY_FILE", str(diary)):
            for index in range(12):
                sim_memory.append_sim_entry({
                    "entry_id": str(index), "rating": 4, "lessons": []
                })
            threads = [threading.Thread(
                target=sim_memory.update_sim_entry,
                args=(str(index), {"outcome": "saved"}),
            ) for index in range(12)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            entries = sim_memory.load_sim_entries()
        self.assertEqual(len(entries), 12)
        self.assertTrue(all(entry.get("outcome") == "saved" for entry in entries))

    def test_python_runner_timeout(self):
        result = project._execute_tool(
            "run_python",
            {"code": "import time; time.sleep(3)", "timeout_seconds": 1},
            self.root,
        )
        self.assertIn("TIMEOUT after 1s", result)

    def test_python_runner_cancellation(self):
        cancel = threading.Event()
        cancel.set()
        result = project._execute_tool(
            "run_python", {"code": "print('should not run')"},
            self.root, cancel_event=cancel,
        )
        self.assertIn("CANCELLED", result)

    def test_python_runner_can_be_cancelled_while_running(self):
        cancel = threading.Event()
        timer = threading.Timer(0.25, cancel.set)
        timer.start()
        try:
            started = time.monotonic()
            result = project._execute_tool(
                "run_python",
                {"code": "import time; time.sleep(10)"},
                self.root, cancel_event=cancel,
            )
            elapsed = time.monotonic() - started
        finally:
            timer.cancel()
        self.assertIn("CANCELLED", result)
        self.assertLess(elapsed, 2.0)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_javascript_runner_executes_inline_code(self):
        result = project._execute_tool(
            "run_javascript", {"code": "console.log(6 * 7)"}, self.root
        )
        self.assertIn("EXIT CODE: 0", result)
        self.assertIn("42", result)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_javascript_runner_passes_script_arguments(self):
        (self.root / "args.js").write_text(
            "console.log(process.argv.slice(2).join(','))", encoding="utf-8"
        )
        result = project._execute_tool(
            "run_javascript",
            {"path": "args.js", "args": ["left", "right"]},
            self.root,
        )
        self.assertIn("EXIT CODE: 0", result)
        self.assertIn("left,right", result)


if __name__ == "__main__":
    unittest.main()
