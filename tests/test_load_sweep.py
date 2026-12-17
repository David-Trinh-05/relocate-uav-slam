import json
from pathlib import Path
import unittest
from unittest.mock import patch

from load_sweep import competing_tasks, schedule


class LoadSweepTest(unittest.TestCase):
    def test_load_stops_on_exception(self):
        with patch("load_sweep.subprocess.Popen") as spawn, patch("load_sweep.time.sleep"):
            worker = spawn.return_value
            worker.poll.return_value = None
            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                with competing_tasks(1):
                    raise RuntimeError("replay failed")
            worker.terminate.assert_called_once()
            worker.wait.assert_called_once()

    def test_reference_and_balanced_sweep(self):
        room = Path(__file__).resolve().parents[1] / "results" / "room1"
        data = json.loads((room / "load-sweep.json").read_text())
        original = json.loads((room / "workers.json").read_text())["inputs"]["medium"]
        reference = data["reference"]
        self.assertEqual(reference["summary"] | {"runtime": reference["runtime"],
                                                "trace_sha256": reference["trace_sha256"]}, original)
        passes = data["passes"]
        self.assertEqual([(r["tasks"], r["workers"]) for r in passes], schedule())
        self.assertEqual(schedule()[:6], schedule()[6:][::-1])
        self.assertEqual(len(set(schedule())), 6)
        for row in passes:
            self.assertEqual(row["processed_frames"], 227)
            self.assertLessEqual(row["correct_by_5s"], 4)
            self.assertLessEqual(row["ready_after_frame_period"], row["processed_frames"])
            self.assertGreaterEqual(row["ready_after_frame_period"], row["service_over_frame_period"])
