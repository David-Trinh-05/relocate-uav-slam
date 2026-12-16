from collections import Counter
import csv
import json
from pathlib import Path
import unittest

from audit_euroc import geometry_bucket
from build_euroc_replay import OBSERVATION_FRAMES, SEQUENCES, schedule, stereo_timeline


class EuRoCProtocolTest(unittest.TestCase):
    def timeline(self, index):
        start = list(SEQUENCES)[index]
        _, count, last = SEQUENCES[start]
        return [start + i * 50_000_000 for i in range(count - 1)] + [last]

    def test_room1_windows_are_disjoint_and_have_full_horizon(self):
        for index in range(3):
            timestamps = self.timeline(index)
            name, version, mapping, outages = schedule(timestamps, "room1")
            self.assertIn(name, version)
            self.assertEqual(len(set(mapping)), 96)
            self.assertEqual(len(outages), 5)
            previous = max(mapping)
            for start, mask in outages:
                self.assertGreater(start, previous)
                previous = start + mask + OBSERVATION_FRAMES
                self.assertLess(previous, len(timestamps))

    def test_legacy_protocol_stays_easy_only(self):
        _, version, mapping, outages = schedule(self.timeline(0), "legacy")
        self.assertEqual(version, "euroc-vicon-room-1-v1")
        self.assertEqual((mapping[0], mapping[-1]), (60, 1485))
        self.assertEqual([start for start, _ in outages], list(range(1630, 2720, 180)))
        with self.assertRaises(ValueError):
            schedule(self.timeline(1), "legacy")

    def test_only_the_known_trailing_right_exposure_is_ignored(self):
        left = self.timeline(1)
        right = left + [1403715609412143104]
        self.assertEqual(stereo_timeline(left, right), left)
        for broken in (right[1:], right[:800] + right[801:], left + [left[-1] + 1]):
            with self.assertRaises(ValueError):
                stereo_timeline(left, broken)
        with self.assertRaises(ValueError):
            schedule(left[:-1], "room1")

    def test_geometry_categories_include_boundaries(self):
        passing = dict(inliers=30, stereo_inliers=10, coverage_cells=4)
        self.assertEqual(geometry_bucket(None), "no_candidate")
        self.assertEqual(geometry_bucket(passing), "ready")
        for field, limit in passing.items():
            self.assertEqual(geometry_bucket(passing | {field: limit - 1}), field)
        self.assertEqual(geometry_bucket(passing | dict(inliers=29, coverage_cells=3)), "multiple")


class RecordedDataTest(unittest.TestCase):
    def test_last_frame_timing_accounts_for_wall_time(self):
        room = Path(__file__).resolve().parents[1] / "results/room1"
        for run, expected_late in (("primary", 5), ("repeat", 4)):
            late = 0
            for label in ("easy", "medium", "difficult"):
                report = json.loads((room / f"{label}-{run}.json").read_text())
                for case in report["cases"]:
                    due = case["last_frame_scheduled_ms"]
                    wait = case["last_frame_queue_ms"]
                    service = case["last_frame_service_ms"]
                    wall = case["wall_until_decision_ms"]
                    self.assertGreaterEqual(min(due, wait, service), 0)
                    self.assertAlmostEqual(due + wait + service, wall, delta=0.00021)
                    if case["outcome"] == "correct":
                        self.assertAlmostEqual(due, case["recovery_ms"], delta=0.001)
                        if wall > 5000:
                            late += 1
                            self.assertGreater(due + wait, 5000)
            self.assertEqual(late, expected_late)

    def test_published_audits_match_timed_runs(self):
        results = Path(__file__).resolve().parents[1] / "results"
        room = results / "room1"
        for label in ["legacy", "easy", "medium", "difficult"]:
            reports = ([results / "euroc-v1-01-replay.json", results / "euroc-v1-01-repeat.json"]
                       if label == "legacy" else [room / f"{label}-{run}.json" for run in ("primary", "repeat")])
            with (room / f"{label}.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 7 if label == "legacy" else 5)
            first, second = [json.loads(path.read_text()) for path in reports]
            for field in ("map_sha256", "manifest_sha256", "runtime", "outcomes"):
                self.assertEqual(first[field], second[field])
            for report in (first, second):
                self.assertEqual(report["outcomes"], dict(Counter(c["outcome"] for c in report["cases"])))
                self.assertEqual(report["timing"]["processed_frames"], sum(int(r["frames"]) for r in rows))
            for row, case, repeat in zip(rows, first["cases"], second["cases"], strict=True):
                self.assertEqual(row["incident"], case["incident_id"])
                self.assertEqual(row["outcome"], case["outcome"])
                for key in ("incident_id", "outcome", "publication_frame", "position_error_m", "rotation_error_deg"):
                    self.assertEqual(case.get(key), repeat.get(key))
                counted = sum(int(row[k]) for k in ("no_candidate", "multiple_gates", "left_only",
                                                     "stereo_only", "coverage_only", "geometry_ready"))
                self.assertEqual(counted, int(row["frames"]))
                self.assertEqual(counted, case["frames"])
                self.assertEqual(counted, case.get("publication_frame", OBSERVATION_FRAMES) + 1)
                self.assertEqual(int(row["longest_streak"]) == 3, row["outcome"] != "timeout")


if __name__ == "__main__":
    unittest.main()
