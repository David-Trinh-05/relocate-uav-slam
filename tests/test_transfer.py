from collections import Counter
import json
from pathlib import Path
import unittest

import numpy as np

from cross_flight import CONDITIONS, perturb, validate
from build_euroc_replay import ROOM_OUTAGES, ROOM_MAPPING


class Transfer(unittest.TestCase):
    def test_light_and_blur(self):
        image = np.zeros((12, 12), dtype=np.uint8)
        image[6, 6] = 180
        self.assertEqual(perturb(image, "dim")[6, 6], 90)
        blur = perturb(image, "blur")
        self.assertEqual(np.count_nonzero(blur), 9)
        self.assertEqual(blur[6].sum(), 180)
        self.assertEqual(image[6, 6], 180)

    def test_wrong_source_and_calibration(self):
        source = dict(source_sequence="EuRoC MAV V1_01_easy", calibration={}, map={"sha256": "a"},
                      mapping_source_frames=list(ROOM_MAPPING),
                      incidents=[dict(start_frame=i, first_unmasked_ns=n*50000000, mask_start_ns=0)
                                 for i, n in ROOM_OUTAGES])
        query = dict(source, source_sequence="EuRoC MAV V1_02_medium", map={"sha256": "b"})
        validate(source, query)
        for invalid in (source, dict(query, calibration={"x": 3}), dict(query, map=source["map"]),
                        dict(query, incidents=[])):
            with self.assertRaises(ValueError):
                validate(source, invalid)

    def test_published_diagnostics(self):
        root = Path(__file__).resolve().parents[1] / "results/transfer"
        maps = {}
        total = {}
        for name in ("medium", "difficult"):
            queries = set()
            for condition in (*CONDITIONS, "spread"):
                r = json.loads((root / f"{name}-{condition}.json").read_text())
                self.assertEqual(r["condition"], condition)
                repeat = json.loads((root / "repeat" / f"{name}-{condition}.json").read_text())
                for field in ("manifest_sha256", "trace_sha256", "gates", "outcomes", "map_sha256"):
                    self.assertEqual(r[field], repeat[field])
                queries.add(r["input_manifests"][1])
                group = name if condition == "same" else "spread" if condition == "spread" else "prefix"
                self.assertEqual(maps.setdefault(group, r["map_sha256"]), r["map_sha256"])
                self.assertEqual(len(r["cases"]), 5)
                self.assertEqual(sum(c["frames"] for c in r["cases"]), r["timing"]["processed_frames"])
                self.assertEqual(Counter(c["outcome"] for c in r["cases"]), r["outcomes"])
                total.setdefault(condition, Counter()).update(r["outcomes"])
                for case, gate in zip(r["cases"], r["gates"], strict=True):
                    self.assertEqual(gate["incident"], case["incident_id"])
                    self.assertEqual(gate["outcome"], case["outcome"])
                    self.assertEqual(len(r["trace_sha256"][gate["incident"]]), 64)
                    if case["outcome"] == "timeout":
                        self.assertEqual(case["frames"], 101)
                    else:
                        correct = case["position_error_m"] <= .30 and case["rotation_error_deg"] <= 10
                        self.assertEqual(case["outcome"] == "correct", correct)
            self.assertEqual(len(queries), 1)
        self.assertEqual(len(set(maps.values())), 4)
        self.assertEqual(total["transfer"], {"correct": 3, "timeout": 7})
        self.assertEqual(total["spread"], {"correct": 6, "timeout": 3, "false": 1})
