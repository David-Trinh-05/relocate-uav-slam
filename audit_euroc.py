"""Audit candidate geometry across the full observation window of recorded replays."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

from benchmark import sha256
from compare_relocalization import require
from profile_replay import read_trace
from run_relocalization import read_rows, score


def geometry_bucket(candidate):
    """Disjoint failure categories for the highest-scoring candidate in each frame."""
    if candidate is None:
        return "no_candidate"
    missing = [field for field, limit in (("inliers", 30), ("stereo_inliers", 10), ("coverage_cells", 4))
               if candidate[field] < limit]
    if len(missing) > 1:
        return "multiple"
    return missing[0] if missing else "ready"


def audit(root, run):
    manifest = json.loads((root / "manifest.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    require(sha256(root / "manifest.json") == summary["manifest_sha256"] and
            manifest["map"]["sha256"] == summary["map_sha256"], "replay hashes differ")
    incidents = manifest["incidents"]
    require([i["incident_id"] for i in incidents] == [c["incident_id"] for c in summary["cases"]],
            "expected a complete replay in manifest order")
    for incident, case in zip(incidents, summary["cases"], strict=True):
        name = incident["incident_id"]
        trace = read_trace(run, name)
        times = [int(f["timestamp_ns"]) for f in read_rows(root, incident["frames"]) if f["masked"] == "0"]
        last = case.get("publication_frame", len(times) - 1)
        require(len(trace) == last + 1 and [f["timestamp_ns"] for f in trace] == times[:last + 1],
                f"incomplete observation window in {name}")
        require(all(f["published_region"] is None for f in trace[:-1]), f"early publication in {name}")
        published = trace[-1] if trace[-1]["published_region"] is not None else None
        require(score(root, incident, published) == case, f"first-pose scoring mismatch in {name}")
        counts = Counter()
        for frame in trace:
            options = [(k, c) for k, c in frame["candidates"].items() if c is not None]
            region, best = max(options, key=lambda pair: pair[1]["score"], default=(None, None))
            bucket = geometry_bucket(best)
            require((bucket == "ready") == (frame["reason"] != "insufficient_geometry"),
                    f"geometry gate mismatch in {name}")
            counts[bucket] += 1
            if published is None and best:
                # Post-hoc only. These candidates were never sent to the tracker.
                diagnostic = score(root, incident, frame | {"published_region": region})
                if diagnostic["outcome"] == "correct":
                    counts["inside"] += 1
                    counts["inside_" + bucket] += 1
        yield dict(incident=name, outcome=case["outcome"], frames=len(trace),
                   no_candidate=counts["no_candidate"], multiple_gates=counts["multiple"],
                   left_only=counts["inliers"], stereo_only=counts["stereo_inliers"],
                   coverage_only=counts["coverage_cells"], geometry_ready=counts["ready"],
                   longest_streak=max(row["confirmation_streak"] for row in trace),
                   timeout_top_in_tolerance=counts["inside"] if published is None else "",
                   timeout_ready_in_tolerance=counts["inside_ready"] if published is None else "",
                   timeout_coverage_only_in_tolerance=counts["inside_coverage_cells"] if published is None else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    records = list(audit(args.benchmark.resolve(), args.run))
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
