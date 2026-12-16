"""Check that replay scheduling preserves every decision before comparing timing."""
import argparse
from collections import Counter
import json
from pathlib import Path

from benchmark import sha256
from compare_relocalization import require
from profile_replay import percentiles, timing_rows
from summarize_1x import summarize


def compare(study, runs):
    output = {"inputs": {}, "passes": []}
    for repeat, order in (("first", (1, 4)), ("second", (4, 1))):
        for workers in order:
            samples, cases, flights = [], [], {}
            for index, name in enumerate(("easy", "medium", "difficult"), 1):
                folder = runs / f"{name}-{repeat}-{workers}"
                report = summarize((study / f"V1_0{index}_{name}").resolve(), folder)
                runtime = report["runtime"].copy()
                require(runtime.pop("workers") == workers, f"worker count mismatch in {folder}")
                require(runtime["matcher"] == "native" and runtime["opencv_threads"] == 1,
                        f"unexpected backend in {folder}")
                summary = json.loads((folder / "summary.json").read_text())
                digests = {case["incident_id"]: sha256(folder / (case["incident_id"] + ".jsonl"))
                           for case in summary["cases"]}
                require(len(digests) == 5 and summary["split"] == "held_out", f"incomplete flight in {folder}")
                inputs = {key: value for key, value in summary.items() if key != "runtime"}
                inputs.update(runtime=runtime, trace_sha256=digests)
                require(inputs == output["inputs"].setdefault(name, inputs), f"replay differs in {folder}")
                cases.extend(report["cases"])
                flights[name] = report["timing"]
                for rows in timing_rows(folder).values():
                    samples.extend(rows)
            service = [r["finished_ns"] - r["started_ns"] for r in samples]
            ready = [r["finished_ns"] - r["scheduled_ns"] for r in samples]
            cpu = [r["cpu_ns"] for r in samples]
            output["passes"].append(dict(
                repeat=repeat, workers=workers, flights=flights, frames=len(samples),
                outcomes=dict(Counter(c["outcome"] for c in cases)),
                correct_by_5s=sum(c["outcome"] == "correct" and c["wall_until_decision_ms"] <= 5000
                                  for c in cases),
                service=percentiles(service), ready=percentiles(ready), cpu=percentiles(cpu),
                service_over_50ms=sum(s > 50_000_000 for s in service),
                ready_over_50ms=sum(t > 50_000_000 for t in ready),
            ))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="parent of the three V1_0* Room 1 replay inputs")
    parser.add_argument("runs", type=Path, help="parent of the 12 paced output directories")
    args = parser.parse_args()
    print(json.dumps(compare(args.study, args.runs), indent=2, allow_nan=False))
