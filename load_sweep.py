"""Compare paced replay with bounded CPU contention on four Linux logical CPUs."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmark import sha256
from compare_relocalization import require
from summarize_1x import summarize
from profile_replay import timing_rows

HERE = Path(__file__).resolve().parent


@contextmanager
def competing_tasks(count):
    """Limit added work to our affinity mask and stop children even on replay failure."""
    children = []
    try:
        for _ in range(count):
            children.append(subprocess.Popen([sys.executable, "-c",
                "import hashlib,time; end=time.monotonic()+120; buf=bytes(65536)\n"
                "while time.monotonic()<end: hashlib.sha256(buf).digest()"]))
        if count:
            time.sleep(0.5)
        yield
        require(all(p.poll() is None for p in children), "a CPU task ended during replay")
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
            p.wait()


def schedule():
    conditions = [(load, workers) for load in (0, 2, 4) for workers in (1, 4)]
    return conditions + conditions[::-1]


def measure(root, output):
    output.mkdir(parents=True, exist_ok=False)
    reference = None
    result = dict(cpus=sorted(os.sched_getaffinity(0)), passes=[])
    for index, (count, workers) in enumerate(schedule()):
        folder = output / f"pass-{index:02}"
        with competing_tasks(count):
            subprocess.run([sys.executable, str(HERE / "run_relocalization.py"), str(root), str(folder),
                            "--split", "held_out", "--realtime", "--matcher", "native", "--workers", str(workers)],
                           check=True, timeout=110)
        report = summarize(root, folder)
        summary = json.loads((folder / "summary.json").read_text())
        runtime = summary.pop("runtime")
        require(runtime.pop("workers") == workers, "unexpected worker count")
        traces = {c["incident_id"]: sha256(folder / (c["incident_id"] + ".jsonl")) for c in report["cases"]}
        signature = dict(summary=summary, runtime=runtime, trace_sha256=traces)
        if reference is None:
            reference = signature
            result.update(reference=reference, host=report["host"])
        require(reference == signature, f"trace or decision changed in {folder}")
        rows = timing_rows(folder)
        on_time = sum(c["outcome"] == "correct" and rows[c["incident_id"]][-1]["finished_ns"] <= 5_000_000_000
                      for c in report["cases"])
        row = dict(index=index, tasks=count, workers=workers, correct_by_5s=on_time, **report["timing"])
        print(index, count, workers, row["service_wall"], row["ready_after_frame_period"], on_time, flush=True)
        result["passes"].append(row)
        (output / "sweep.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpus", type=int, required=True, nargs=4, help="four distinct allowed logical CPU IDs")
    args = parser.parse_args()
    cpus = set(args.cpus)
    if len(cpus) != 4 or not cpus.issubset(os.sched_getaffinity(0)):
        parser.error("choose four distinct allowed CPU IDs")
    os.sched_setaffinity(0, cpus)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    measure(args.benchmark.resolve(), args.output.resolve())
