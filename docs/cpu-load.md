# Does the four-worker replay hold up under CPU contention?

In this test, four workers preserved every pose and reduced processing latency in every paired comparison. With four extra CPU-bound processes competing for the same four logical CPUs, **226 of 227 frames missed the 50 ms ready deadline on both four-worker passes**. The slowest correct pose missed the five-second deadline. This is a limit of the replay on this host.

## Controlled inputs

I used the five [V1_02_medium queries](room1.md) and the native matcher. The replay and competing processes shared logical CPUs 2, 4, 6 and 8 on an i7-13700H. Each CPU belongs to a different physical core on this machine. No other tasks were pinned or suspended. Each competing process repeatedly hashes a 64 KiB buffer. The number of competing processes is the experimental variable. It does not specify a percentage of total machine utilization.

Each configuration ran twice, the second time in reverse order. No frames were dropped. One and four workers used one internal OpenCV thread. I compared the hashes of the full traces with the [earlier three-flight experiment](parallel-replay.md). All 12 passes returned the same decisions and timestamps on all 227 frames. Four queries yielded a correct pose on the sensor timeline, one timed out, and none yielded a false pose.

## Results

Each pair of numbers shows the first and reverse passes. Processing excludes queue delay. Ready time includes it.

| Extra processes | Workers | Processing p95 (ms) | Ready p95 (ms) | Frames ready after 50 ms, out of 227 | Correct by 5 s, out of 5 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 64.79 / 63.60 | 355.07 / 324.83 | 202 / 186 | 4 / 4 |
| 0 | 4 | 59.22 / 41.69 | 70.84 / 41.81 | 54 / 0 | 4 / 4 |
| 2 | 1 | 64.81 / 73.16 | 355.27 / 537.65 | 194 / 217 | 4 / 3 |
| 2 | 4 | 43.32 / 40.04 | 43.41 / 40.21 | 2 / 2 | 4 / 4 |
| 4 | 1 | 135.70 / 142.37 | 2517.26 / 2146.74 | 227 / 226 | 3 / 3 |
| 4 | 4 | 81.45 / 73.75 | 860.15 / 690.82 | 226 / 226 | 3 / 3 |

The two no-added-load runs varied substantially. Four workers missed the frame budget 54 times on the first pass and zero times on the reverse pass. Background activity, CPU frequency and thermal state were not fixed. This small experiment cannot establish that two competing tasks improve performance. It also does not characterize a flight computer.

**Deployment implication.** A pose can be geometrically correct but too late to use. Measure end-to-end age on the target computer before relying on a 20 Hz budget. The replay still queues every stereo pair. Changing that policy would require testing the confirmation rule again.

[All measurements, configuration and reference digests](../results/room1/load-sweep.json) · [Runner](../load_sweep.py) · [Regression checks](../tests/test_load_sweep.py)

## Reproduce on Linux

Build the [Room 1 inputs](room1.md#reproduce) and native matcher first. Choose four allowed logical CPUs on separate cores with `lscpu -e=CPU,CORE`. Use a development host with spare capacity. This experiment deliberately creates contention.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
parent=$(mktemp -d)
python3 load_sweep.py "$study/V1_02_medium" "$parent/sweep" --cpus 2 4 6 8
```

The runner checks that each competitor stays alive through replay and terminates its own child processes after every pass. Results are written to `sweep.json` alongside each pass's timing and pose traces.
