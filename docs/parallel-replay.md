# How much latency can we remove without changing a pose?

The [original Room 1 study](room1.md) found that late decisions were already late when the decisive frame left the queue. I measured a serial baseline again alongside a parallel version on the same three flights. Both variants process every frame in order. There is no frame skipping, change to the thresholds or use of later frames to decide an earlier pose.

## Where time went

A serial, unpaced cProfile run on V1_02_medium covered 227 query frames plus map preparation. Of 14.52 s total, OpenCV PnP RANSAC took 4.29 s, ORB extraction 4.01 s, the native match wrapper 2.42 s and image reads 2.00 s of self time. These are profiling observations, separate from the paced measurements.

The optional [worker pool](../run_relocalization.py) decodes the two images concurrently. The left and right cameras have independent ORB detectors. For each region, the [relocalizer](../relocalizer.py) dispatches independent descriptor matches, then runs geometry checks on the top four candidates concurrently. The caller owns the cache and consumes results in shortlist order. This preserves the original tie break. Only the caller updates the tracking state and confirmation counter. OpenCV internal parallelism stays at one thread to avoid nested worker pools.

## Paired results

![Four workers reduce processing and queue latency while increasing process CPU time](../results/room1/workers.png)

On the first pass, four workers reduced p95 service time from **62.42 to 46.93 ms**. Counting time in the queue, p95 fell from **326.96 to 47.10 ms**. The speedup used more CPU. Median process CPU time rose from 46.06 to 71.76 ms per frame. The default stays serial so users can choose their CPU budget.

| Pass | Workers | Service p95 | Ready p95 | Ready after 50 ms | Correct by 5 s |
|---|---:|---:|---:|---:|---:|
| First | 1 | 62.42 ms | 326.96 ms | 468/873 | 11/15 |
| First | 4 | 46.93 ms | 47.10 ms | 21/873 | 11/15 |
| Reverse | 4 | 46.77 ms | 46.95 ms | 22/873 | 11/15 |
| Reverse | 1 | 62.25 ms | 318.76 ms | 463/873 | 11/15 |

[Per-flight measurements and trace digests](../results/room1/workers.json)

The measurements use the same 15 fixed-map queries and 873 processed frames per pass. Every run produced 11 correct first poses, four timeouts and zero false first poses. All four passes returned the same frame-by-frame JSON traces, including the poses, candidate scores and confirmation streaks. A repeat is a timing measurement on the same inputs. A separate four-worker run on the nine held-out synthetic incidents also matched all 450 frames of the original native replay byte for byte.

Service time runs from processing start to completion, including image reads. Ready time also includes waiting for earlier frames. Process CPU time sums work across threads. All percentiles pool individual frames across the three flights. The 50 ms threshold is the 20 Hz frame period. Some frames still miss it.

The i7-13700H was shared with other processes. Runs were sequential, with each flight tested in both orders. Both worker counts should be compared within this experiment. Host load differed from the original study. A 5 s result on these logs does not establish a drone's real-time performance.

## Reproduce

Prepare the [three Room 1 inputs](room1.md#reproduce). Keep the same `study` directory with the three V1_0* folders created by the Room 1 builder. Run the following from the repository root.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
./build-native-matcher.sh
out=$(mktemp -d)
for pass in first second; do
    order="1 4"
    if [ "$pass" = second ]; then order="4 1"; fi
    for seq in V1_01_easy V1_02_medium V1_03_difficult; do
        name=${seq##*_}
        for n in $order; do
            python3 run_relocalization.py "$study/$seq" "$out/$name-$pass-$n" \
                --split held_out --realtime --matcher native --workers "$n"
        done
    done
done
python3 compare_workers.py "$study" "$out" > "$out/comparison.json"
```

The [comparison tool](../compare_workers.py) validates timestamps, manifest and map hashes, configuration, outcomes and per-incident trace hashes before reporting any speed comparison. The [regression test](../tests/test_workers.py) exercises tied candidates, missing features, duplicate descriptors, caching on and off, and three-frame confirmation.

Run `python3 plot_workers.py` with Matplotlib installed to redraw the chart from the checked-in comparison.
