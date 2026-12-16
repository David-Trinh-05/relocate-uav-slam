# ReLocate on three recorded EuRoC flights

**11 correct first poses, 4 timeouts, 0 false poses in 15 query windows.** A second pass returned the same decisions on the same frames. These are five-second **sensor-time** results. Only **6/15** correct poses were available within five seconds of wall time on the first pass and **7/15** on the repeat.

![Fifteen queries from three flights. Six correct and on time, five correct but late, and four timeouts on the first pass.](../results/room1/windows.png)

[Follow-up experiment](parallel-replay.md) · Four workers reduced p95 processing time by about 25% in a new paired test with identical frame traces. Both the serial and parallel runs used a different load environment from this initial study.

## What was held fixed?

The [original seven-query protocol](recorded-replay.md) ends after the two shorter recordings have already stopped. The new protocol uses the same frame indices on each flight. Its map and query periods differ from the original, so the two sets of results are reported separately.

- Each flight supplies its own fixed map. Frames 60 through 820 at stride 8 provide 96 keyframes. Reference poses come from EuRoC and depths from stereo disparity. Query images are disjoint from the map frames.
- Each query starts at frame 900, 1050, 1200, 1350 or 1500. The stereo masks last 10, 20, 40, 10 and 20 frames respectively. The detector starts fresh at the first visible pair. An episode tests relocalization from an unknown pose, with no prior tracker state to lose.
- The metric scores the first published camera pose within the next 100 frame intervals, inclusive of both endpoints. It must be within 0.30 m and 10° of the reference. Query ground truth is used only for scoring and post-run diagnostics.
- The matcher, candidate ranking, pose gates and three-frame confirmation rule are unchanged. Each region searches a shortlist of six keyframes during indexed retrieval. All runs used one OpenCV worker and the native C++ matcher.

## Results and timing

| Flight | Correct | False | Timeout | Correct by wall deadline, first / repeat | Processing p95 in ms, first / repeat |
|---|---:|---:|---:|---:|---:|
| [V1_01_easy](../results/room1/easy-primary.json) · [repeat](../results/room1/easy-repeat.json) | 3 | 0 | 2 | 1 / 1 | 172.83 / 121.85 |
| [V1_02_medium](../results/room1/medium-primary.json) · [repeat](../results/room1/medium-repeat.json) | 4 | 0 | 1 | 3 / 3 | 201.24 / 74.46 |
| [V1_03_difficult](../results/room1/difficult-primary.json) · [repeat](../results/room1/difficult-repeat.json) | 4 | 0 | 1 | 2 / 3 | 202.97 / 134.02 |

The 11 correct first poses had a median position error of **7.03 cm** and a median angular error of **1.13°**. Median and p95 recovery times were **1.10 s and 4.75 s** on the sensor clock. Wall times to those same poses were **3.56 s and 12.66 s** on the first pass, then **1.26 s and 8.92 s** on the repeat.

The replay schedules pairs at their recorded timestamps and processes queued pairs in order. Timing starts with the first visible pair and excludes map loading. A decision on a valid sensor frame can arrive late. Both passes ran on a shared i7-13700H with other workloads active. CPU load was uncontrolled. These runs do not establish sustained 20 Hz operation.

### Where did the five seconds go?

For every late correct result (five on the first pass and four on the repeat), the decisive frame was still waiting in the queue at the five-second deadline. The JSON reports split the time to a decision into the frame’s scheduled arrival, its wait in the queue and its own processing time.

| Medium · query 1200 | Scheduled arrival | Queue wait | Processing | Pose available |
|---|---:|---:|---:|---:|
| [First pass](../results/room1/medium-primary.json) | 4.800 s | 8.496 s | 0.179 s | 13.475 s |
| [Repeat](../results/room1/medium-repeat.json) | 4.800 s | 0.347 s | 0.049 s | 5.195 s |

Values are rounded independently. Even instantaneous processing of that last frame would have missed the deadline on both passes. A next test should reduce work on earlier frames and track whether the first pose stays correct. Skipping frames can change the three-frame confirmation sequence.

## Why did the system wait?

The [audit](../audit_euroc.py) classifies the leading candidate on each frame. Publication requires at least 30 left inliers, 10 stereo inliers and coverage of four cells in a 4 × 3 grid. The score must then beat the runner-up by at least 24 points and reach 1.3 times its score for three consecutive frames in the same region.

| Timed-out query | What the trace shows |
|---|---|
| [Easy · 900](../results/room1/easy.csv) | 97 of 101 frames had no candidate. The other four failed at least one geometry gate. |
| [Easy · 1200](../results/room1/easy.csv) | 21 frames produced a candidate. All 21 missed multiple geometry gates. |
| [Medium · 1050](../results/room1/medium.csv) | 11 leaders met the geometry thresholds. None won the score margin. Offline scoring put 10 of these 11 within tolerance. |
| [Difficult · 900](../results/room1/difficult.csv) | All 101 frames lacked a candidate. Changing the confirmation rule alone could not recover this query. |

### Revisiting the original three timeouts

The [legacy audit](../results/room1/legacy.csv) uses the original map and [seven queries](../results/euroc-v1-01-replay.json). No leading candidate passed all geometry gates in any of the 303 timeout frames.

| Query start | Frames with a candidate | Evidence |
|---|---:|---|
| 1630 | 2 / 101 | Both candidates missed all three thresholds. |
| 2530 | 20 / 101 | Seven failed only the left-inlier gate. The highest-scoring candidate had 29 of the required 30. |
| 2710 | 101 / 101 | 98 failed only the coverage gate. The strongest had 139 left inliers, but they occupied only three cells. |

In the query starting at frame 2710, relaxing coverage would admit mixed evidence. Only **55 of the 98** leading candidates rejected solely for coverage met the pose tolerances in hindsight. These are correlated frame-level diagnostics, not predictions of how many poses a changed policy would publish. A useful next experiment is to check whether rival regions agree geometrically at a map boundary, with evaluation on a fresh sequence.

**Scope.** These are 15 episodes from three recordings of one room. Each map uses the same flight as its queries. There is no cross-flight map transfer, live flight test or ORB-SLAM3 comparison in this experiment. The two passes repeat the same inputs and count once.

## Reproduce

Use the ASL-format [EuRoC MAV recordings](https://projects.asl.ethz.ch/datasets/euroc-mav/) with a `mav0/` folder under each sequence. Source archives for the two added flights came from [the Vicon Room 1 mirror](https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/tree/main). The builder drops the one unmatched final cam1 frame of V1_02_medium at 1403715609412143104 ns. Any remaining mismatch stops the build.

| Inner ZIP | SHA-256 |
|---|---|
| V1_01_easy | `a920fe5b5e69a6ad19b32f1cfaf90ac2f59d45dfd1ca18cc9722e07684ba45fa` |
| V1_02_medium | `0cf5d44baf7aac5d6d705dfb6c5abdd097139bc95aa252dc0c00c66d479ebfc2` |
| V1_03_difficult | `3a29beda3c9467dcab08bfa181ed924c3397c2bdb3a780baaef6eb12955d82a4` |

Use the library versions recorded under `host` in the JSON reports for close comparison. From the repository root with Python 3.12 and a C++17 compiler, run

```bash
python3 -m pip install numpy scipy opencv-python-headless PyYAML
./build-native-matcher.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs
study=$(mktemp -d -p runs room1.XXXXXXXX)
for seq in V1_01_easy V1_02_medium V1_03_difficult; do
    python3 build_euroc_replay.py "data/$seq" "$study/$seq" --protocol room1
done
for pass in primary repeat; do
    for seq in V1_01_easy V1_02_medium V1_03_difficult; do
        root="$study/$seq"
        out="$root-$pass"
        python3 run_relocalization.py "$root" "$out" --split held_out --realtime --matcher native
        python3 summarize_1x.py "$root" "$out" > "$out/report.json"
        python3 audit_euroc.py "$root" "$out" > "$out/gates.csv"
    done
done
```

For the original schedule, omit `--protocol room1` on V1_01_easy and run the same audit. To regenerate the figure from the checked-in primary reports, install Matplotlib and run `python3 plot_room1.py`. The automated tests check the schedule, stereo boundaries, audit categories and consistency of both reports with the per-query counts. Raw camera images stay outside the repository.
