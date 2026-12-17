# Can one EuRoC flight supply the map for another?

Reusing the first 96 map frames of a different flight reduced correct first poses from **8/10 to 3/10**. Spreading the same number of reference frames over more of that flight recovered three additional windows, but also produced one false first pose. I kept the original confirmation rule and left the wider map as an experiment.

![All ten query windows across five map and image conditions. Cells show first-pose errors and timeouts.](../results/transfer/transfer.png)

## Design

I reused the [Room 1 schedule](room1.md) on V1_02_medium and V1_03_difficult. The five start frames per flight are 900, 1050, 1200, 1350 and 1500. The observation interval covers 101 stereo pairs over five seconds after masking. A correct first pose must be within **30 cm and 10°** at its publication timestamp. The tracker receives rectified stereo and angular rates. Reference poses place the fixed-map keyframes, while query ground truth is reserved for scoring and diagnostics. Scoring assumes the supplied Room 1 world frames agree. No alignment to the target trajectory was fitted. Reference-frame errors can affect classifications near the thresholds.

1. The control uses frames 60–820 every eight frames of the query flight, disjoint from its queries.
2. Transfer substitutes those same frame numbers from V1_01_easy. I checked stereo calibration equality and kept both query timelines.
3. With the transfer map fixed, I separately halved query intensity and applied a horizontal nine-pixel box filter to both eyes. These are synthetic stress tests. The filter only approximates directional blur.
4. After seeing the first results, I changed the source sample to frames 60–2815 every 29 frames. This changes views, landmark distribution and region assignments together. It is an exploratory test on the same ten windows.

## Results

Each linked report contains per-query error, queue timing, SHA-256 digests, host versions and a gate audit. Rows reuse the same ten queries. Counts are paired observations.

| Map and queries | Correct | False | Timeout | Processing p95, medium / difficult (ms) |
|---|---:|---:|---:|---:|
| Same flight | 8 | 0 | 2 | [66.84](../results/transfer/medium-same.json) / [77.41](../results/transfer/difficult-same.json) |
| Easy prefix | 3 | 0 | 7 | [53.30](../results/transfer/medium-transfer.json) / [60.68](../results/transfer/difficult-transfer.json) |
| Easy prefix, dimmed | 4 | 0 | 6 | [43.37](../results/transfer/medium-dim.json) / [52.80](../results/transfer/difficult-dim.json) |
| Easy prefix, blurred | 1 | 1 | 8 | [62.04](../results/transfer/medium-blur.json) / [50.65](../results/transfer/difficult-blur.json) |
| Easy wider span | 6 | 1 | 3 | [74.41](../results/transfer/medium-spread.json) / [73.08](../results/transfer/difficult-spread.json) |

Every correct pose in this pass was also ready within five seconds of wall time. The wider map missed the 50 ms capture-to-ready budget on 73/109 medium frames and 172/342 difficult frames. The prefix missed it on 32/351 and 124/505. The algorithm stops at publication, so the frame populations differ. These are shared-host measurements with four workers, one OpenCV thread and a native matcher. A shorter runtime can reflect lack of matches.

**Repeatability.** The [repeat reports](../results/transfer/repeat) match all ten manifest hashes and all 50 per-query trace hashes, covering 3,423 processed frames per pass. An interrupted repeat was resumed at the condition level. Only complete reports enter this comparison. Wall timings differ.

## What failed?

- **Missing evidence.** On difficult with the easy prefix, queries 900 and 1350 returned no candidate in any of 101 frames each. Relaxing the confirmation rule alone would have no effect there.
- **Unreliable evidence.** On difficult 1200, only three leading candidates cleared the geometry gates. None met the reference pose tolerance in hindsight. The longest confirmation streak was two. The wider map published after 1.20 s with **36.96 cm** error and **5.34°** angular error.
- **Sensitivity to appearance.** Medium 900 published at the same frame 37 with and without blur. Error increased from 17.27 to **39.17 cm**. In the blurred frame, keyframe 724 had 45 inliers, 34 stereo inliers and four occupied grid cells. Three consecutive wins still admitted an inaccurate pose. This does not establish a wrong-room match.
- **Next test.** Compare a spatially distributed map with temporal sampling on new queries. Predeclare the false-publication limit and inspect agreement between geometrically independent keyframes before changing any gate. The single extra correct dimmed query is insufficient evidence for an exposure policy.

## Reproduce

Follow the [data and dependency instructions](room1.md#reproduce) and build the native matcher. Use fresh output directories. Map construction, image transforms and checksum verification occur outside the timed tracker.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=runs/room1-study
python3 build_euroc_replay.py data/V1_01_easy "$study/easy" --protocol room1
python3 build_euroc_replay.py data/V1_02_medium "$study/medium" --protocol room1
python3 build_euroc_replay.py data/V1_03_difficult "$study/difficult" --protocol room1
python3 cross_flight.py "$study" runs/transfer
python3 cross_flight.py "$study" runs/spread --spread data/V1_01_easy
python3 -m unittest discover -s tests
python3 plot_transfer.py
```

The plot reads the checked-in JSON reports and requires Matplotlib. Input and output images stay local. The [runner](../cross_flight.py) uses temporary copies to protect the original datasets.
