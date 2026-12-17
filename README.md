# ReLocate

[![Tests](https://github.com/David-Trinh-05/relocate-uav-slam/actions/workflows/ci.yml/badge.svg)](https://github.com/David-Trinh-05/relocate-uav-slam/actions/workflows/ci.yml)

**Multi-hypothesis relocalization for UAV visual–inertial SLAM.** ReLocate estimates a drone's 6-DoF pose in a fixed map after a camera blackout. When stereo images fit several locations, it keeps a pose for each plausible region and waits for enough evidence to confirm one.

**[Cross-flight evaluation](docs/transfer.md)** · With 96 fixed keyframes, spreading the source views over a longer flight increased correct first poses from 3 to 6 in ten EuRoC queries. It also introduced one false pose. [Inspect every query](results/transfer/transfer.png).

## Demo

[![ReLocate waits between corridors A and B, then confirms B when a wall marker enters the right camera, while ORB-SLAM3 stays in the wrong corridor](demo/confirm.gif)](demo/relocate.mp4)

*10 s excerpt (0:40–0:50) of the demo video: ORB-SLAM3 has already published the wrong corridor; ReLocate confirms the right one once the marker appears.*

The 76-second demo shows both methods on the same stereo input. ORB-SLAM3 publishes a pose in the wrong corridor at the first unmasked frame. ReLocate confirms the correct corridor after a distinctive marker enters view. A second clip shows it withholding a pose when the corridors remain visually identical. [Watch the captioned MP4](https://raw.githubusercontent.com/David-Trinh-05/relocate-uav-slam/main/demo/relocate.mp4)

## How it works

1. Retrieve ORB keyframes by map region so nearby views of one location share a hypothesis.
2. Estimate a pose for each region with PnP RANSAC on fixed-map landmarks, then check reprojection in the right camera.
3. Carry each candidate forward with relative gyroscope rotation and update it with the next stereo observation.
4. Publish a pose when the same region leads by a sufficient margin and meets the geometry thresholds for three consecutive frames. Withhold a pose when the evidence stays ambiguous.

## Benchmark results

The benchmark has 18 synthetic stereo–inertial outages across two corridors 6 m apart. Development and held-out splits each contain nine independent simulated trajectories. The cases include immediate, delayed, and absent visual cues. Both methods use the same 42-keyframe reference snapshot. The baseline calls the upstream ORB-SLAM3 relocalization routine on a frozen Atlas.

| Method on 9 held-out outages | Correct first pose | False first pose | No pose within 5 s |
| --- | ---: | ---: | ---: |
| ORB-SLAM3 native relocalization | 6 | 3 | 0 |
| ReLocate, two hypotheses | 6 | 0 | 3 |

ReLocate recovered correctly in two of the baseline's three false-pose cases and withheld a pose in the third. All three baseline errors were about 6 m even though the correct region was in the candidate list. [Paired outcomes and candidate traces](docs/week6.md)

With the same three-frame confirmation rule, keeping two poses reduced keyframe comparisons by **53.1%** versus keeping one, with identical outcomes and publication timestamps. [Controlled comparison](docs/week5.md)

The native Hamming matcher and per-frame match cache brought 1× replay processing from **139.64 to 22.91 ms/frame p95** on the tested i7-13700H. All 450 synthetic pose traces and publication decisions matched the original implementation.

### Recorded data · EuRoC Vicon Room 1

ReLocate returned **11 correct first poses, 4 timeouts and 0 false poses** in 15 windows from three recorded flights. The repeat produced the same decisions. Under load, only **6 of 15** queries on the first pass and **7 of 15** on the repeat returned a correct pose within five seconds of wall time.

[![Per-query comparison of recorded sensor time and wall time](results/room1/windows.png)](docs/room1.md)

[Three-flight study and timeout analysis](docs/room1.md) · [Original seven-query replay](docs/recorded-replay.md) · [Trace audit](audit_euroc.py)

### Within-frame parallelism

I profiled the replay and parallelized stereo decoding, ORB extraction, descriptor matching and pose estimation. In a separate paired study, four workers cut p95 processing time from **62.42 to 46.93 ms** across 873 frames. Reversing the run order yielded **62.25 to 46.77 ms**. Every pose trace matched the serial run. The trade-off was higher CPU time per frame.

[Performance study and reproduction steps](docs/parallel-replay.md) · [Trace comparison](compare_workers.py) · [Concurrency tests](tests/test_workers.py)

[CPU contention test](docs/cpu-load.md) · Across 12 passes on V1_02_medium, every pose trace matched. With four competing processes, 226 of 227 frames missed the 50 ms deadline on both four-worker passes.

## Limitations

- No real flight. Every result comes from synthetic sequences or offline replay of recorded data; ReLocate has not run on board a drone.
- The main benchmark is synthetic and small: 18 outages in one map with two corridors 6 m apart, 9 of them held out.
- Fewer false poses come at a cost: on the held-out set ReLocate gave no pose within 5 s in 3 of 9 outages, and in 2 of those the baseline had found the correct pose.
- All three EuRoC flights cover the same room. Each map uses reference poses from the same flight and separate query frames. Cross-flight localization remains untested.
- Timing was measured on one machine (i7-13700H). CI checks the matcher, protocol and published results. Full replays require local data.

## Run locally

Use Python 3.11 or later and run these commands from the repository root.

**Render the demo.** Install Pillow in your Python environment and make FFmpeg with `libx264` and DejaVu Sans available. The renderer uses the camera frames and pose traces in `demo/` and writes `runs/relocate-demo.mp4`.

```bash
python3 -m pip install Pillow
python3 -m demo.render
```

**Reproduce the full benchmark.** Install NumPy, SciPy, and OpenCV, then build the pinned ORB-SLAM3 checkout with relocalization tracing. The script generates and audits the dataset, builds the native adapter, runs the baseline and three ReLocate policies, and prints the comparison. The JSON report and traces are saved under `runs/portfolio-benchmark.*`. [Build instructions for Ubuntu](docs/build.md)

```bash
python3 -m pip install numpy scipy opencv-python-headless
./run-portfolio-benchmark.sh
```

## Documentation

- [Benchmark data and manifest](docs/week3.md)
- [Pose scoring protocol](docs/evaluation.md)
- [Relocalizer design and decision traces](docs/week4.md)
- [EuRoC replay and blackout diagnostics](docs/week2.md)
- [Demo chapters and CV wording](docs/portfolio.md)
- [ORB-SLAM3 patch attribution and license](patches/README.md)

## License

The patches in [`patches/`](patches/README.md) are derived from ORB-SLAM3 and are provided under the GNU General Public License v3 ([`patches/COPYING`](patches/COPYING)). The remaining original code has no license file yet, so no reuse rights are granted beyond what GitHub's terms allow for viewing and forking. Open an issue to ask about reuse.
