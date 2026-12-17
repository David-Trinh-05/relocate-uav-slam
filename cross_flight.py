"""Paced EuRoC Room 1 transfer study. Keep the query reference out of the map."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from audit_euroc import audit
from benchmark import sha256, write_json
from build_euroc_replay import (ROOM_MAPPING, ROOM_OUTAGES, StereoRig, build_reference,
                                read_timestamps, schedule, stereo_timeline)
from inspect_replays import Reference
from run_relocalization import run
from summarize_1x import summarize

CONDITIONS = ("same", "transfer", "dim", "blur")


def validate(source, query):
    if source["source_sequence"] != "EuRoC MAV V1_01_easy" or query["source_sequence"] not in (
            "EuRoC MAV V1_02_medium", "EuRoC MAV V1_03_difficult"):
        raise ValueError("expected easy map and an independent medium or difficult flight")
    if source["calibration"] != query["calibration"]:
        raise ValueError("incompatible stereo calibration")
    if source["map"]["sha256"] == query["map"]["sha256"]:
        raise ValueError("expected distinct flight maps")
    for data in (source, query):
        if data["mapping_source_frames"] != list(ROOM_MAPPING) or [
            (case["start_frame"], (case["first_unmasked_ns"] - case["mask_start_ns"]) / 50000000)
            for case in data["incidents"]
        ] != list(ROOM_OUTAGES):
            raise ValueError("expected the Room 1 schedule")


def perturb(image, condition):
    if condition == "dim":
        return cv.convertScaleAbs(image, alpha=0.5)
    if condition == "blur":
        return cv.filter2D(image, -1, np.ones((1, 9), np.float32) / 9)
    raise ValueError("unknown distortion")


def spread_map(root, sequence, source):
    # Fixed budget, wider temporal support. Never open the query flights here.
    mav = sequence / "mav0"
    sensors = [mav / "cam0", mav / "cam1"]
    stamps = stereo_timeline(*(read_timestamps(camera / "data.csv", ",") for camera in sensors))
    name, *_ = schedule(stamps, "room1")
    if name != "V1_01_easy":
        raise ValueError("spread map requires the easy flight")
    for key in ("camera0_calibration", "camera1_calibration", "ground_truth"):
        artifact = source["source_files"][key]
        if sha256(sequence / artifact["path"]) != artifact["sha256"]:
            raise ValueError("map source mismatch")
    truth = Reference(mav / "state_groundtruth_estimate0/data.csv")
    version = "spread-v1-" + name
    frames = list(range(60, 2816, 29))
    mapping = build_reference(root, StereoRig(sensors), stamps, truth, frames, version)
    return dict(map_version=version, mapping_source_frames=frames, map=mapping)


def stage(root, base, target, condition, sequence=None):
    source = json.loads((base / "manifest.json").read_text())
    query = json.loads((target / "manifest.json").read_text())
    validate(source, query)
    mapping = target if condition == "same" else base
    if mapping == base:
        for key in ("map_version", "map", "mapping_source_frames"):
            query[key] = source[key]
    if condition == "spread":
        query.update(spread_map(root, sequence, source))
    else:
        shutil.copytree(mapping / "map", root / "map")
    for case in query["incidents"]:
        case.update(map_version=query["map_version"], map_sha256=query["map"]["sha256"])
    query.update(map_source=json.loads((mapping / "manifest.json").read_text())["source_sequence"],
                 condition=condition, input_manifests=[sha256(d / "manifest.json") for d in (mapping, target)])
    shutil.copytree(target / "queries", root / "queries")
    shutil.copytree(target / "ground_truth", root / "ground_truth")
    shutil.copyfile(target / "blank.png", root / "blank.png")
    if condition in ("dim", "blur"):
        for path in (root / "queries").rglob("*.png"):
            image = perturb(cv.imread(str(path), cv.IMREAD_GRAYSCALE), condition)
            if not cv.imwrite(str(path), image):
                raise OSError(path)
    write_json(root / "manifest.json", query)
    return query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Room 1 inputs in easy/, medium/ and difficult/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--spread", type=Path, help="only run the wider map, built from original V1_01_easy")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(1)
    for name in ("medium", "difficult"):
        for condition in (("spread",) if args.spread else CONDITIONS):
            folder = args.output / f"{name}-{condition}"
            with TemporaryDirectory(dir=args.output) as tmp:
                root = Path(tmp).resolve()
                query = stage(root, args.study / "easy", args.study / name, condition, args.spread)
                run(root, folder, "held_out", None, realtime=True, matcher_mode="native", workers=4)
                report = summarize(root, folder)
                report.update({key: query[key] for key in ("map_source", "condition", "input_manifests")})
                report["gates"] = list(audit(root, folder))
                report["trace_sha256"] = {p.stem: sha256(p) for p in sorted(folder.glob("*.jsonl"))}
                write_json(folder.with_suffix(".json"), report)


if __name__ == "__main__":
    main()
