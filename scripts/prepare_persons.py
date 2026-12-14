"""Preprocess public and own data into one small file, grouped by person.

    python scripts/prepare_persons.py          # writes data/persons.npz

Only 128x128 depth crops are stored: no colour images and no faces.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from cross_validate import load_by_signer
from live_kinect import preprocess
from shard_creation_script import SELECTED_CLASSES

ROOT = Path(__file__).resolve().parent.parent
CLASSES = [*SELECTED_CLASSES, "none"]


def load_own(own_dir, exclude_file):
    """Return {person: (images, labels)} from own recordings, without excluded repetitions."""
    with open(exclude_file, newline="") as f:
        excluded = {(r["signer"], r["gesture"], r["rep"]) for r in csv.DictReader(f)}
    images, labels, seen = {}, {}, set()
    with open(own_dir / "manifest.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["signer"], row["gesture"], row["rep"])
            if key in excluded:
                continue
            depth = cv2.imread(str(own_dir / row["depth_file"]), -1)
            # old recordings hold the same frame several times: keep one copy per repetition
            copy_id = (*key, depth.tobytes())
            if copy_id in seen:
                continue
            seen.add(copy_id)
            # mirrored and preprocessed exactly like in live_kinect.py
            result = preprocess(np.ascontiguousarray(depth[:, ::-1]), "stretch", 0.0)
            if result is None:
                continue
            images.setdefault(row["signer"], []).append(result[0][None])
            labels.setdefault(row["signer"], []).append(CLASSES.index(row["gesture"]))
    return {
        p: (np.array(images[p], np.uint16), np.array(labels[p], np.uint16)) for p in sorted(images)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data/persons.npz")
    args = parser.parse_args()
    public = load_by_signer()
    own = load_own(ROOT / "data/own", ROOT / "config/own_exclude.csv")
    assert not set(public) & set(own), "a person code is used in both data sources"

    arrays = {}
    for source, data in (("public", public), ("own", own)):
        for person, (x, y) in data.items():
            arrays[f"{source}/{person}/x"], arrays[f"{source}/{person}/y"] = x, y
            counts = np.bincount(y, minlength=len(CLASSES))
            print(f"{source:6} {person:3} {len(y):5}  {dict(zip(CLASSES, counts.tolist()))}")
    np.savez_compressed(args.out, **arrays)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
