"""Score a trained model on the own recordings made with scripts/record_data.py.

    python scripts/eval_data.py                      # latest experiment, all signers
    python scripts/eval_data.py --signer M --run-dir experiments/<run>

Every frame goes through the same steps as in live_kinect.py: mirror, preprocess(), division by
depth_scale_mm, model. Prints accuracy, a confusion matrix and what happens at confidence
thresholds, and writes the same numbers to <run-dir>/own_eval_<signer>.json.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from live_kinect import PROJ, load_reference_data, preprocess, train_depth_stats

from hand_gestures.models import MODELS

THRESHOLDS = (0.5, 0.7, 0.9)


def load_model(run_dir):
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model = MODELS[ckpt["model"]](num_classes=len(ckpt["class_mapping"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["class_mapping"], ckpt["depth_scale_mm"]


def predict_frames(rows, data_dir, model, scale, flip):
    """Return a list of dicts with the probabilities for every frame where a hand was found."""
    out, no_hand = [], defaultdict(int)
    for row in rows:
        depth = cv2.imread(str(data_dir / row["depth_file"]), -1)
        if flip:
            depth = np.ascontiguousarray(depth[:, ::-1])
        res = preprocess(depth, "stretch", 0.0)
        if res is None:
            no_hand[row["gesture"]] += 1
            continue
        tensor = torch.from_numpy(res[0].astype(np.float32) / scale)[None, None]
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0].numpy()
        out.append({**row, "probs": probs, "hand_median": float(np.median(res[0][res[0] > 0]))})
    return out, dict(no_hand)


def summarize(preds, class_names):
    index = {c: i for i, c in enumerate(class_names)}
    known = [p for p in preds if p["gesture"] in index]
    other = [p for p in preds if p["gesture"] not in index]  # "none" has no class in the model
    summary = {"class_names": class_names, "n_frames": len(known)}

    if known:
        true = np.array([index[p["gesture"]] for p in known])
        pred = np.array([int(p["probs"].argmax()) for p in known])
        conf = np.array([float(p["probs"].max()) for p in known])
        matrix = np.zeros((len(class_names),) * 2, int)
        np.add.at(matrix, (true, pred), 1)
        summary["accuracy"] = float((true == pred).mean())
        summary["recall"] = {
            c: float(matrix[i, i] / max(matrix[i].sum(), 1)) for c, i in index.items()
        }
        summary["confusion_matrix"] = matrix.tolist()

        # One vote per repetition: the mean of the probabilities of its frames.
        groups = defaultdict(list)
        for p in known:
            groups[(p["signer"], p["gesture"], p["rep"])].append(p["probs"])
        votes = [(index[k[1]], int(np.mean(v, axis=0).argmax())) for k, v in groups.items()]
        summary["n_repetitions"] = len(votes)
        summary["repetition_accuracy"] = float(np.mean([t == p for t, p in votes]))

        summary["thresholds"] = {}
        for t in THRESHOLDS:
            take = conf >= t
            summary["thresholds"][str(t)] = {
                "coverage": float(take.mean()),
                "accuracy_of_accepted": float((true[take] == pred[take]).mean())
                if take.any()
                else None,
            }
    if other:
        conf_other = np.array([float(p["probs"].max()) for p in other])
        summary["none_frames"] = len(other)
        summary["none_accepted_at"] = {str(t): float((conf_other >= t).mean()) for t in THRESHOLDS}
    return summary


def print_summary(s, no_hand):
    names = s["class_names"]
    print(f"\nFrames scored (known gestures): {s['n_frames']}")
    if no_hand:
        print(f"Frames without a detected hand (skipped): {no_hand}")
    if "accuracy" not in s:
        return
    print(
        f"Frame accuracy: {s['accuracy']:.3f} | per repetition (mean probs): {s['repetition_accuracy']:.3f} "
        f"({s['n_repetitions']} repetitions)"
    )
    print("\nRecall per gesture:", {c: round(v, 3) for c, v in s["recall"].items()})
    print("\nConfusion matrix (rows: true, columns: predicted)")
    print("      " + " ".join(f"{n:>5}" for n in names))
    for n, row in zip(names, s["confusion_matrix"], strict=True):
        print(f"{n:>5} " + " ".join(f"{v:>5}" for v in row))
    print("\nOnly frames with confidence >= threshold count as a decision:")
    for t, v in s["thresholds"].items():
        acc = "-" if v["accuracy_of_accepted"] is None else f"{v['accuracy_of_accepted']:.3f}"
        extra = (
            f" | 'none' frames wrongly accepted: {s['none_accepted_at'][t]:.3f}"
            if "none_accepted_at" in s
            else ""
        )
        print(
            f"  >= {t}: accepted {v['coverage']:.3f} of frames, accuracy of accepted {acc}{extra}"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data/own"))
    parser.add_argument(
        "--run-dir", type=Path, help="experiment directory (default: the latest one)"
    )
    parser.add_argument("--signer", help="only this signer (default: all)")
    parser.add_argument(
        "--no-flip", action="store_true", help="do not mirror (live_kinect.py mirrors)"
    )
    args = parser.parse_args()

    data_dir = args.data if args.data.is_absolute() else PROJ / args.data
    run_dir = args.run_dir or max(
        d for d in (PROJ / "experiments").iterdir() if (d / "best_model.pt").exists()
    )
    run_dir = run_dir if run_dir.is_absolute() else Path.cwd() / run_dir
    with open(data_dir / "manifest.csv") as fh:
        rows = [r for r in csv.DictReader(fh) if args.signer in (None, r["signer"])]
    if not rows:
        raise SystemExit(f"No frames in {data_dir / 'manifest.csv'} for signer {args.signer!r}")
    for r in rows:
        r["rep"] = int(r["rep"])

    model, class_mapping, scale = load_model(run_dir)
    class_names = sorted(class_mapping, key=class_mapping.get)
    print(f"Model: {run_dir.name} | classes {class_names} | frames in manifest: {len(rows)}")

    preds, no_hand = predict_frames(rows, data_dir, model, scale, flip=not args.no_flip)
    summary = summarize(preds, class_names)
    print_summary(summary, no_hand)

    # Does the own data sit in the same depth range as the training data?
    own = np.array([p["hand_median"] for p in preds])
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    train_dir = Path(cfg["data_dir"])
    images, _ = load_reference_data(
        train_dir if train_dir.is_absolute() else PROJ / train_dir, "val"
    )
    stats = train_depth_stats(images) if images is not None else None
    summary["hand_depth_mm"] = {"own_p5_p50_p95": np.percentile(own, [5, 50, 95]).round(0).tolist()}
    print(f"\nHand depth [mm] p5/p50/p95: own {summary['hand_depth_mm']['own_p5_p50_p95']}", end="")
    if stats is not None:
        summary["hand_depth_mm"]["train_p5_p50_p95"] = stats.round(0).tolist()
        print(f" | training {stats.round(0).tolist()}", end="")
    print()

    out = run_dir / f"own_eval_{args.signer or 'all'}.json"
    out.write_text(json.dumps({"no_hand_frames": no_hand, **summary}, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
