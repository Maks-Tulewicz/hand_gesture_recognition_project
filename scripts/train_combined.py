"""Stage 2: public and own data together, depth only, with the class "none".

    python scripts/train_combined.py                          # all folds and the final model
    python scripts/train_combined.py --epochs 1 --limit 300   # quick check

Cross-validation: every own person is the test set once. Training always includes all public
signers and the remaining own people. The final model (for the live program) is trained on
everyone except one validation person. Finished folds are skipped when run again.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from cross_validate import write_fold

from hand_gestures import train

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["a", "b", "l", "v", "f", "y", "d", "none"]
FINAL_VAL = "R1"


def load_persons(path):
    """Return (public, own), each {person: (images, labels)}."""
    public, own = {}, {}
    with np.load(path) as file:
        for key in file.files:
            source, person, kind = key.split("/")
            if kind == "x":
                group = public if source == "public" else own
                group[person] = (file[key], file[f"{source}/{person}/y"])
    return public, own


def own_folds(own):
    """(test, val) for every own person. val must have "none" samples and differ from test."""
    none = CLASSES.index("none")
    candidates = sorted(p for p, (_, y) in own.items() if (y == none).any())
    result = []
    for test in sorted(own):
        later = [p for p in candidates if p > test] + candidates
        result.append((test, next(p for p in later if p != test)))
    return result


def train_one(config, data, train_group, val, test, out_dir, args):
    """Write the three sets to disk and run the normal training on them."""
    fold_dir = ROOT / "data" / "cv_fold"
    write_fold(fold_dir, data, test or val, val, train_group, CLASSES)
    config = {**config, "data_dir": str(fold_dir)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fold.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    argv = ["--config", str(out_dir / "fold.yaml"), "--output-dir", str(out_dir)]
    if test:
        argv.append("--test")
    if args.epochs:
        argv += ["--epochs", str(args.epochs)]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    run_dir = train.main(argv)
    (out_dir / "fold.yaml").rename(run_dir / "fold.yaml")  # keep it next to its results
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/combined_8cls.yaml")
    parser.add_argument("--persons", type=Path, default=ROOT / "data/persons.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    repeat = config["own_repeat"]
    public, own = load_persons(args.persons)
    data = {**public, **own}
    cv_dir = args.out / "cv_combined_8cls"

    results, total = {}, np.zeros((len(CLASSES), len(CLASSES)), int)
    for test, val in own_folds(own):
        fold_out = cv_dir / f"test_{test}"
        done = list(fold_out.glob("*/metrics.json"))
        if not done:
            others = [p for p in own if p not in (test, val)]
            print(f"\n=== test {test} | val {val} ===", flush=True)
            group = list(public) + others * repeat
            run = train_one(
                {**config, "run_name": f"test_{test}"}, data, group, val, test, fold_out, args
            )
            done = [run / "metrics.json"]
        metrics = json.loads(done[-1].read_text())
        matrix = np.array(metrics["test"]["confusion_matrix"])
        total += matrix
        results[test] = {
            "val": val,
            "best_epoch": metrics["best_epoch"],
            "accuracy": metrics["test"]["accuracy"],
            "confusion_matrix": matrix.tolist(),
        }

    accuracy = np.array([r["accuracy"] for r in results.values()])
    recall = {
        name: (total[i, i] / total[i].sum()).item() for i, name in enumerate(CLASSES) if total[i].sum()
    }
    summary = {
        "classes": CLASSES,
        "folds": results,
        "test_accuracy_mean": accuracy.mean(),
        "test_accuracy_std": accuracy.std(ddof=1),
        "recall_all_folds": recall,
    }
    (cv_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # The final model goes directly into experiments/, where live_kinect.py looks for it.
    if not list(args.out.glob("*_combined_8cls/metrics.json")):
        print(f"\n=== final model | val {FINAL_VAL} ===", flush=True)
        group = list(public) + [p for p in own if p != FINAL_VAL] * repeat
        final = {**config, "run_name": "combined_8cls"}
        train_one(final, data, group, FINAL_VAL, None, args.out, args)
    shutil.rmtree(ROOT / "data" / "cv_fold", ignore_errors=True)

    print("\nown person | accuracy")
    for person, r in results.items():
        print(f"{person:10} | {r['accuracy']:.3f}")
    print(f"mean {accuracy.mean():.3f} +/- {accuracy.std(ddof=1):.3f}")
    print("recall:", {name: round(value, 3) for name, value in recall.items()})


if __name__ == "__main__":
    main()
