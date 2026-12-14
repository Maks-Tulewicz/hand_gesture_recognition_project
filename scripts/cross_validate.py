"""Leave-one-signer-out cross-validation on the public dataset (depth only).

    python scripts/cross_validate.py                      # 5 folds, settings from the config
    python scripts/cross_validate.py --epochs 1 --limit 500   # quick check

In every fold one signer is the test set, the next signer is the validation set (it picks the
best epoch) and the other three are used for training. The test signer influences nothing, so
the mean test accuracy estimates the result on a new person.

Finished folds are skipped when the command is run again with the same --out.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from shard_creation_script import RAW_DIR, SELECTED_CLASSES, process_depth_image

from hand_gestures import train

ROOT = Path(__file__).resolve().parent.parent


def load_by_signer(raw_dir=RAW_DIR, classes=SELECTED_CLASSES):
    """Return {signer: (images [N, 1, 128, 128], labels [N])}; signer = file name prefix."""
    images, labels = {}, {}
    for label, gesture in enumerate(classes):
        for path in sorted(raw_dir.glob(f"*/{gesture}/*_depth_*.png")):
            image = process_depth_image(path)
            if image is None:
                continue
            signer = path.name.split("_")[0]
            images.setdefault(signer, []).append(image[None])
            labels.setdefault(signer, []).append(label)
    return {
        s: (np.array(images[s], np.uint16), np.array(labels[s], np.uint16)) for s in sorted(images)
    }


def folds(signers):
    """List of (test, val, train signers); each signer is tested exactly once."""
    out = []
    for i, test in enumerate(signers):
        val = signers[(i + 1) % len(signers)]
        out.append((test, val, [s for s in signers if s not in (test, val)]))
    return out


def write_fold(fold_dir, data, test, val, train_signers, classes=SELECTED_CLASSES):
    fold_dir.mkdir(parents=True, exist_ok=True)
    mapping = {g: i for i, g in enumerate(classes)}
    (fold_dir / "class_mapping.json").write_text(json.dumps(mapping))
    for split, group in (("train", train_signers), ("val", [val]), ("test", [test])):
        np.save(fold_dir / f"{split}_data.npy", np.concatenate([data[s][0] for s in group]))
        np.save(fold_dir / f"{split}_labels.npy", np.concatenate([data[s][1] for s in group]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/baseline_depth_7cls.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/cv_public_depth_7cls")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int, help="N random samples per split (quick test)")
    args = parser.parse_args()

    print("Preprocessing images...", flush=True)
    data = load_by_signer()
    print({s: len(y) for s, (_, y) in data.items()}, flush=True)
    base = yaml.safe_load(args.config.read_text())
    fold_data = ROOT / "data" / "cv_fold"
    args.out.mkdir(parents=True, exist_ok=True)

    results = {}
    for test, val, train_signers in folds(list(data)):
        fold_out = args.out / f"test_{test}"
        done = list(fold_out.glob("*/metrics.json"))
        if not done:
            print(f"\n=== test {test} | val {val} | train {''.join(train_signers)} ===", flush=True)
            write_fold(fold_data, data, test, val, train_signers)
            fold_out.mkdir(exist_ok=True)
            config = {**base, "run_name": f"cv_test_{test}", "data_dir": str(fold_data)}
            (fold_out / "fold.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            argv = ["--config", str(fold_out / "fold.yaml"), "--output-dir", str(fold_out), "--test"]
            if args.epochs:
                argv += ["--epochs", str(args.epochs)]
            if args.limit:
                argv += ["--limit", str(args.limit)]
            done = [train.main(argv) / "metrics.json"]
        metrics = json.loads(done[-1].read_text())
        results[test] = {
            "val_signer": val,
            "best_epoch": metrics["best_epoch"],
            "val_accuracy": metrics["val"]["accuracy"],
            "test_accuracy": metrics["test"]["accuracy"],
            "test_macro_f1": metrics["test"]["macro_f1"],
            "confusion_matrix": metrics["test"]["confusion_matrix"],
        }
    shutil.rmtree(fold_data, ignore_errors=True)

    accuracy = np.array([r["test_accuracy"] for r in results.values()])
    f1 = np.array([r["test_macro_f1"] for r in results.values()])
    summary = {
        "classes": SELECTED_CLASSES,
        "folds": results,
        "test_accuracy_mean": accuracy.mean(),
        "test_accuracy_std": accuracy.std(ddof=1),
        "test_macro_f1_mean": f1.mean(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\ntest signer | accuracy | macro-F1")
    for signer, r in results.items():
        print(f"{signer:11} | {r['test_accuracy']:8.3f} | {r['test_macro_f1']:8.3f}")
    print(f"mean {accuracy.mean():.3f} +/- {accuracy.std(ddof=1):.3f}")


if __name__ == "__main__":
    main()
