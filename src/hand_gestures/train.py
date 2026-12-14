"""Train one model. The same command works locally and on Colab:

    python -m hand_gestures.train --config config/baseline_depth_7cls.yaml
"""

import argparse
import csv
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files; no display is needed

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from hand_gestures.data import augment, load_class_mapping, load_split
from hand_gestures.models import MODELS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="override the value from the config")
    parser.add_argument("--data-dir", type=Path, help="override the value from the config")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--limit", type=int, help="use only N random samples per split (quick test)")
    parser.add_argument(
        "--test",
        action="store_true",
        help="also score the test set; use it only for a final, already chosen model",
    )
    return parser.parse_args(argv)


def evaluate(model, loader, device):
    """Return mean loss, true labels and predicted labels."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    true, predicted = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            total_loss += criterion(logits, labels.to(device)).item()
            true.append(labels.numpy())
            predicted.append(logits.argmax(dim=1).cpu().numpy())
    return total_loss / len(loader.dataset), np.concatenate(true), np.concatenate(predicted)


def summarize(loss, true, predicted, class_names):
    labels = list(range(len(class_names)))
    return {
        "loss": loss,
        "accuracy": accuracy_score(true, predicted),
        "macro_f1": f1_score(true, predicted, labels=labels, average="macro", zero_division=0),
        "class_names": class_names,
        "confusion_matrix": confusion_matrix(true, predicted, labels=labels).tolist(),
    }


def plot_history(rows, path):
    epochs = [row["epoch"] for row in rows]
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 4))
    for name in ("train", "val"):
        loss_ax.plot(epochs, [row[f"{name}_loss"] for row in rows], marker=".", label=name)
        acc_ax.plot(epochs, [row[f"{name}_accuracy"] for row in rows], marker=".", label=name)
    loss_ax.set(title="Loss", xlabel="epoch")
    acc_ax.set(title="Accuracy", xlabel="epoch")
    loss_ax.legend()
    acc_ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.data_dir is not None:
        config["data_dir"] = str(args.data_dir)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.manual_seed(config["seed"])

    data_dir = Path(config["data_dir"])
    class_mapping = load_class_mapping(data_dir)
    class_names = sorted(class_mapping, key=class_mapping.get)
    scale = config["depth_scale_mm"]
    train_set = load_split(data_dir, "train", scale, args.limit, config["seed"])
    val_set = load_split(data_dir, "val", scale, args.limit, config["seed"])

    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"], shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_set, batch_size=config["batch_size"])

    model = MODELS[config["model"]](num_classes=len(class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = nn.CrossEntropyLoss()

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = args.output_dir / f"{stamp}_{config['run_name']}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    checkpoint_path = run_dir / "best_model.pt"

    print(f"Device: {device} | train: {len(train_set)} | val: {len(val_set)} | run: {run_dir}")

    history = []
    best_val_accuracy = -1.0
    with open(run_dir / "history.csv", "w", newline="") as history_file:
        writer = None
        for epoch in range(1, config["epochs"] + 1):
            started = time.time()
            model.train()
            train_loss = 0.0
            train_correct = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                if config.get("augment"):
                    images = augment(images)
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(labels)
                train_correct += (logits.argmax(dim=1) == labels).sum().item()

            val_loss, val_true, val_predicted = evaluate(model, val_loader, device)
            row = {
                "epoch": epoch,
                "train_loss": train_loss / len(train_set),
                "train_accuracy": train_correct / len(train_set),
                "val_loss": val_loss,
                "val_accuracy": accuracy_score(val_true, val_predicted),
                "seconds": time.time() - started,
            }
            history.append(row)

            # Written every epoch, so a Colab disconnect does not lose the finished epochs.
            if writer is None:
                writer = csv.DictWriter(history_file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            history_file.flush()

            if row["val_accuracy"] > best_val_accuracy:
                best_val_accuracy = row["val_accuracy"]
                torch.save(
                    {
                        "model": config["model"],
                        "state_dict": model.state_dict(),
                        "class_mapping": class_mapping,
                        "depth_scale_mm": scale,
                        "epoch": epoch,
                    },
                    checkpoint_path,
                )

            print(
                f"Epoch {epoch}/{config['epochs']} ({row['seconds']:.0f}s) | "
                f"train acc {row['train_accuracy']:.4f} loss {row['train_loss']:.4f} | "
                f"val acc {row['val_accuracy']:.4f} loss {row['val_loss']:.4f}",
                flush=True,
            )

    plot_history(history, run_dir / "curves.png")

    # Final scores always come from the best epoch, not from the last one.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = {
        "best_epoch": checkpoint["epoch"],
        "val": summarize(*evaluate(model, val_loader, device), class_names),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "git_commit": git_commit(),
        },
    }
    print(
        f"Best epoch {metrics['best_epoch']}: val accuracy {metrics['val']['accuracy']:.4f}, "
        f"macro-F1 {metrics['val']['macro_f1']:.4f}"
    )

    if args.test:
        test_set = load_split(data_dir, "test", scale, args.limit, config["seed"])
        test_loader = DataLoader(test_set, batch_size=config["batch_size"])
        metrics["test"] = summarize(*evaluate(model, test_loader, device), class_names)
        print(
            f"Test: accuracy {metrics['test']['accuracy']:.4f}, "
            f"macro-F1 {metrics['test']['macro_f1']:.4f}"
        )

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Results saved in {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
