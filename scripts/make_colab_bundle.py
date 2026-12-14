"""Pack code, configs and one shard folder into one zip for a manual Colab upload.

    python scripts/make_colab_bundle.py                         # data/shards_7cls
    python scripts/make_colab_bundle.py --shards data/other     # another shard folder
    python scripts/make_colab_bundle.py --persons               # stage 2: data/persons.npz

Output: data/colab_bundle.zip (a few tens of MB, because the depth images are mostly zeros).
"""

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=Path, default=Path("data/shards_7cls"))
    parser.add_argument("--persons", action="store_true", help="bundle for train_combined.py")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "colab_bundle.zip")
    args = parser.parse_args()
    shards = args.shards if args.shards.is_absolute() else ROOT / args.shards

    files = [ROOT / "pyproject.toml"]
    files += sorted((ROOT / "src" / "hand_gestures").glob("*.py"))
    files += sorted((ROOT / "config").glob("*.yaml"))
    if args.persons:
        scripts = ["train_combined.py", "cross_validate.py", "shard_creation_script.py"]
        files += [ROOT / "scripts" / name for name in scripts]
        files.append(ROOT / "data" / "persons.npz")
    else:
        files += sorted(shards.glob("*"))

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, f.relative_to(ROOT).as_posix())
    print(f"{args.out}: {len(files)} files, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
