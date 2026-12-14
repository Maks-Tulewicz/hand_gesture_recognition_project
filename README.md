# Hand gesture recognition (Kinect v1)

Static ASL finger-spelling letters (A, B, L, V, F, Y, D) are recognized from Kinect v1 depth data. The code is written
locally in VS Code. The same training command runs on a laptop and in Colab.

## Quick start

```bash
bash scripts/setup_env.sh      # creates .venv with the exact versions from requirements.lock.txt
source .venv/bin/activate
pytest                         # quick tests on synthetic data
```

In VS Code select the `.venv` interpreter (`Ctrl+Shift+P` → *Python: Select Interpreter*). New terminals then
activate it automatically.

## Data

Raw data: Pugeault–Bowden RGB-D dataset (`archive/dataset5/<signer A-E>/<letter>/`). Two steps turn it into training
files:

```bash
python scripts/split_dataset.py                                       # archive -> data/raw/{train,val,test}
python scripts/shard_creation_script.py --out-dir data/shards_7cls    # data/raw -> .npy files
```

- Split by signer: train = A, B, C; validation = D; test = E. No signer appears in two sets.
- Classes: `SELECTED_CLASSES` in `shard_creation_script.py` (now `a, b, l, v, f, y, d`). The order defines the labels.
- Preprocessing of every depth frame: median filter 3×3 → keep pixels within 10 cm of the nearest point → resize to
  128×128 with nearest-neighbour interpolation (keeps real depth values) → saved as `uint16`, shape `[N, 1, 128, 128]`.
- `--out-dir` keeps older shard folders safe from being overwritten.

## Training (local)

```bash
source .venv/bin/activate

# quick check: 500 samples, 2 epochs
python -m hand_gestures.train --config config/baseline_depth_7cls.yaml --limit 500 --epochs 2

# full training
python -m hand_gestures.train --config config/baseline_depth_7cls.yaml
```

The full run takes roughly 25–30 minutes on this laptop's CPU. On a Colab GPU one epoch takes a few seconds.

Every run creates `experiments/<date>_<name>/`:

| File | Content |
|---|---|
| `config.yaml` | Settings used |
| `history.csv`, `curves.png` | Training curves |
| `metrics.json` | Best-epoch scores and the confusion matrix |
| `best_model.pt` | Weights, classes and input scale (not tracked by Git) |

The test set is not scored by default. Add `--test` only for the final, already chosen model, so that all decisions
are made on the validation set.

## Cross-validation

```bash
.venv/bin/python scripts/cross_validate.py
```

Trains five models, each tested on a different signer, and writes the mean test accuracy to
`experiments/cv_public_depth_7cls/summary.json`. Finished folds are skipped when it is run again.

## Public and own data together (stage 2)

```bash
.venv/bin/python scripts/prepare_persons.py              # data/persons.npz: depth crops grouped by person
.venv/bin/python scripts/make_colab_bundle.py --persons  # data/colab_bundle.zip
```

Run `notebooks/colab_combined.ipynb` in Colab. It trains with the extra class `none`, tests on every own person in turn
and trains a final model for the live program.

## Training in Colab

Manual upload, without Git and Google Drive:

1. `python scripts/make_colab_bundle.py` creates `data/colab_bundle.zip` (code, configs and shards, about 50 MB).
2. Open `notebooks/colab_manual.ipynb` in Colab, enable a GPU, click *Run all* and pick the zip in the first cell.
3. The last cell downloads `experiments.zip`. Unpack it into `experiments/`.

The remote `origin` uses SSH (`git@github.com:Maks-Tulewicz/hand_gesture_recognition_project.git`), so `git push`
does not ask for a password. Experiment settings belong in `config/`, not in the notebooks.

## Live recognition (Kinect v1)

```bash
.venv/bin/python scripts/live_kinect.py        # may need sudo, depending on the USB rules (libfreenect)
```

Open http://localhost:8000. The script takes the latest folder in `experiments/` that contains `best_model.pt`
(choose another one with `--run-dir`). The browser page shows the scene, the exact model input, one reference sample
per class and the class probabilities.

The frame goes through the same steps as the training data: median filter 3×3, 10 cm depth slab measured from the
nearest point of the hand, tight crop without margin, resize to 128×128 without keeping the aspect ratio. The frame is
mirrored first (the raw Kinect image is a mirror of the user's view); `--no-flip` turns this off. Practical notes:

- Keep the hand 0.6–0.9 m from the sensor, as in the training data. `OUT OF RANGE` in the status line means the hand
  depth is outside the training range.
- The forearm should be more than 10 cm behind the fingers (raised hand, bent wrist). Training crops end at the wrist.
- `--crop square` and `--margin` exist for experiments. The model was trained on the default variant.

## Own recordings (colour + depth)

```bash
# 20 repetitions of every gesture (7 gestures + "none"), about 15-18 minutes per person
.venv/bin/python scripts/record_data.py --signer M --reps 20       # preview: http://localhost:8000

# score a model on the recordings (latest experiment, or --run-dir)
.venv/bin/python scripts/eval_data.py --signer M
```

After a start buffer (`--start-delay`, 10 s) every repetition is one cycle: rest (`--pause`, 3 s, hand out of view) →
form the gesture (last `--prep` s) → burst of `--frames` frames, one every `--interval` s. Messages are shown in English
and Polish, with a drawing of the gesture (`assets/asl_ref/`, example photos from the public ASL dataset) in the corner. For the
class `none` every repetition suggests a different shape. Full 640×480 frames are saved exactly as the sensor delivers them
(depth registered to colour, in mm), not cropped and not mirrored, in `data/own/<signer>/<gesture>/` with a
`data/own/manifest.csv`. Running again adds new repetitions after the existing ones. A repetition with no detected
hand is repeated (up to 3 times).

`eval_data.py` applies the same processing as the live script (mirror, preprocessing, model). It prints accuracy,
the confusion matrix, per-repetition accuracy and what happens at confidence thresholds, and saves the numbers to
`own_eval_<signer>.json` in the experiment folder. The class `none` has no output in the model, so for it the
script reports how often its frames would be accepted.

## Repository layout

```text
assets/asl_ref/         drawings of the gestures shown by the recorder
config/                 experiment settings (YAML)
data/                   data, not tracked by Git (raw/, shards*/, own/, colab_bundle.zip)
experiments/            training results
notebooks/              colab_manual.ipynb
scripts/
    split_dataset.py            archive -> data/raw (split by signer)
    shard_creation_script.py    data/raw -> .npy files
    live_kinect.py              real-time recognition with a browser preview
    record_data.py              recording of own RGB-D data
    eval_data.py                scoring a model on own recordings
    cross_validate.py           leave-one-signer-out cross-validation (public dataset)
    make_colab_bundle.py        one zip for a manual Colab upload
    setup_env.sh                local environment
src/hand_gestures/
    data.py             loading the .npy files
    models.py           network definitions
    train.py            training and evaluation
tests/                  quick tests on synthetic data
```

## Tools

| Tool | Used for | Why |
|---|---|---|
| `venv` + `pip` | Project environment | Built into Python, nothing extra to install |
| `pyproject.toml` | Required libraries | Lets Colab install the project with one command |
| `requirements.lock.txt` | Exact local versions | The environment can be rebuilt after a failure or on another machine |
| PyTorch | Neural networks | Works in Colab, offers pretrained models for transfer learning and easy ONNX export |
| NumPy, OpenCV | Data and images | Used by the data and live scripts |
| scikit-learn | Metrics, later SVM | Standard in classical ML |
| Matplotlib | Plots | Show overfitting |
| PyYAML | Config files | Readable settings outside the code |
| pytest, ruff | Tests and style | Catch errors before the code goes to Colab |
| Git, GitHub | History and backup of the code | Every result can be traced to a code version |
| Colab | GPU | The laptop has only an Intel Iris Xe, and PyTorch GPU support here needs NVIDIA |

Not installed because nothing uses them yet: TensorFlow, wandb, TensorBoard, pandas, seaborn, Jupyter (`ipykernel`
is enough in VS Code), albumentations, MediaPipe, ONNX. Add them when needed.

## Adding a library

1. Add it to `dependencies` in `pyproject.toml`.
2. Run:
   ```bash
   pip install -e .
   pip freeze --exclude-editable > /tmp/lock.txt
   ```
3. Replace the packages in `requirements.lock.txt` with the content of `/tmp/lock.txt`. Keep the first 3 header lines.
