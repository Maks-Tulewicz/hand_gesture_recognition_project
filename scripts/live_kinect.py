"""Live Kinect gesture recognition with a browser preview.

Run (sudo is needed for libfreenect), then open http://localhost:8000 :

    sudo .venv/bin/python scripts/live_kinect.py

The defaults reproduce the training preprocessing (scripts/shard_creation_script.py): a 10 cm
depth slab measured from the nearest point of the hand, a tight crop around it and a resize to
128x128 that does not keep the aspect ratio. The training crops end at the wrist, so hold the hand
with the forearm further away than 10 cm from the fingertips, at roughly 0.6-0.9 m from the sensor.
"""

import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

PROJ = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJ / "src"))
from hand_gestures.models import MODELS

MAX_HAND_DISTANCE_MM = 1200
SLAB_MM = 100  # same as DEPTH_SLICE_MM in scripts/shard_creation_script.py
MIN_HAND_PIXELS = 400
NEAR_PIXELS = 50  # the nearest point is the 50th closest pixel, so a small noise blob cannot pull it forward
WIDTH = 840
FONT = cv2.FONT_HERSHEY_SIMPLEX

LATEST = {"jpg": None}
LOCK = threading.Lock()


# ---------------------------------------------------------------- preprocessing
def preprocess(depth, crop_mode, margin):
    """Return (resized uint16 128x128, bbox, near_mm) or None when no hand is found.

    Training (process_depth_image) keeps every pixel within SLAB_MM of the minimum of the crop.
    Here the crop is not known yet, so this runs in two passes: a coarse slab from a robust
    nearest point selects the hand blob, then the exact training rule is applied to that blob.
    The lower bound of the mask is "valid pixel", never "near": with a robust estimate the
    nearest point lies a few mm inside the hand, and a `>= near` mask would drop the fingertips.
    """
    img = cv2.medianBlur(depth.astype(np.uint16), 3)
    valid = img > 0
    values = img[valid]
    if values.size <= NEAR_PIXELS:
        return None
    near = int(np.partition(values, NEAR_PIXELS)[NEAR_PIXELS])
    if near > MAX_HAND_DISTANCE_MM:
        return None

    mask = (valid & (img <= near + SLAB_MM)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < MIN_HAND_PIXELS:
        return None
    hand = np.where(labels == k, img, 0).astype(np.uint16)

    # Second pass, exactly like training: the slab starts at the true minimum of the hand itself.
    near = int(hand[hand > 0].min())
    hand[hand > near + SLAB_MM] = 0
    ys, xs = np.nonzero(hand)
    x, y = int(xs.min()), int(ys.min())
    w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
    H, W = hand.shape

    if crop_mode == "none":
        crop = hand
    elif crop_mode == "stretch":
        # Like training: the dataset crops are tight boxes around the hand (the hand touches all
        # four edges in >95% of the shards), resized to 128x128 without keeping the aspect ratio.
        mx, my = int(w * margin), int(h * margin)
        crop = hand[max(y - my, 0) : min(y + h + my, H), max(x - mx, 0) : min(x + w + mx, W)]
    else:  # square: keeps the aspect ratio (not what the model was trained on)
        side = int(max(w, h) * (1 + 2 * margin))
        cx, cy = x + w // 2, y + h // 2
        padded = cv2.copyMakeBorder(hand, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
        y0, x0 = cy - side // 2 + side, cx - side // 2 + side
        crop = padded[y0 : y0 + side, x0 : x0 + side]

    resized = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_NEAREST)
    return resized, (x, y, w, h), near


# ---------------------------------------------------------------- drawing
def depth_to_gray(img, size):
    """Relative shading (closer = brighter), used for both the live input and the reference tiles."""
    out = np.zeros(img.shape, np.uint8)
    nz = img > 0
    if nz.any():
        v = img[nz].astype(np.float32)
        out[nz] = (255 - (v - v.min()) / max(float(np.ptp(v)), 1.0) * 160).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_NEAREST)


def pad_width(row):
    if row.shape[1] >= WIDTH:
        return row[:, :WIDTH]
    return cv2.copyMakeBorder(row, 0, 0, 0, WIDTH - row.shape[1], cv2.BORDER_CONSTANT, value=0)


def render(depth, res, probs, pred, idx_to_class, refs, info):
    # Row 1: scene + model input
    d = np.clip(depth.astype(np.float32), 400, 2000)
    col = cv2.applyColorMap((255 - (d - 400) / 1600 * 255).astype(np.uint8), cv2.COLORMAP_JET)
    col[depth == 0] = 0
    col = cv2.resize(col, (480, 360), interpolation=cv2.INTER_NEAREST)
    right = np.zeros((360, 360, 3), np.uint8)
    if res is not None:
        resized, (x, y, w, h), _ = res
        sx, sy = 480 / 640, 360 / 480
        cv2.rectangle(col, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), (0, 255, 0), 2)
        right = depth_to_gray(resized, 360)
    else:
        cv2.putText(right, "no hand", (110, 185), FONT, 0.8, (0, 0, 255), 2)
    cv2.putText(col, "scene (blue=far, red=near)", (6, 20), FONT, 0.5, (255, 255, 255), 1)
    cv2.putText(right, "model input", (6, 20), FONT, 0.5, (0, 255, 255), 1)
    row1 = pad_width(np.hstack([col, right]))

    # Row 2: one training reference sample per class
    if refs:
        tile = WIDTH // len(refs)
        tiles = []
        for c, img in refs:
            t = depth_to_gray(img, tile)
            cv2.putText(t, idx_to_class[c].upper(), (6, 24), FONT, 0.7, (0, 255, 255), 2)
            if pred is not None and c == pred:
                cv2.rectangle(t, (0, 0), (tile - 1, tile - 1), (0, 255, 0), 3)
            tiles.append(t)
        row2 = pad_width(np.hstack(tiles))
    else:
        row2 = np.zeros((40, WIDTH, 3), np.uint8)
        cv2.putText(row2, "no reference data found", (8, 26), FONT, 0.5, (0, 0, 255), 1)

    # Row 3: stats + probabilities
    n = len(idx_to_class)
    row3 = np.zeros((50 + 22 * n, WIDTH, 3), np.uint8)
    for i, (text, color) in enumerate(info):
        cv2.putText(row3, text, (8, 18 + 20 * i), FONT, 0.5, color, 1)
    if probs is not None:
        for c in range(n):
            yy = 50 + 22 * c
            cv2.putText(row3, idx_to_class[c].upper(), (8, yy + 15), FONT, 0.5, (255, 255, 255), 1)
            cv2.rectangle(row3, (40, yy + 3), (40 + int(float(probs[c]) * 600), yy + 17), (0, 200, 0), -1)
            cv2.putText(row3, f"{float(probs[c]) * 100:5.1f}%", (650, yy + 15), FONT, 0.5, (255, 255, 255), 1)

    return np.vstack([row1, row2, row3])


# ---------------------------------------------------------------- data / model helpers
def load_reference_data(data_dir, split):
    try:
        images = np.load(data_dir / f"{split}_data.npy", mmap_mode="r")
        labels = np.load(data_dir / f"{split}_labels.npy")
    except FileNotFoundError:
        return None, None
    return images, labels


def pick_refs(images, labels, n_classes, rng):
    refs = []
    for c in range(n_classes):
        idx = np.flatnonzero(labels == c)
        if idx.size:
            refs.append((c, np.array(images[int(rng.choice(idx)), 0])))
    return refs


def train_depth_stats(images):
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(images), min(2000, len(images)), replace=False))
    medians = []
    for i in idx:
        a = images[int(i), 0]
        nz = a[a > 0]
        if nz.size:
            medians.append(float(np.median(nz)))
    return np.percentile(medians, [5, 50, 95]) if medians else None


# ---------------------------------------------------------------- MJPEG server
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            page = b"<html><body style='background:#111;margin:0'><img src='/stream'></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with LOCK:
                        jpg = LATEST["jpg"]
                    if jpg is not None:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(b"Content-Length: %d\r\n\r\n" % len(jpg))
                        self.wfile.write(jpg + b"\r\n")
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


# ---------------------------------------------------------------- main
def main():
    import freenect  # imported here, so preprocess() can be tested without a Kinect

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--crop", choices=["stretch", "square", "none"], default="stretch", help="stretch = like training"
    )
    parser.add_argument(
        "--margin", type=float, default=0.0, help="margin around the hand (fraction); training has none"
    )
    parser.add_argument("--no-flip", action="store_true", help="do not mirror the frame (default: mirror)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run-dir", type=Path, help="experiment directory (default: the latest one)")
    parser.add_argument("--split", default="val", help="split used for reference samples")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experiments = PROJ / "experiments"
    run_dir = args.run_dir or max(d for d in experiments.iterdir() if (d / "best_model.pt").exists())
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)

    class_mapping = ckpt["class_mapping"]
    idx_to_class = {v: k for k, v in class_mapping.items()}
    scale = ckpt["depth_scale_mm"]
    model = MODELS[ckpt["model"]](num_classes=len(class_mapping))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    print(f"Model: {run_dir.name} (best epoch {ckpt['epoch']}), depth_scale_mm={scale}")

    data_dir = Path(cfg["data_dir"])
    if not data_dir.is_absolute():
        data_dir = PROJ / data_dir
    images, labels = load_reference_data(data_dir, args.split)
    stats = train_depth_stats(images) if images is not None else None
    if stats is not None:
        print(f"Training hand depth (median per sample) p5/p50/p95: {stats.round(0)}")

    rng = np.random.default_rng(0)
    refs = pick_refs(images, labels, len(class_mapping), rng) if images is not None else []
    last_shuffle = time.time()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Preview: http://localhost:{args.port}  (Ctrl+C to quit)")

    try:
        with torch.no_grad():
            while True:
                try:
                    depth, _ = freenect.sync_get_depth(format=freenect.DEPTH_MM)
                except Exception:  # noqa: BLE001 - libfreenect raises a plain Exception
                    print("No signal from Kinect, waiting...")
                    time.sleep(0.5)
                    continue

                if not args.no_flip:
                    # The Kinect looks at you, so the raw image is a mirror of your own view and your
                    # right hand has the shape of a left one. Flipping the whole frame (preview too)
                    # gives the model right-hand shapes, like in the training data.
                    depth = np.ascontiguousarray(depth[:, ::-1])

                if images is not None and time.time() - last_shuffle > 5:
                    refs = pick_refs(images, labels, len(class_mapping), rng)
                    last_shuffle = time.time()

                res = preprocess(depth, args.crop, args.margin)
                probs, pred = None, None
                info = [("no hand detected (nearest object > 1.2 m or blob too small)", (0, 0, 255)), ("", (255, 255, 255))]

                if res is not None:
                    resized = res[0]
                    tensor = torch.from_numpy(resized.astype(np.float32) / scale).unsqueeze(0).unsqueeze(0)
                    probs = torch.softmax(model(tensor.to(device)), dim=1)[0].cpu().numpy()
                    pred = int(probs.argmax())

                    live = float(np.median(resized[resized > 0]))
                    if stats is not None:
                        ok = stats[0] * 0.9 <= live <= stats[2] * 1.1
                        line1 = (
                            f"hand depth live: {live:.0f} | train p5/p50/p95: "
                            f"{stats[0]:.0f}/{stats[1]:.0f}/{stats[2]:.0f} -> {'OK' if ok else 'OUT OF RANGE'}"
                        )
                        color = (0, 255, 0) if ok else (0, 0, 255)
                    else:
                        line1, color = f"hand depth live: {live:.0f} (no training stats)", (255, 255, 255)
                    info = [
                        (line1, color),
                        (f"pred: {idx_to_class[pred].upper()} ({probs[pred]:.2f}) | crop={args.crop} | flip={not args.no_flip} | scale={scale}", (255, 255, 255)),
                    ]

                frame = render(depth, res, probs, pred, idx_to_class, refs, info)
                ok_enc, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok_enc:
                    with LOCK:
                        LATEST["jpg"] = jpg.tobytes()
    except KeyboardInterrupt:
        pass
    finally:
        freenect.sync_stop()
        server.shutdown()


if __name__ == "__main__":
    main()