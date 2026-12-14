"""Record own RGB-D gesture data from the Kinect (colour + depth registered to colour).

    sudo .venv/bin/python scripts/record_data.py --signer M --reps 20

Then open http://localhost:8000. For every gesture the script repeats this cycle `--reps` times:

    GET READY (once, --start-delay s)
    REST (hand away, --pause s)  ->  FORM THE GESTURE (last --prep s)  ->  HOLD: --frames frames,
    one every --interval s

Messages are shown in English and in Polish (without diacritics: the OpenCV font has none). A
drawing of the gesture (assets/asl_ref/<letter>.png, cut from an ASL alphabet chart) is shown in the
top right corner.

Full 640x480 frames are saved exactly as the sensor gives them: not cropped and not mirrored. The
crop and the mirror happen later, in the same code as in live_kinect.py (see scripts/eval_data.py).
Layout: data/own/<signer>/<class>/r<rep>_f<frame>_{depth,color}.png and data/own/manifest.csv.
Running again with the same --signer and class adds new repetitions after the existing ones.
"""

import argparse
import csv
import re
import threading
import time
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from live_kinect import LATEST, LOCK, Handler, preprocess

PROJ = Path(__file__).resolve().parent.parent
FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_W, PANEL_H = 480, 360
GREEN, ORANGE, RED, WHITE = (0, 220, 0), (0, 165, 255), (0, 0, 255), (255, 255, 255)
FIELDS = [
    "session", "signer", "gesture", "rep", "frame", "depth_file", "color_file",
    "depth_ts", "color_ts", "hand_found", "near_mm",
]  # fmt: skip
HINTS = {
    "none": (
        "no gesture: a different shape every time",
        "brak gestu: za kazdym razem inny ksztalt",
    )
}
# "none" is not one pose. Every repetition shows the next idea, so the class covers many shapes.
NONE_POSES = [
    ("relaxed hand, fingers loose", "luzna reka, palce swobodnie"),
    ("hand moving or waving", "reka w ruchu, machanie"),
    ("half-open hand", "pol-otwarta dlon"),
    ("pointing somewhere else", "wskazywanie gdzies indziej"),
    ("hand resting on mouse or keyboard", "reka na myszce lub klawiaturze"),
    ("hand turned sideways", "dlon obrocona bokiem"),
    ("any random shape that is not a gesture", "dowolny ksztalt, ktory nie jest gestem"),
    ("hand on its way to a gesture (transition)", "reka w drodze do gestu (przejscie)"),
]


class Frame:
    """One depth+colour pair plus a quick hand check (done on the raw, unmirrored depth)."""

    def __init__(self, depth, color, depth_ts, color_ts):
        # freenect's sync_get_* return views of a library buffer that is overwritten by the next
        # grab, so keep private copies (otherwise a whole burst ends up as the same frame)
        self.depth, self.color = np.array(depth, copy=True), np.array(color, copy=True)
        self.depth_ts, self.color_ts = depth_ts, color_ts
        self.t = time.time()
        res = preprocess(depth, "stretch", 0.0)
        self.found = res is not None
        self.bbox = res[1] if res else None
        self.near = res[2] if res else 0


def next_rep(out_dir, signer, gesture):
    """First free repetition number, so a second run never overwrites the first one."""
    folder = out_dir / signer / gesture
    taken = [
        int(m[1]) for f in folder.glob("r*_f0_depth.png") if (m := re.match(r"r(\d+)_", f.name))
    ]
    return max(taken, default=0) + 1


def put_fitted(img, text, org, color, scale, thickness, max_width):
    """cv2.putText that shrinks the text until it fits into max_width pixels."""
    while scale > 0.35 and cv2.getTextSize(text, FONT, scale, thickness)[0][0] > max_width:
        scale -= 0.05
    cv2.putText(img, text, org, FONT, scale, color, thickness)


def render(frame, title, subtitle, color, footer, ref=None):
    """Header with instructions, the mirrored colour image and the mirrored depth image."""
    col = cv2.cvtColor(np.ascontiguousarray(frame.color[:, ::-1]), cv2.COLOR_RGB2BGR)
    col = cv2.resize(col, (PANEL_W, PANEL_H))
    d = np.clip(frame.depth.astype(np.float32), 400, 2000)
    dep = cv2.applyColorMap((255 - (d - 400) / 1600 * 255).astype(np.uint8), cv2.COLORMAP_JET)
    dep[frame.depth == 0] = 0
    dep = cv2.resize(
        np.ascontiguousarray(dep[:, ::-1]), (PANEL_W, PANEL_H), interpolation=cv2.INTER_NEAREST
    )
    if frame.bbox:
        x, y, w, h = frame.bbox
        x = frame.depth.shape[1] - (x + w)  # the preview is mirrored
        sx, sy = PANEL_W / frame.depth.shape[1], PANEL_H / frame.depth.shape[0]
        p1, p2 = (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(col, p1, p2, GREEN, 2)
        cv2.rectangle(dep, p1, p2, GREEN, 2)
    head = np.zeros((150, 2 * PANEL_W, 3), np.uint8)
    room = 2 * PANEL_W - 160  # the right part of the header holds the gesture drawing
    put_fitted(head, title, (10, 50), color, 1.2, 2, room)
    for i, line in enumerate(subtitle.split("\n")):
        put_fitted(head, line, (10, 90 + 32 * i), WHITE, 0.75, 1, room)
    foot = np.zeros((34, 2 * PANEL_W, 3), np.uint8)
    cv2.putText(foot, footer, (10, 23), FONT, 0.55, WHITE, 1)
    if ref is not None:  # reference photo of the gesture, top right of the header
        head[5 : 5 + ref.shape[0], 2 * PANEL_W - ref.shape[1] - 5 : 2 * PANEL_W - 5] = ref
    return np.vstack([head, np.hstack([col, dep]), foot])


def save_burst(burst, out_dir, signer, gesture, rep, session):
    folder = out_dir / signer / gesture
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, fr in enumerate(burst):
        stem = f"r{rep:02d}_f{k}"
        cv2.imwrite(str(folder / f"{stem}_depth.png"), fr.depth.astype(np.uint16))
        cv2.imwrite(str(folder / f"{stem}_color.png"), cv2.cvtColor(fr.color, cv2.COLOR_RGB2BGR))
        rows.append(
            {
                "session": session,
                "signer": signer,
                "gesture": gesture,
                "rep": rep,
                "frame": k,
                "depth_file": (folder / f"{stem}_depth.png").relative_to(out_dir).as_posix(),
                "color_file": (folder / f"{stem}_color.png").relative_to(out_dir).as_posix(),
                "depth_ts": fr.depth_ts,
                "color_ts": fr.color_ts,
                "hand_found": int(fr.found),
                "near_mm": fr.near,
            }
        )
    manifest = out_dir / "manifest.csv"
    new = not manifest.exists()
    with open(manifest, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def load_refs(classes, ref_dir=PROJ / "assets" / "asl_ref", height=140):
    """One drawing per gesture (cut from an ASL chart), so that everybody holds it the same way."""
    refs = {}
    for g in classes:
        path = ref_dir / f"{g}.png"
        img = cv2.imread(str(path)) if path.exists() else None  # "none" has no drawing
        if img is not None:
            refs[g] = cv2.resize(img, (max(1, round(img.shape[1] * height / img.shape[0])), height))
    return refs


def what(gesture, rep):
    """What to show in this repetition, as (English, Polish)."""
    if gesture == "none":
        return NONE_POSES[(rep - 1) % len(NONE_POSES)]
    return f"gesture {gesture.upper()}", f"gest {gesture.upper()}"


def run(args, grab):
    """The whole recording session. `grab()` returns (depth_mm, rgb, depth_ts, color_ts) or None."""
    out_dir = args.out if args.out.is_absolute() else PROJ / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved = {g: 0 for g in args.classes}
    state = {"footer": "", "ref": None}
    refs = load_refs(args.classes)

    def poll(title, subtitle, color):
        while True:
            pair = grab()
            if pair is not None:
                break
            print("No signal from Kinect, waiting...")
            time.sleep(0.5)
        fr = Frame(*pair)
        hand = f"hand: yes, nearest {fr.near} mm" if fr.found else "hand: NO"
        ok, jpg = cv2.imencode(
            ".jpg", render(fr, title, subtitle, color, f"{state['footer']} | {hand}", state["ref"])
        )
        if ok:
            with LOCK:
                LATEST["jpg"] = jpg.tobytes()
        return fr

    def wait(seconds, status):
        end = time.time() + seconds
        while (left := end - time.time()) > 0:
            poll(*status(left))

    state["footer"] = "starting"
    wait(
        args.start_delay,
        lambda left: (
            "GET READY / PRZYGOTUJ SIE",
            f"recording starts in {left:.0f} s\nnagrywanie zacznie sie za {left:.0f} s",
            ORANGE,
        ),
    )
    for gesture in args.classes:
        hint_en, hint_pl = HINTS.get(
            gesture, (f"gesture {gesture.upper()}", f"gest {gesture.upper()}")
        )
        state["footer"] = f"next: {gesture.upper()}"
        state["ref"] = refs.get(gesture)
        wait(
            args.class_pause,
            lambda left, g=gesture, h=(hint_en, hint_pl): (
                f"NEXT / NASTEPNY: {g.upper()}",
                f"{h[0]} | starts in {left:.0f} s\n{h[1]} | start za {left:.0f} s",
                ORANGE,
            ),
        )
        first = next_rep(out_dir, args.signer, gesture)
        done, retries = 0, 0
        while done < args.reps:
            rep = first + done
            state["footer"] = (
                f"{gesture.upper()}  rep {done + 1}/{args.reps}  saved frames: {saved[gesture]}"
            )
            en, pl = what(gesture, rep)
            wait(
                args.pause,
                lambda left, g=gesture, en=en, pl=pl: (
                    ("REST / ODLOZ REKE", f"{en} in {left:.0f} s\n{pl} za {left:.0f} s", RED)
                    if left > args.prep
                    else (
                        f"FORM GESTURE / UKLADAJ GEST {g.upper()}",
                        f"{en}, hold it in {left:.0f} s\n{pl}, trzymaj za {left:.0f} s",
                        ORANGE,
                    )
                ),
            )
            burst, t0 = [], time.time()
            for k in range(args.frames):
                while True:
                    fr = poll(
                        f"HOLD / TRZYMAJ {gesture.upper()}!",
                        f"frame {k + 1}/{args.frames}\nklatka {k + 1}/{args.frames}",
                        GREEN,
                    )
                    if fr.t >= t0 + k * args.interval:
                        break
                burst.append(fr)

            found = sum(f.found for f in burst)
            if gesture != "none" and found < (args.frames + 1) // 2 and retries < args.max_retries:
                retries += 1
                wait(
                    1.5,
                    lambda left: (
                        "NO HAND / BRAK DLONI",
                        "this repetition is repeated\nto powtorzenie zostanie powtorzone",
                        RED,
                    ),
                )
                continue
            save_burst(burst, out_dir, args.signer, gesture, rep, session)
            saved[gesture] += len(burst)
            done, retries = done + 1, 0

    print("Saved frames:", saved, "->", out_dir)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--signer", required=True, help="short id of the person, e.g. M")
    parser.add_argument(
        "--reps", type=int, required=True, help="repetitions per gesture in this run"
    )
    parser.add_argument("--classes", nargs="+", default=["a", "b", "l", "v", "f", "y", "d", "none"])
    parser.add_argument("--frames", type=int, default=5, help="frames in one burst")
    parser.add_argument(
        "--interval", type=float, default=0.5, help="seconds between frames in a burst"
    )
    parser.add_argument("--pause", type=float, default=3.0, help="rest before each burst [s]")
    parser.add_argument(
        "--prep", type=float, default=1.5, help="last seconds of the rest: form the gesture"
    )
    parser.add_argument(
        "--start-delay", type=float, default=10.0, help="buffer before the first gesture [s]"
    )
    parser.add_argument("--class-pause", type=float, default=8.0, help="break between gestures [s]")
    parser.add_argument(
        "--max-retries", type=int, default=3, help="repeats of a burst without a hand"
    )
    parser.add_argument("--out", type=Path, default=Path("data/own"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    import freenect  # imported here, so the module can be tested without a Kinect

    def grab():
        try:
            d = freenect.sync_get_depth(format=freenect.DEPTH_REGISTERED)
            c = freenect.sync_get_video(format=freenect.VIDEO_RGB)
        except Exception:  # noqa: BLE001 - libfreenect raises a plain Exception
            return None
        if d is None or c is None:
            return None
        return d[0], c[0], d[1], c[1]

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    total = args.reps * args.frames * len(args.classes)
    secs = args.start_delay + len(args.classes) * (
        args.class_pause + args.reps * (args.pause + args.frames * args.interval)
    )
    print(
        f"Preview: http://localhost:{args.port} | about {secs / 60:.0f} min, {total} frames (Ctrl+C to stop)"
    )
    try:
        run(args, grab)
    except KeyboardInterrupt:
        print("Stopped. Everything saved so far is in the manifest.")
    finally:
        freenect.sync_stop()
        server.shutdown()


if __name__ == "__main__":
    main()
