"""Mouse control with hand gestures"""

import argparse
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
from eval_data import load_model
from evdev import AbsInfo, UInput
from evdev import ecodes as e
from live_kinect import LATEST, LOCK, Handler, preprocess

from hand_gestures.control import Controller


ABS_MAX = 65535
ROOT = Path(__file__).resolve().parent.parent


class VirtualMouse:
    """Absolute pointer: (0,0) is top left corner of screen, (1, 1) is bottom right"""

    def __init__(self):
        axis = AbsInfo(value=0, min=0, max=ABS_MAX, fuzz=0, flat=0, resolution=0)
        capabilities = {
            e.EV_KEY: [e.BTN_LEFT],
            e.EV_ABS: [(e.ABS_X, axis), (e.ABS_Y, axis)],
        }
        self.device = UInput(capabilities, name="gestude-mouse")
        time.sleep(1.0)  # wait for system

    def move(self, x, y):
        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)
        self.device.write(e.EV_ABS, e.ABS_X, int(x * ABS_MAX))
        self.device.write(e.EV_ABS, e.ABS_Y, int(y * ABS_MAX))
        self.device.syn()

    def click(self):
        self.device.write(e.EV_KEY, e.BTN_LEFT, 1)
        self.device.syn()
        time.sleep(0.02)
        self.device.write(e.EV_KEY, e.BTN_LEFT, 0)
        self.device.syn()

    def close(self):
        self.device.close()


def latest_run():
    """The newest experiment folder that holds trained model"""
    runs = [d for d in (ROOT / "experiments").iterdir() if (d / "best_model.pt").exists()]
    return max(runs)


def fingertip(crop, bbox):
    """The topmost point of hand, in pixels of the camera frame"""
    x, y, w, h = bbox
    rows, cols = np.nonzero(crop)
    top = rows.min()
    middle = np.median(cols[rows <= top + 2])
    px = x + (middle + 0.5) * w / crop.shape[1]
    py = y + (top + 0.5) * h / crop.shape[0]
    return float(px), float(py)


class Recognizer:
    """Turns one depth frame into a gesture name and fingertip position"""

    def __init__(self, run_dir):
        self.model, class_mapping, self.scale = load_model(run_dir)
        self.names = {index: name for name, index in class_mapping.items()}

    def recognize(self, depth):
        """depth: mirrored(thets the defoult output from kinect for some reason) frame in mm. Return (name, confidence, point)"""
        result = preprocess(depth, "stretch", 0.0)
        if result is None:
            return None, 0.0, None
        crop, bbox, _ = result
        tensor = torch.from_numpy(crop.astype(np.float32) / self.scale)[None, None]
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0]
        index = int(probs.argmax())

        return self.names[index], float(probs[index]), fingertip(crop, bbox)


def draw_preview(depth, point, label, confidence, controller, cursor):
    """The picture shown in the browser."""
    image = cv2.cvtColor((np.clip(depth, 0, 2000) / 8).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    frame = controller.frame
    if frame is not None:
        top_left = (int(frame.left), int(frame.top))
        bottom_right = (int(frame.left + frame.width), int(frame.top + frame.height))
        cv2.rectangle(image, top_left, bottom_right, (0, 255, 0), 2)
    if point is not None:
        cv2.circle(image, (int(point[0]), int(point[1])), 6, (0, 0, 255), -1)
    state = "ACTIVE" if controller.active else "SLEEPING (hold Y)"
    cv2.putText(image, f"{state} | {label} {confidence:.2f}", (10, 30), 0, 0.8, (0, 255, 255), 2)
    if cursor is not None:
        text = f"cursor {cursor[0]:.2f} {cursor[1]:.2f}"
        cv2.putText(image, text, (10, 60), 0, 0.8, (0, 255, 0), 2)
    return image


def start_preview(port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Preview: http://localhost:{port}  (Ctrl+C to quit)")
    return server


def main():
    import freenect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--move", action="store_true", help="really move the cursor")
    parser.add_argument("--run-dir", type=Path, help="model folder (default: the newest)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    run_dir = args.run_dir or latest_run()
    print("model:", run_dir.name)
    recognizer = Recognizer(run_dir)
    controller = Controller()
    mouse = VirtualMouse() if args.move else None
    server = start_preview(args.port)

    try:
        while True:
            result = freenect.sync_get_depth(format=freenect.DEPTH_MM)
            if result is None:
                print("No signal from kinect")
                time.sleep(0.5)
                continue
            depth = np.ascontiguousarray(result[0][:, ::-1])  # MIRROR
            label, confidence, point = recognizer.recognize(depth)
            cursor = controller.update(label, point, time.monotonic())
            if mouse is not None and cursor is not None:
                mouse.move(*cursor)
            if controller.clicked:
                print("CLICK")
                if mouse is not None:
                    mouse.click()
            image = draw_preview(depth, point, label, confidence, controller, cursor)
            ok, jpg = cv2.imencode(".jpg", image)
            if ok:
                with LOCK:
                    LATEST["jpg"] = jpg.tobytes()
    except KeyboardInterrupt:
        pass
    finally:
        freenect.sync_stop()
        server.shutdown()
        if mouse is not None:
            mouse.close()


if __name__ == "__main__":
    main()
