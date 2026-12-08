"""Webcam demo: the full LiteMatte pipeline with background blur or replacement.

Keys: q/Esc quit, m toggle camera/mask panels, b toggle blur/image background, r reset.

Examples:
  python -m litematte.cli.demo
  python -m litematte.cli.demo --camera 1 --background beach.jpg --weights runs/finetune/last.pt
"""

import argparse
import threading
import time

import cv2
import numpy as np
import torch

from litematte import load_pretrained
from litematte.compositor import composite, upscale
from litematte.pipeline import FramePipeline

WINDOW = "LiteMatte"


class LatestFrame:
    """Reads the camera on a background thread so each iteration gets the newest frame."""

    def __init__(self, cap):
        self.cap, self.frame, self.running = cap, None, True
        self.cond = threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            ok, frame = self.cap.read()
            with self.cond:
                self.frame = frame if ok else None
                self.running = ok
                self.cond.notify()

    def read(self):
        with self.cond:
            self.cond.wait_for(lambda: self.frame is not None or not self.running)
            frame, self.frame = self.frame, None
        return frame

    def stop(self):
        self.running = False


def open_camera(index, width, height, fps):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {index}")
    if fps > 0 and not cap.set(cv2.CAP_PROP_FPS, fps):
        print(f"warning: camera did not accept {fps:g} FPS")
    return cap


def main(weights, camera, width, height, fps, background, device):
    """Run the webcam loop until the window is closed."""
    pipeline = FramePipeline(load_pretrained(weights), device)
    cap = open_camera(camera, width, height, fps)
    image = cv2.cvtColor(cv2.imread(background), cv2.COLOR_BGR2RGB) if background else None
    use_image = image is not None
    frames = LatestFrame(cap)
    show_mask, measured_fps, model_ms, last = False, 0.0, 0.0, time.perf_counter()

    while True:
        bgr = frames.read()
        if bgr is None:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        mask, (gw, gh) = pipeline(rgb)
        model_ms = 0.9 * model_ms + 0.1 * (time.perf_counter() - t0) * 1000
        comp = composite(rgb, mask, image if use_image else None, device)
        panels = [comp]
        if show_mask:
            alpha = upscale(mask, w, h, device)[0, 0].to(torch.uint8).cpu().numpy()
            panels = [rgb, np.repeat(alpha[..., None], 3, -1), comp]
        view = np.ascontiguousarray(np.concatenate(panels, 1)[..., ::-1])
        if show_mask and h > 360:
            view = cv2.resize(view, (view.shape[1] * 360 // h, 360), interpolation=cv2.INTER_AREA)
        now = time.perf_counter()
        measured_fps = 0.9 * measured_fps + 0.1 / max(now - last, 1e-6)
        last = now
        status = f"{measured_fps:.1f} fps  {model_ms:.1f} ms  {w}x{h} > {gw}x{gh}  ROI {pipeline.state}  {device}"
        cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("m"):
            show_mask = not show_mask
        if key == ord("b") and image is not None:
            use_image = not use_image
        if key == ord("r"):
            pipeline.reset()

    frames.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", help="weights or training checkpoint (default: model/litematte.pt)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=float, default=30, help="requested capture rate, 0 to leave unchanged")
    parser.add_argument("--background", help="replacement image (default: blur)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    main(
        weights=args.weights,
        camera=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        background=args.background,
        device=args.device,
    )
