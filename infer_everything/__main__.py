"""Command line entry point.

    uv run infer-everything                 # default webcam
    uv run infer-everything --source 1      # another camera
    uv run infer-everything --source clip.mp4 --save out.mp4
    uv run infer-everything --source photo.jpg --headless --save out.jpg --report
"""

from __future__ import annotations

import os

# A few VOLO operators have no Metal kernel. Let them fall back to the CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Fewer log lines from OpenCV, MediaPipe and Hugging Face.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import argparse
import contextlib
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import cv2

from .paths import MODELS_DIR
from .pipeline import ALL_HEADS

warnings.filterwarnings("ignore", category=FutureWarning)  # torch.jit.script inside timm

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CAMERA_WAIT = 20.0  # seconds to wait for the user to answer the macOS camera dialog

CAMERA_HELP = """Could not open camera {index}.

macOS grants camera access per app, to the app that started this command.
- Start it from Terminal.app or iTerm, or double-click run.command in Finder.
  macOS then asks once whether Terminal may use the camera. Click Allow.
- Apps that run commands for you (editors, the Claude app) may be unable to ask
  for camera access. In that case no dialog appears at all.
- If you clicked "Don't Allow" earlier, switch the terminal on under
  System Settings > Privacy & Security > Camera, then restart the terminal."""


@contextlib.contextmanager
def quiet_native_stderr(enabled: bool = True):
    """Hide the log lines that C++ libraries (MediaPipe, LiteRT, OpenCV) write straight to
    stderr. The captured text is printed after all if the block raises."""
    if not enabled:
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    tmp = tempfile.TemporaryFile()
    os.dup2(tmp.fileno(), 2)
    ok = False
    try:
        yield
        ok = True
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        if not ok:
            tmp.seek(0)
            sys.stderr.write(tmp.read().decode(errors="replace"))
        tmp.close()


class Source:
    """Camera, video file or still image. read() returns (ok, frame, time in seconds).
    Video and image sources use their own clock, so results do not depend on speed."""

    def __init__(self, spec: str, width: int, height: int, image_frames: int):
        self.kind, self.index = "camera", 0
        self.image = None
        if spec.isdigit():
            # The first attempt makes macOS show its permission dialog. OpenCV does not wait
            # for the answer, so ensure_open() tries again after the models have loaded.
            self.camera_index, self.width, self.height = int(spec), width, height
            self.cap = self._open_camera()
            self.t0 = time.monotonic()
        elif Path(spec).suffix.lower() in IMAGE_SUFFIXES:
            self.kind = "image"
            self.image = cv2.imread(spec)
            if self.image is None:
                sys.exit(f"Could not read image {spec}")
            self.image_frames = image_frames
            self.fps = 15.0
        else:
            self.kind = "video"
            self.cap = cv2.VideoCapture(spec)
            if not self.cap.isOpened():
                sys.exit(f"Could not open video {spec}")
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

    def _open_camera(self):
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return cap

    def ensure_open(self, timeout: float = CAMERA_WAIT) -> None:
        """Retry the camera while the user answers the permission dialog."""
        if self.kind != "camera" or self.cap is not None:
            return
        print(f"Waiting up to {timeout:.0f} s for camera access. If macOS shows a dialog, click Allow.", flush=True)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(1.0)
            with quiet_native_stderr():  # OpenCV repeats "not authorized" on every attempt
                self.cap = self._open_camera()
            if self.cap is not None:
                self.t0 = time.monotonic()
                return
        sys.exit(CAMERA_HELP.format(index=self.camera_index))

    def read(self):
        if self.kind == "image":
            if self.index >= self.image_frames:
                return False, None, 0.0
            t = self.index / self.fps
            self.index += 1
            return True, self.image.copy(), t
        ok, frame = self.cap.read()
        if not ok:
            return False, None, 0.0
        t = time.monotonic() - self.t0 if self.kind == "camera" else self.index / self.fps
        self.index += 1
        return True, frame, t

    @property
    def output_fps(self) -> float:
        return 30.0 if self.kind == "camera" else self.fps

    def release(self):
        if self.image is None and self.cap is not None:
            self.cap.release()


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="infer-everything", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="camera index, video file or image (default: camera 0)")
    p.add_argument("--width", type=int, default=1280, help="requested camera width")
    p.add_argument("--height", type=int, default=720, help="requested camera height")
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p.add_argument("--pose-model", default="yolo11s-pose.pt", help="YOLO pose weights inside ./models")
    p.add_argument("--imgsz", type=int, default=640, help="inference size of the pose model")
    p.add_argument("--off", nargs="*", default=[], choices=ALL_HEADS, metavar="HEAD",
                   help=f"switch models off: {' '.join(ALL_HEADS)}")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the camera image")
    p.add_argument("--save", help="write the annotated result (.mp4 for video, .jpg/.png for an image)")
    p.add_argument("--headless", action="store_true", help="no window")
    p.add_argument("--max-frames", type=int, default=0, help="stop after this many frames")
    p.add_argument("--image-frames", type=int, default=24, help="frames to run on a still image")
    p.add_argument("--threaded", choices=["auto", "on", "off"], default="auto",
                   help="run the attribute models in a worker thread (auto: only for cameras)")
    p.add_argument("--log", help="append one JSON line per person per second to this file")
    p.add_argument("--report", action="store_true", help="print a JSON summary per person at the end")
    p.add_argument("--verbose", action="store_true", help="show the log output of the libraries while loading")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if not (MODELS_DIR / "face_landmarker.task").exists():
        sys.exit("Models are missing. Run:  uv run python -m infer_everything.download")

    from .overlay import draw
    from .pipeline import Pipeline
    from .util import pick_device

    device = pick_device(args.device)
    threaded = args.threaded == "on" or (args.threaded == "auto" and args.source.isdigit())
    # Open the source first, so the macOS camera dialog appears while the models load.
    source = Source(args.source, args.width, args.height, args.image_frames)
    print(f"Loading models on {device} ...", flush=True)
    with quiet_native_stderr(not args.verbose):
        pipeline = Pipeline(
            device,
            heads=set(ALL_HEADS) - set(args.off),
            pose_model=args.pose_model,
            imgsz=args.imgsz,
            threaded=threaded,
        )
    print("  " + "  ".join(f"{k} {v:.1f}s" for k, v in pipeline.load_seconds.items()), flush=True)
    source.ensure_open()
    mirror = source.kind == "camera" and not args.no_mirror
    show = {"pose": True, "mesh": False, "bmi": True, "ethnicity": True, "timing": False, "help": not args.headless}
    window = None if args.headless else "InferEverything"
    if window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    writer, last_vis, log_file, last_log = None, None, None, -1.0
    if args.log:
        log_file = open(args.log, "a")
    fps, t_prev, frames, now = 0.0, time.perf_counter(), 0, 0.0

    try:
        while True:
            ok, frame, t_frame = source.read()
            if not ok:
                break
            now = t_frame
            if mirror:
                frame = cv2.flip(frame, 1)
            tracks = pipeline.process(frame, now)

            t_now = time.perf_counter()
            dt, t_prev = t_now - t_prev, t_now
            fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 / max(dt, 1e-6)
            last_vis = draw(frame, tracks, pipeline, now, fps, show)

            if args.save and source.kind != "image":
                if writer is None:
                    h, w = last_vis.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), source.output_fps, (w, h))
                writer.write(last_vis)
            if log_file and now - last_log >= 1.0:
                last_log = now
                for t in tracks:
                    log_file.write(json.dumps({"t": round(now, 2), **t.summary(now)}) + "\n")
                log_file.flush()

            frames += 1
            if window:
                cv2.imshow(window, last_vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                toggles = {ord("p"): "pose", ord("m"): "mesh", ord("b"): "bmi", ord("e"): "ethnicity",
                           ord("t"): "timing", ord("h"): "help"}
                if key in toggles:
                    show[toggles[key]] = not show[toggles[key]]
                elif key == ord("s"):
                    name = f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(name, last_vis)
                    print(f"saved {name}", flush=True)
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        with quiet_native_stderr(not args.verbose):  # MediaPipe logs its teardown
            pipeline.close()
        source.release()
        if writer is not None:
            writer.release()
        if log_file:
            log_file.close()
        if window:
            cv2.destroyAllWindows()

    if args.save and source.kind == "image" and last_vis is not None:
        cv2.imwrite(args.save, last_vis)
    if args.save:
        print(f"wrote {args.save}")
    print(f"{frames} frames, {fps:.1f} fps at the end" + (f", attribute steps {pipeline.worker_rate:.1f}/s" if threaded else ""))
    print("  " + "  ".join(f"{k} {v:.1f}ms" for k, v in sorted(pipeline.timing.items())))
    if args.report:
        for track in pipeline.store.tracks.values():
            print(json.dumps(track.summary(now)))


if __name__ == "__main__":
    main()
