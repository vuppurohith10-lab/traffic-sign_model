#!/usr/bin/env python3
"""Traffic sign detection using the exported YOLO26s TFLite model.

Runs natively on QNX (via QnxCamera / libcamapi + tflite_runtime) as well as on
Linux for image/video/webcam testing. Uses a compact resizable 640x480 window
with preserved aspect ratio and a decoupled capture/inference pipeline to
minimize frame drops. Atomically writes the latest detection output to a
dedicated JSON file (and latest.txt) for downstream V2V networking, while
appending historical detections to detection_log.txt.
"""

from __future__ import annotations

import argparse
import ctypes as c
import json
import os
import platform
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow.lite as tflite

        Interpreter = tflite.Interpreter


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR / "YOLO26s_Traffic_Signs" / "best.tflite"
DEFAULT_LABELS = SCRIPT_DIR / "YOLO26s_Traffic_Signs" / "labels.txt"
DEFAULT_LATEST_JSON = SCRIPT_DIR / "latest_detection.json"
DEFAULT_LATEST_TXT = SCRIPT_DIR / "latest.txt"
DEFAULT_LOG_FILE = SCRIPT_DIR / "detection_log.txt"

WINDOW_NAME = "Traffic Sign Detection"
DEFAULT_DISPLAY_WIDTH = 640
DEFAULT_DISPLAY_HEIGHT = 480

DEFAULT_CLASS_NAMES = [
    "speed_limit",
    "pedestrian_crossing",
    "no_entry",
    "speed_bump",
    "stop",
]

ACTION_RULES: dict[str, tuple[str, int | None]] = {
    "speed_limit": ("set_speed", 30),
    "pedestrian_crossing": ("notify_only", None),
    "no_entry": ("stop_or_reroute", 0),
    "speed_bump": ("reduce_speed", 20),
    "stop": ("stop", 0),
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def default_num_threads() -> int:
    """Leave one CPU core free on 4-core edge boards to avoid camera/GUI frame drops."""
    if platform.system() == "QNX" or platform.machine().startswith(("arm", "aarch64")):
        return 3
    return 4


def is_live_camera_source(source: str | None) -> bool:
    """Return True if source refers to a live camera rather than an image/video file."""
    return source is None or source.isdigit()


def compute_fit_size(src_w: int, src_h: int, max_w: int, max_h: int) -> tuple[int, int]:
    """Compute (w, h) fitting inside (max_w, max_h) while preserving aspect ratio."""
    if src_w <= 0 or src_h <= 0 or max_w <= 0 or max_h <= 0:
        return max(1, max_w), max(1, max_h)
    scale = min(max_w / src_w, max_h / src_h)
    return max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))


def load_labels(labels_path: Path) -> list[str]:
    """Load class names from labels.txt, falling back to the 5 trained classes."""
    if labels_path.exists():
        lines = [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            return lines
    return list(DEFAULT_CLASS_NAMES)


def atomic_write_text(path: Path, content: str, sync: bool = False) -> None:
    """Write text atomically via a temporary file + os.replace for safe V2V reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        if sync:
            os.fsync(f.fileno())
    os.replace(tmp_path, path)


def letterbox(
    img_rgb: np.ndarray,
    new_shape: tuple[int, int],
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad an RGB image to new_shape (H, W) preserving aspect ratio."""
    h, w = img_rgb.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    interp = cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=interp)

    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (pad_w, pad_h)


class YoloTFLiteDetector:
    """TFLite wrapper for YOLO26s detection models."""

    def __init__(self, model_path: Path, class_names: list[str], num_threads: int = 4) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"TFLite model not found: {model_path}")
        self.class_names = class_names
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.in_det = self.interpreter.get_input_details()[0]
        self.out_det = self.interpreter.get_output_details()[0]

        shape = tuple(int(d) for d in self.in_det["shape"])
        if len(shape) != 4:
            raise RuntimeError(f"Unexpected input tensor shape: {shape}")
        if shape[1] == 3:
            self.nchw = True
            self.input_h, self.input_w = int(shape[2]), int(shape[3])
        else:
            self.nchw = False
            self.input_h, self.input_w = int(shape[1]), int(shape[2])

        # Preallocate input normalization buffers to avoid per-frame allocations.
        self._input_buf = np.empty(shape, dtype=np.float32)
        self._float_hwc = np.empty((self.input_h, self.input_w, 3), dtype=np.float32)
        self._inv_255 = np.float32(1.0 / 255.0)

    def predict(
        self,
        img_rgb: np.ndarray,
        conf_thresh: float = 0.5,
        iou_thresh: float = 0.45,
        min_area: float = 0.0,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run inference on an RGB image and return NMS-filtered detections."""
        orig_h, orig_w = img_rgb.shape[:2]
        padded, scale, (pad_w, pad_h) = letterbox(img_rgb, (self.input_h, self.input_w))
        np.multiply(padded, self._inv_255, out=self._float_hwc, casting="unsafe")
        if self.nchw:
            self._input_buf[0] = self._float_hwc.transpose(2, 0, 1)
        else:
            self._input_buf[0] = self._float_hwc

        t0 = time.monotonic()
        self.interpreter.set_tensor(self.in_det["index"], self._input_buf)
        self.interpreter.invoke()
        infer_ms = (time.monotonic() - t0) * 1000.0

        raw = self.interpreter.get_tensor(self.out_det["index"])[0]
        num_cls = len(self.class_names)
        if raw.shape[0] != 4 + num_cls and raw.shape[1] == 4 + num_cls:
            raw = raw.T

        boxes_xywh = raw[:4, :]
        cls_scores = raw[4:, :]
        class_ids = np.argmax(cls_scores, axis=0)
        confidences = np.max(cls_scores, axis=0)

        mask = confidences >= conf_thresh
        if not np.any(mask):
            return [], infer_ms

        boxes_xywh = boxes_xywh[:, mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        # YOLO TFLite exports normalize coordinates to [0, 1] relative to input size.
        normalized = float(np.max(boxes_xywh)) <= 2.0
        cx = boxes_xywh[0] * (self.input_w if normalized else 1.0)
        cy = boxes_xywh[1] * (self.input_h if normalized else 1.0)
        bw = boxes_xywh[2] * (self.input_w if normalized else 1.0)
        bh = boxes_xywh[3] * (self.input_h if normalized else 1.0)

        nms_boxes = np.stack([cx - bw / 2.0, cy - bh / 2.0, bw, bh], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(), conf_thresh, iou_thresh)
        if len(indices) == 0:
            return [], infer_ms

        detections: list[dict[str, Any]] = []
        for idx in np.array(indices).flatten():
            x, y, w, h = nms_boxes[int(idx)]
            x1 = max(0, min(orig_w, int(round((x - pad_w) / scale))))
            y1 = max(0, min(orig_h, int(round((y - pad_h) / scale))))
            x2 = max(0, min(orig_w, int(round((x + w - pad_w) / scale))))
            y2 = max(0, min(orig_h, int(round((y + h - pad_h) / scale))))
            area = (x2 - x1) * (y2 - y1)
            if area < min_area:
                continue

            cid = int(class_ids[int(idx)])
            label = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            detections.append(
                {
                    "label": label,
                    "class_id": cid,
                    "confidence": round(float(confidences[int(idx)]), 4),
                    "bbox_xyxy": [x1, y1, x2, y2],
                }
            )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections, infer_ms


def write_outputs(
    detections: list[dict[str, Any]],
    infer_ms: float,
    latest_json_path: Path,
    latest_txt_path: Path,
    log_file_path: Path,
) -> None:
    """Persist the latest detection atomically for V2V and append to history log."""
    top = detections[0]
    label = top["label"]
    action, target_speed = ACTION_RULES.get(label, ("notify_only", None))
    now = time.time()
    iso_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))

    payload = {
        "label": label,
        "class_id": top["class_id"],
        "confidence": top["confidence"],
        "action": action,
        "target_speed": target_speed,
        "bbox_xyxy": top["bbox_xyxy"],
        "all_detections": detections,
        "inference_ms": round(infer_ms, 1),
        "timestamp": round(now, 3),
        "iso_time": iso_time,
    }
    atomic_write_text(latest_json_path, json.dumps(payload, indent=2) + "\n")

    log_line = (
        f"{iso_time} | {label} | Conf:{round(top['confidence'], 2)} | "
        f"Action:{action} | Speed:{target_speed}\n"
    )
    atomic_write_text(latest_txt_path, log_line)

    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file_path, "a", encoding="utf-8") as f:
        f.write(log_line)

    print(f"DETECTION: {log_line.strip()} ({infer_ms:.1f}ms)", flush=True)


def draw_detections(
    frame_rgb: np.ndarray,
    detections: list[dict[str, Any]],
    infer_ms: float,
    latest_summary: str | None = None,
    cam_fps: float | None = None,
    max_width: int = DEFAULT_DISPLAY_WIDTH,
    max_height: int = DEFAULT_DISPLAY_HEIGHT,
) -> np.ndarray:
    """Resize oversized frames to display bounds (preserving aspect) and draw HUD + boxes."""
    orig_h, orig_w = frame_rgb.shape[:2]
    if max_width > 0 and max_height > 0 and (orig_w > max_width or orig_h > max_height):
        disp_w, disp_h = compute_fit_size(orig_w, orig_h, max_width, max_height)
        out = cv2.resize(frame_rgb, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
        sx = disp_w / orig_w
        sy = disp_h / orig_h
    else:
        out = frame_rgb.copy()
        disp_w, disp_h = orig_w, orig_h
        sx = sy = 1.0

    # Top HUD bar
    cv2.rectangle(out, (0, 0), (disp_w, 32), (20, 20, 20), -1)
    parts = []
    if cam_fps is not None and cam_fps > 0:
        parts.append(f"Cam: {cam_fps:.1f}fps")
    parts.append(f"Infer: {infer_ms:.0f}ms" if infer_ms > 0 else "Infer: --")
    parts.append(f"Signs: {len(detections)}")
    if latest_summary:
        parts.append(f"V2V: {latest_summary}")
    hud = " | ".join(parts)
    cv2.putText(out, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    for det in detections:
        ox1, oy1, ox2, oy2 = det["bbox_xyxy"]
        x1 = int(round(ox1 * sx))
        y1 = int(round(oy1 * sy))
        x2 = int(round(ox2 * sx))
        y2 = int(round(oy2 * sy))
        text = f"{det['label']} {det['confidence']:.0%}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 230, 80), 2)
        cv2.putText(
            out,
            text,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 230, 80),
            2,
            cv2.LINE_AA,
        )
    return out


class _SDLRect(c.Structure):
    _fields_ = [("x", c.c_int), ("y", c.c_int), ("w", c.c_int), ("h", c.c_int)]


class _SDLDisplayMode(c.Structure):
    _fields_ = [
        ("format", c.c_uint32),
        ("w", c.c_int),
        ("h", c.c_int),
        ("refresh_rate", c.c_int),
        ("driverdata", c.c_void_p),
    ]


class QnxSdlDisplay:
    """Direct libSDL2 display backend for QNX Screen with aspect-preserving resize."""

    SDL_INIT_VIDEO = 0x00000020
    SDL_WINDOWPOS_CENTERED = 0x2FFF0000
    SDL_WINDOW_SHOWN = 0x00000004
    SDL_WINDOW_RESIZABLE = 0x00000020
    SDL_RENDERER_SOFTWARE = 0x00000001
    SDL_RENDERER_ACCELERATED = 0x00000002
    SDL_PIXELFORMAT_RGB24 = 0x17101803
    SDL_TEXTUREACCESS_STREAMING = 1
    SDL_QUIT = 0x100
    SDL_WINDOWEVENT = 0x200
    SDL_WINDOWEVENT_RESIZED = 5
    SDL_WINDOWEVENT_SIZE_CHANGED = 6
    SDL_KEYDOWN = 0x300

    def __init__(
        self,
        width: int = DEFAULT_DISPLAY_WIDTH,
        height: int = DEFAULT_DISPLAY_HEIGHT,
        title: bytes = b"QNX Traffic Sign Detection",
    ) -> None:
        self.win_width = width
        self.win_height = height
        self._tex_w = 0
        self._tex_h = 0
        self.texture = None
        os.environ.setdefault("SDL_VIDEODRIVER", "qnx")
        self.sdl = c.CDLL("/usr/lib/libSDL2-2.0.so.0")
        self._bind()

        if self.sdl.SDL_Init(self.SDL_INIT_VIDEO) != 0:
            raise RuntimeError(f"SDL_Init failed: {self._err()}")
        self._initialized = True

        # Ensure initial window fits comfortably on smaller QNX screens (e.g. 800x480).
        mode = _SDLDisplayMode()
        if self.sdl.SDL_GetCurrentDisplayMode(0, c.byref(mode)) == 0 and mode.w > 0 and mode.h > 0:
            max_w = max(320, int(mode.w * 0.75))
            max_h = max(240, int(mode.h * 0.75))
            if width > max_w or height > max_h:
                width, height = compute_fit_size(width, height, max_w, max_h)
            pos_x = max(0, (mode.w - width) // 2)
            pos_y = max(0, (mode.h - height) // 2)
            print(f"QNX display mode: {mode.w}x{mode.h} -> window {width}x{height}", flush=True)
        else:
            pos_x = self.SDL_WINDOWPOS_CENTERED
            pos_y = self.SDL_WINDOWPOS_CENTERED

        self.window = self.sdl.SDL_CreateWindow(
            title,
            pos_x,
            pos_y,
            width,
            height,
            self.SDL_WINDOW_SHOWN | self.SDL_WINDOW_RESIZABLE,
        )
        if not self.window:
            self.close()
            raise RuntimeError(f"SDL_CreateWindow failed: {self._err()}")

        self.sdl.SDL_SetWindowSize(self.window, width, height)
        self.sdl.SDL_SetWindowPosition(self.window, pos_x, pos_y)
        self._sync_window_size()

        self.renderer = self.sdl.SDL_CreateRenderer(self.window, -1, self.SDL_RENDERER_ACCELERATED)
        if not self.renderer:
            self.renderer = self.sdl.SDL_CreateRenderer(self.window, -1, self.SDL_RENDERER_SOFTWARE)
        if not self.renderer:
            self.close()
            raise RuntimeError(f"SDL_CreateRenderer failed: {self._err()}")

        self.sdl.SDL_SetRenderDrawColor(self.renderer, 0, 0, 0, 255)
        self._event_buf = (c.c_uint8 * 64)()

    def _bind(self) -> None:
        s = self.sdl
        s.SDL_GetError.restype = c.c_char_p
        s.SDL_Init.argtypes = [c.c_uint32]
        s.SDL_Init.restype = c.c_int
        s.SDL_Quit.argtypes = []
        s.SDL_Quit.restype = None
        s.SDL_GetCurrentDisplayMode.argtypes = [c.c_int, c.POINTER(_SDLDisplayMode)]
        s.SDL_GetCurrentDisplayMode.restype = c.c_int
        s.SDL_CreateWindow.argtypes = [c.c_char_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_uint32]
        s.SDL_CreateWindow.restype = c.c_void_p
        s.SDL_DestroyWindow.argtypes = [c.c_void_p]
        s.SDL_DestroyWindow.restype = None
        s.SDL_SetWindowSize.argtypes = [c.c_void_p, c.c_int, c.c_int]
        s.SDL_SetWindowSize.restype = None
        s.SDL_SetWindowPosition.argtypes = [c.c_void_p, c.c_int, c.c_int]
        s.SDL_SetWindowPosition.restype = None
        s.SDL_GetWindowSize.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_int)]
        s.SDL_GetWindowSize.restype = None
        s.SDL_CreateRenderer.argtypes = [c.c_void_p, c.c_int, c.c_uint32]
        s.SDL_CreateRenderer.restype = c.c_void_p
        s.SDL_DestroyRenderer.argtypes = [c.c_void_p]
        s.SDL_DestroyRenderer.restype = None
        s.SDL_GetRendererOutputSize.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_int)]
        s.SDL_GetRendererOutputSize.restype = c.c_int
        s.SDL_SetRenderDrawColor.argtypes = [c.c_void_p, c.c_uint8, c.c_uint8, c.c_uint8, c.c_uint8]
        s.SDL_SetRenderDrawColor.restype = c.c_int
        s.SDL_CreateTexture.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_int, c.c_int]
        s.SDL_CreateTexture.restype = c.c_void_p
        s.SDL_DestroyTexture.argtypes = [c.c_void_p]
        s.SDL_DestroyTexture.restype = None
        s.SDL_UpdateTexture.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int]
        s.SDL_UpdateTexture.restype = c.c_int
        s.SDL_RenderClear.argtypes = [c.c_void_p]
        s.SDL_RenderClear.restype = c.c_int
        s.SDL_RenderCopy.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]
        s.SDL_RenderCopy.restype = c.c_int
        s.SDL_RenderPresent.argtypes = [c.c_void_p]
        s.SDL_RenderPresent.restype = None
        s.SDL_PollEvent.argtypes = [c.c_void_p]
        s.SDL_PollEvent.restype = c.c_int

    def _sync_window_size(self) -> None:
        w_val, h_val = c.c_int(), c.c_int()
        self.sdl.SDL_GetWindowSize(self.window, c.byref(w_val), c.byref(h_val))
        if w_val.value > 0 and h_val.value > 0:
            self.win_width = w_val.value
            self.win_height = h_val.value

    def _err(self) -> str:
        msg = self.sdl.SDL_GetError()
        return msg.decode(errors="replace") if msg else ""

    def _ensure_texture(self, width: int, height: int) -> None:
        if self.texture and self._tex_w == width and self._tex_h == height:
            return
        if self.texture:
            self.sdl.SDL_DestroyTexture(self.texture)
            self.texture = None
        self.texture = self.sdl.SDL_CreateTexture(
            self.renderer,
            self.SDL_PIXELFORMAT_RGB24,
            self.SDL_TEXTUREACCESS_STREAMING,
            width,
            height,
        )
        if not self.texture:
            raise RuntimeError(f"SDL_CreateTexture failed: {self._err()}")
        self._tex_w = width
        self._tex_h = height

    def poll_events(self) -> bool:
        """Process pending SDL events, updating window dimensions and handling quit."""
        while self.sdl.SDL_PollEvent(c.byref(self._event_buf)):
            ev_type = int.from_bytes(bytes(self._event_buf[0:4]), "little")
            if ev_type == self.SDL_QUIT:
                return False
            if ev_type == self.SDL_WINDOWEVENT:
                sub_ev = self._event_buf[12]
                if sub_ev in (self.SDL_WINDOWEVENT_RESIZED, self.SDL_WINDOWEVENT_SIZE_CHANGED):
                    self._sync_window_size()
            if ev_type == self.SDL_KEYDOWN:
                sym = int.from_bytes(bytes(self._event_buf[20:24]), "little", signed=True)
                if sym in (27, ord("q"), ord("Q")):
                    return False
        return True

    def show_rgb(self, frame_rgb: np.ndarray) -> bool:
        """Render an RGB frame preserving aspect ratio; return False on quit/ESC."""
        if not self.poll_events():
            return False

        out_w, out_h = c.c_int(), c.c_int()
        if self.sdl.SDL_GetRendererOutputSize(self.renderer, c.byref(out_w), c.byref(out_h)) == 0:
            ren_w = out_w.value if out_w.value > 0 else self.win_width
            ren_h = out_h.value if out_h.value > 0 else self.win_height
        else:
            ren_w, ren_h = self.win_width, self.win_height

        fh, fw = frame_rgb.shape[:2]
        fit_w, fit_h = compute_fit_size(fw, fh, ren_w, ren_h)
        self._ensure_texture(fw, fh)

        contiguous = frame_rgb if frame_rgb.flags.c_contiguous else np.ascontiguousarray(frame_rgb)
        if self.sdl.SDL_UpdateTexture(self.texture, None, contiguous.ctypes.data_as(c.c_void_p), fw * 3) != 0:
            raise RuntimeError(f"SDL_UpdateTexture failed: {self._err()}")

        dst = _SDLRect(
            (ren_w - fit_w) // 2,
            (ren_h - fit_h) // 2,
            fit_w,
            fit_h,
        )
        self.sdl.SDL_RenderClear(self.renderer)
        self.sdl.SDL_RenderCopy(self.renderer, self.texture, None, c.byref(dst))
        self.sdl.SDL_RenderPresent(self.renderer)
        return True

    def close(self) -> None:
        if getattr(self, "texture", None):
            self.sdl.SDL_DestroyTexture(self.texture)
            self.texture = None
        if getattr(self, "renderer", None):
            self.sdl.SDL_DestroyRenderer(self.renderer)
            self.renderer = None
        if getattr(self, "window", None):
            self.sdl.SDL_DestroyWindow(self.window)
            self.window = None
        if getattr(self, "_initialized", False):
            self.sdl.SDL_Quit()
            self._initialized = False


def _read_exact(fd: int, size: int) -> bytearray | None:
    """Read exactly `size` bytes from `fd` using os.read (GIL-releasing), or None on EOF."""
    buf = bytearray(size)
    view = memoryview(buf)
    offset = 0
    while offset < size:
        chunk = os.read(fd, size - offset)
        if not chunk:
            return None
        n = len(chunk)
        view[offset : offset + n] = chunk
        offset += n
    return buf


def _write_all(fd: int, data: bytes | memoryview) -> None:
    """Write all bytes in `data` to `fd`, handling partial writes."""
    view = memoryview(data).cast("B")
    offset = 0
    total = len(view)
    while offset < total:
        written = os.write(fd, view[offset:])
        if written <= 0:
            raise BrokenPipeError("Pipe write returned 0")
        offset += written


def _run_qnx_cam_worker(fd: int, camera_unit: int) -> None:
    """Run QnxCamera in its own process so PyDLL MsgReceivePulse never blocks parent GIL."""
    from qnx_camera_helper import QnxCamera

    cam = QnxCamera(unit=camera_unit)
    cam.open()
    try:
        while True:
            rgb, _ = cam.read(timeout_seconds=2.0)
            contiguous = rgb if rgb.flags.c_contiguous else np.ascontiguousarray(rgb)
            h, w = contiguous.shape[:2]
            _write_all(fd, struct.pack("<II", h, w))
            _write_all(fd, memoryview(contiguous))
    except (BrokenPipeError, OSError, KeyboardInterrupt):
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        cam.close()


def open_frame_source(
    source: str | None,
    camera_unit: int,
    capture_width: int = DEFAULT_DISPLAY_WIDTH,
    capture_height: int = DEFAULT_DISPLAY_HEIGHT,
):
    """Return a context-managed frame iterator yielding RGB numpy arrays."""
    if source is None and platform.system() == "QNX":
        r_fd, w_fd = os.pipe()
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_qnx-cam-worker",
            "--_qnx-cam-fd",
            str(w_fd),
            "--camera-unit",
            str(camera_unit),
        ]
        proc = subprocess.Popen(cmd, pass_fds=(w_fd,))
        os.close(w_fd)

        def qnx_frames():
            try:
                while True:
                    hdr = _read_exact(r_fd, 8)
                    if hdr is None:
                        rc = proc.poll()
                        if rc not in (None, 0):
                            raise RuntimeError(f"QnxCamera worker failed with exit code {rc}")
                        break
                    h, w = struct.unpack("<II", hdr)
                    payload = _read_exact(r_fd, h * w * 3)
                    if payload is None:
                        break
                    yield np.frombuffer(payload, dtype=np.uint8).reshape((h, w, 3))
            finally:
                try:
                    os.close(r_fd)
                except OSError:
                    pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

        return qnx_frames(), f"QnxCamera(unit={camera_unit}, async-proc)"

    cap_src: int | str = 0 if source is None else (int(source) if source.isdigit() else source)
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/camera source: {cap_src}")

    if isinstance(cap_src, int):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if capture_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_width)
        if capture_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_height)

    def cv_frames():
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                yield cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    return cv_frames(), str(cap_src)


@dataclass
class PipelineState:
    """Thread-safe single-slot state for decoupled capture, inference, and display."""

    cond: threading.Condition = field(default_factory=threading.Condition)
    stop_event: threading.Event = field(default_factory=threading.Event)
    latest_frame: np.ndarray | None = None
    frame_seq: int = 0
    capture_fps: float = 0.0
    capture_done: bool = False
    capture_error: BaseException | None = None
    latest_detections: list[dict[str, Any]] = field(default_factory=list)
    latest_infer_ms: float = 0.0
    latest_summary: str | None = None
    infer_seq: int = 0


def record_detections(
    detections: list[dict[str, Any]],
    infer_ms: float,
    args: argparse.Namespace,
    detection_history: dict[str, int],
    last_write_time: float,
    last_written_label: str | None,
    latest_summary: str | None,
) -> tuple[float, str | None, str | None]:
    """Update temporal smoothing counters and persist V2V outputs when triggered."""
    current_labels = {d["label"] for d in detections}
    for k in list(detection_history):
        if k not in current_labels:
            detection_history[k] = 0
    for lbl in current_labels:
        detection_history[lbl] = detection_history.get(lbl, 0) + 1

    stable = [d for d in detections if detection_history.get(d["label"], 0) >= args.required_frames]
    if stable:
        top_label = stable[0]["label"]
        now = time.monotonic()
        if top_label != last_written_label or (now - last_write_time) >= args.cooldown:
            write_outputs(stable, infer_ms, args.latest_file, args.latest_txt, args.log_file)
            last_write_time = now
            last_written_label = top_label
        action, speed = ACTION_RULES.get(top_label, ("notify_only", None))
        latest_summary = (
            f"{top_label} ({stable[0]['confidence']:.0%}) -> {action}"
            + (f" {speed}" if speed is not None else "")
        )
    return last_write_time, last_written_label, latest_summary


def _get_display_bounds(
    qnx_display: QnxSdlDisplay | None,
    cv_window_ready: bool,
    args: argparse.Namespace,
) -> tuple[int, int]:
    """Return current display window bounds without blocking or failing before first draw."""
    if qnx_display is not None:
        qnx_display.poll_events()
        return qnx_display.win_width, qnx_display.win_height
    if cv_window_ready:
        try:
            _, _, win_w, win_h = cv2.getWindowImageRect(WINDOW_NAME)
            if win_w > 0 and win_h > 0:
                return win_w, win_h
        except cv2.error:
            pass
    return args.display_width, args.display_height


def _poll_cv_exit(cv_window_ready: bool) -> bool:
    """Return True if the OpenCV window received a quit key or was closed."""
    if not cv_window_ready:
        return False
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q"), ord("Q")):
        return True
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run_live_pipeline(
    frames,
    detector: YoloTFLiteDetector,
    args: argparse.Namespace,
    qnx_display: QnxSdlDisplay | None,
    cv_window_ready: bool,
) -> None:
    """Run capture, inference, and display concurrently so camera frames are not dropped."""
    state = PipelineState()

    def capture_loop() -> None:
        win_start = time.monotonic()
        win_frames = 0
        try:
            for frame_rgb in frames:
                if state.stop_event.is_set():
                    break
                win_frames += 1
                now = time.monotonic()
                dt = now - win_start
                fps = state.capture_fps
                if dt >= 0.5:
                    fps = win_frames / dt
                    win_start = now
                    win_frames = 0
                with state.cond:
                    state.latest_frame = frame_rgb
                    state.frame_seq += 1
                    if fps > 0:
                        state.capture_fps = fps
                    state.cond.notify_all()
        except BaseException as exc:
            if not state.stop_event.is_set():
                state.capture_error = exc
        finally:
            try:
                frames.close()
            except Exception:
                pass
            with state.cond:
                state.capture_done = True
                state.cond.notify_all()

    def infer_loop() -> None:
        last_seq = 0
        detection_history: dict[str, int] = {}
        last_write_time = 0.0
        last_written_label: str | None = None
        latest_summary: str | None = None

        while not state.stop_event.is_set():
            with state.cond:
                state.cond.wait_for(
                    lambda: state.frame_seq > last_seq or state.capture_done or state.stop_event.is_set(),
                    timeout=0.1,
                )
                if state.stop_event.is_set():
                    break
                if state.frame_seq <= last_seq:
                    if state.capture_done:
                        break
                    continue
                frame_rgb = state.latest_frame
                last_seq = state.frame_seq

            if frame_rgb is None:
                continue

            detections, infer_ms = detector.predict(frame_rgb, args.conf, args.iou, args.min_area)
            last_write_time, last_written_label, latest_summary = record_detections(
                detections,
                infer_ms,
                args,
                detection_history,
                last_write_time,
                last_written_label,
                latest_summary,
            )

            with state.cond:
                state.latest_detections = detections
                state.latest_infer_ms = infer_ms
                state.latest_summary = latest_summary
                state.infer_seq += 1
                if not args.show and args.max_frames > 0 and state.infer_seq >= args.max_frames:
                    state.stop_event.set()
                state.cond.notify_all()

    cap_thread = threading.Thread(target=capture_loop, name="camera-capture", daemon=True)
    inf_thread = threading.Thread(target=infer_loop, name="tflite-infer", daemon=True)
    cap_thread.start()
    inf_thread.start()

    last_shown_frame_seq = 0
    last_shown_infer_seq = 0
    displayed_count = 0

    try:
        if not args.show:
            while not state.stop_event.is_set():
                with state.cond:
                    if state.capture_done and not inf_thread.is_alive():
                        break
                    state.cond.wait(timeout=0.1)
        else:
            while not state.stop_event.is_set():
                with state.cond:
                    state.cond.wait_for(
                        lambda: (
                            state.frame_seq > last_shown_frame_seq
                            or state.infer_seq > last_shown_infer_seq
                            or state.capture_done
                            or state.stop_event.is_set()
                        ),
                        timeout=0.05,
                    )
                    if state.stop_event.is_set():
                        break
                    frame_rgb = state.latest_frame
                    f_seq = state.frame_seq
                    i_seq = state.infer_seq
                    detections = state.latest_detections
                    infer_ms = state.latest_infer_ms
                    summary = state.latest_summary
                    cam_fps = state.capture_fps
                    done = state.capture_done

                if frame_rgb is None:
                    if done:
                        break
                    if qnx_display is not None and not qnx_display.poll_events():
                        state.stop_event.set()
                        break
                    if _poll_cv_exit(cv_window_ready):
                        state.stop_event.set()
                        break
                    continue

                if f_seq > last_shown_frame_seq or i_seq > last_shown_infer_seq:
                    if f_seq > last_shown_frame_seq:
                        displayed_count += 1
                    last_shown_frame_seq = f_seq
                    last_shown_infer_seq = i_seq

                    max_w, max_h = _get_display_bounds(qnx_display, cv_window_ready, args)
                    annotated_rgb = draw_detections(
                        frame_rgb,
                        detections,
                        infer_ms,
                        summary,
                        cam_fps=cam_fps,
                        max_width=max_w,
                        max_height=max_h,
                    )
                    if qnx_display is not None:
                        if not qnx_display.show_rgb(annotated_rgb):
                            state.stop_event.set()
                            break
                    else:
                        frame_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
                        cv2.imshow(WINDOW_NAME, frame_bgr)
                elif qnx_display is not None and not qnx_display.poll_events():
                    state.stop_event.set()
                    break

                if _poll_cv_exit(cv_window_ready):
                    state.stop_event.set()
                    break

                if args.max_frames > 0 and displayed_count >= args.max_frames:
                    state.stop_event.set()
                    break
                if done and f_seq == last_shown_frame_seq:
                    break
    finally:
        state.stop_event.set()
        with state.cond:
            state.cond.notify_all()
        inf_thread.join(timeout=2.0)
        cap_thread.join(timeout=3.0)
        if state.capture_error is not None:
            raise state.capture_error


def run_sequential_pipeline(
    frames,
    detector: YoloTFLiteDetector,
    args: argparse.Namespace,
    qnx_display: QnxSdlDisplay | None,
    cv_window_ready: bool,
) -> None:
    """Process finite video files sequentially so no video frames are skipped."""
    detection_history: dict[str, int] = {}
    last_write_time = 0.0
    last_written_label: str | None = None
    latest_summary: str | None = None
    frame_count = 0

    try:
        for frame_rgb in frames:
            frame_count += 1
            detections, infer_ms = detector.predict(frame_rgb, args.conf, args.iou, args.min_area)
            last_write_time, last_written_label, latest_summary = record_detections(
                detections,
                infer_ms,
                args,
                detection_history,
                last_write_time,
                last_written_label,
                latest_summary,
            )

            if args.show:
                max_w, max_h = _get_display_bounds(qnx_display, cv_window_ready, args)
                annotated_rgb = draw_detections(
                    frame_rgb,
                    detections,
                    infer_ms,
                    latest_summary,
                    max_width=max_w,
                    max_height=max_h,
                )
                if qnx_display is not None:
                    if not qnx_display.show_rgb(annotated_rgb):
                        break
                else:
                    frame_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
                    cv2.imshow(WINDOW_NAME, frame_bgr)
                    if _poll_cv_exit(cv_window_ready):
                        break

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        try:
            frames.close()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Traffic Sign Detection for QNX & V2V Output")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to best.tflite")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="Path to labels.txt")
    parser.add_argument("--source", type=str, default=None, help="Image/video path or camera index (defaults to QNX libcamapi on QNX)")
    parser.add_argument("--camera-unit", type=int, default=4, help="QNX camera unit (4=USB webcam, 3=CSI)")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--min-area", type=float, default=0.0, help="Minimum bounding box pixel area")
    parser.add_argument("--threads", type=int, default=default_num_threads(), help="TFLite CPU threads")
    parser.add_argument("--required-frames", type=int, default=1, help="Consecutive frames required before logging")
    parser.add_argument("--cooldown", type=float, default=0.5, help="Minimum seconds between repeated logs for same label")
    parser.add_argument("--latest-file", type=Path, default=DEFAULT_LATEST_JSON, help="Atomic JSON file storing latest output for V2V")
    parser.add_argument("--latest-txt", type=Path, default=DEFAULT_LATEST_TXT, help="Atomic text file storing latest output")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE, help="Append-only detection history log")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = run continuously)")
    parser.add_argument("--show", dest="show", action="store_true", default=True, help="Show live detection window on monitor (default: on)")
    parser.add_argument("--no-show", dest="show", action="store_false", help="Run headless without monitor display")
    parser.add_argument("--display-width", type=int, default=DEFAULT_DISPLAY_WIDTH, help="Initial display window width")
    parser.add_argument("--display-height", type=int, default=DEFAULT_DISPLAY_HEIGHT, help="Initial display window height")
    parser.add_argument("--capture-width", type=int, default=DEFAULT_DISPLAY_WIDTH, help="Requested OpenCV camera capture width")
    parser.add_argument("--capture-height", type=int, default=DEFAULT_DISPLAY_HEIGHT, help="Requested OpenCV camera capture height")
    parser.add_argument("--_qnx-cam-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_qnx-cam-fd", type=int, default=-1, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args._qnx_cam_worker:
        _run_qnx_cam_worker(args._qnx_cam_fd, args.camera_unit)
        return
    class_names = load_labels(args.labels)
    detector = YoloTFLiteDetector(args.model, class_names, num_threads=args.threads)
    print(f"Loaded {args.model} ({len(class_names)} classes: {class_names}, threads={args.threads})", flush=True)

    # Single-image mode
    if args.source and Path(args.source).suffix.lower() in IMAGE_EXTS:
        frame_bgr = cv2.imread(args.source)
        if frame_bgr is None:
            raise RuntimeError(f"Could not read image: {args.source}")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections, infer_ms = detector.predict(frame_rgb, args.conf, args.iou, args.min_area)
        if detections:
            write_outputs(detections, infer_ms, args.latest_file, args.latest_txt, args.log_file)
        else:
            print(f"No detections above conf={args.conf} ({infer_ms:.1f}ms)", flush=True)
        return

    frames, source_desc = open_frame_source(
        args.source,
        args.camera_unit,
        capture_width=args.capture_width,
        capture_height=args.capture_height,
    )
    print(f"Streaming from {source_desc} -> V2V latest output: {args.latest_file}", flush=True)

    qnx_display: QnxSdlDisplay | None = None
    cv_window_ready = False
    if args.show:
        if platform.system() == "QNX":
            qnx_display = QnxSdlDisplay(width=args.display_width, height=args.display_height)
            print(f"Monitor display opened via QNX SDL2 ({args.display_width}x{args.display_height})", flush=True)
        else:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(WINDOW_NAME, args.display_width, args.display_height)
            cv_window_ready = True
            print(f"Monitor display opened via OpenCV ({args.display_width}x{args.display_height})", flush=True)

    try:
        if is_live_camera_source(args.source):
            run_live_pipeline(frames, detector, args, qnx_display, cv_window_ready)
        else:
            run_sequential_pipeline(frames, detector, args, qnx_display, cv_window_ready)
    except KeyboardInterrupt:
        print("Stopped by user.", flush=True)
    finally:
        if qnx_display is not None:
            qnx_display.close()
        elif cv_window_ready:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
