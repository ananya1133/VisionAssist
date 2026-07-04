"""
vision.py — YOLOv8 object detection + spatial context engine
Auto-configures for Desktop or Raspberry Pi via config.py.
Desktop: uses ultralytics (PyTorch). Pi: uses OpenCV DNN with ONNX (no extra deps).
Supports: OpenCV camera (USB/desktop) or picamera2 (Pi CSI).
"""

import cv2
import time
import threading
import numpy as np
from config import (
    DETECT_WIDTH, DETECT_HEIGHT, DISPLAY_WIDTH, DISPLAY_HEIGHT,
    SKIP_FRAMES, MODEL_NAME, IMGSZ, IOU_THRESHOLD, FOCAL_PX_AT_640,
    CAM_FPS, IS_PI, USE_PICAMERA,
)

if not IS_PI:
    from ultralytics import YOLO

# Pi Camera (optional — only on Raspberry Pi with CSI camera)
PICAMERA_AVAILABLE = False
if USE_PICAMERA:
    try:
        from picamera2 import Picamera2
        PICAMERA_AVAILABLE = True
    except ImportError:
        print("[Vision] picamera2 not available, falling back to OpenCV.",
              flush=True)

# ── Priority objects ───────────────────────────────────────────────────────
HAZARD_OBJECTS = {
    "car", "truck", "bus", "motorcycle", "bicycle", "knife", "scissors",
}
PRIORITY_OBJECTS = {
    "person", "dog", "cat", "chair", "table", "door", "stairs", "bed",
    "bottle", "laptop", "phone", "book", "cup", "cell phone",
}
IRREGULAR_PLURALS = {"person": "people", "knife": "knives", "mouse": "mice"}

# Objects YOLO commonly hallucinates — filter these out
IGNORE_OBJECTS = {
    "refrigerator", "oven", "microwave", "toaster", "sink",
    "toilet", "wine glass", "donut", "hot dog", "pizza",
    "sandwich", "broccoli", "cake", "tie", "kite",
    "surfboard", "snowboard", "frisbee", "skis",
}

# Real-world heights for distance estimation
COCO_NAMES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite",
    34: "baseball bat", 35: "baseball glove", 36: "skateboard", 37: "surfboard",
    38: "tennis racket", 39: "bottle", 40: "wine glass", 41: "cup", 42: "fork",
    43: "knife", 44: "spoon", 45: "bowl", 46: "banana", 47: "apple",
    48: "sandwich", 49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog",
    53: "pizza", 54: "donut", 55: "cake", 56: "chair", 57: "couch",
    58: "potted plant", 59: "bed", 60: "dining table", 61: "toilet", 62: "tv",
    63: "laptop", 64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone",
    68: "microwave", 69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator",
    73: "book", 74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear",
    78: "hair drier", 79: "toothbrush",
}


def _nms(boxes, scores, iou_thresh):
    """Simple NMS implementation — no torch needed."""
    x1 = boxes[:, 0]; y1 = boxes[:, 1]
    x2 = boxes[:, 2]; y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class CVDNNModel:
    """Lightweight YOLOv8 ONNX inference via OpenCV DNN — no extra packages."""

    def __init__(self, model_path, conf=0.4, iou=0.45, imgsz=320):
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.names = COCO_NAMES
        self.net = cv2.dnn.readNetFromONNX(model_path)

    def __call__(self, frame, conf=None, iou=None, imgsz=None,
                 verbose=False, agnostic_nms=False):
        c = conf or self.conf
        io = iou or self.iou
        sz = imgsz or self.imgsz
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (sz, sz),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        output = self.net.forward()
        # YOLOv8 ONNX output: [1, 84, N] — 4 bbox + 80 classes
        out = output[0]
        if out.shape[0] == 84:
            out = out.T
        boxes_xywh = out[:, :4]
        scores_all = out[:, 4:]
        class_ids = scores_all.argmax(axis=1)
        confidences = scores_all[np.arange(len(class_ids)), class_ids]
        mask = confidences >= c
        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]
        if len(boxes_xywh) == 0:
            return [_EmptyResult()]
        x_c, y_c, bw, bh = (boxes_xywh[:, 0], boxes_xywh[:, 1],
                             boxes_xywh[:, 2], boxes_xywh[:, 3])
        x1 = (x_c - bw / 2) * w / sz
        y1 = (y_c - bh / 2) * h / sz
        x2 = (x_c + bw / 2) * w / sz
        y2 = (y_c + bh / 2) * h / sz
        xyxy = np.stack([x1, y1, x2, y2], axis=1)
        if agnostic_nms:
            keep = _nms(xyxy, confidences, io)
        else:
            keep = []
            for cid in np.unique(class_ids):
                cmask = class_ids == cid
                idxs = np.where(cmask)[0]
                k = _nms(xyxy[cmask], confidences[cmask], io)
                keep.extend(idxs[k])
        xyxy = xyxy[keep]
        class_ids = class_ids[keep]
        confidences = confidences[keep]
        return [_NCNNResult(xyxy, confidences, class_ids)]


class _EmptyResult:
    def __init__(self):
        self.boxes = []

class _NCNNResult:
    def __init__(self, xyxy, confs, cls_ids):
        self.boxes = [_Box(xyxy[i], confs[i], cls_ids[i]) for i in range(len(xyxy))]

class _Box:
    def __init__(self, xyxy, conf, cls_id):
        self.xyxy = [xyxy]
        self.conf = [conf]
        self.cls = [cls_id]


REAL_HEIGHTS = {
    "person": 1.7, "car": 1.5, "truck": 2.5, "bus": 3.0, "bicycle": 1.0,
    "motorcycle": 1.2, "dog": 0.6, "cat": 0.3, "chair": 0.9, "bottle": 0.25,
    "laptop": 0.25, "cell phone": 0.15, "book": 0.25, "cup": 0.1,
    "tv": 0.6, "umbrella": 0.9, "bench": 0.5, "backpack": 0.5,
}
def _estimate_distance(label: str, box_height_px: float,
                       frame_w: int = 640) -> str:
    real_h = REAL_HEIGHTS.get(label)
    if not real_h or box_height_px <= 0:
        return ""
    # Scale focal with frame width — calibrated at 640px
    focal_px = FOCAL_PX_AT_640 * (frame_w / 640.0)
    distance_m = (real_h * focal_px) / box_height_px
    if distance_m < 0.5:
        return "very close, less than a meter"
    elif distance_m < 1.5:
        return "about a meter away"
    elif distance_m < 10:
        return f"about {round(distance_m)} meters away"
    return "far away"


def _get_direction(cx: float, frame_w: int) -> str:
    third = frame_w / 3
    if cx < third:
        return "to your left"
    elif cx > 2 * third:
        return "to your right"
    return "ahead of you"


def build_context_sentence(detections: list, frame_w: int, frame_h: int) -> str:
    if not detections:
        return "I cannot see anything clearly right now."

    best = {}
    for d in detections:
        lbl = d["label"]
        if lbl not in best or d["area"] > best[lbl]["area"]:
            best[lbl] = d

    def sort_key(item):
        lbl = item[0]
        if lbl in HAZARD_OBJECTS:
            return (0, -item[1]["area"])
        if lbl in PRIORITY_OBJECTS:
            return (1, -item[1]["area"])
        return (2, -item[1]["area"])

    sorted_objs = sorted(best.items(), key=sort_key)[:4]
    parts = []
    has_plural = False

    for lbl, d in sorted_objs:
        direction = _get_direction(d["cx"], frame_w)
        distance  = _estimate_distance(lbl, d["box"][3] - d["box"][1], frame_w)
        count = sum(1 for det in detections if det["label"] == lbl)

        if count > 1:
            has_plural = True
            plural = IRREGULAR_PLURALS.get(lbl, lbl + "s")
            obj_str = f"{count} {plural}"
        else:
            article = "an" if lbl[0] in "aeiou" else "a"
            obj_str = f"{article} {lbl}"

        if distance:
            parts.append(f"{obj_str} {direction}, {distance}")
        else:
            parts.append(f"{obj_str} {direction}")

    if len(parts) == 1:
        verb = "are" if has_plural else "is"
        return f"There {verb} {parts[0]}."
    else:
        if len(parts) == 2:
            return f"There are {parts[0]}, and {parts[1]}."
        else:
            body = ", ".join(parts[:-1])
            return f"There are {body}, and {parts[-1]}."


def _make_scene_key(detections: list, frame_w: int) -> str:
    if not detections:
        return "empty"
    summary = {}
    for d in detections:
        lbl = d["label"]
        direction = _get_direction(d["cx"], frame_w)
        key = f"{lbl}_{direction}"
        summary[key] = summary.get(key, 0) + 1
    return "|".join(f"{k}:{v}" for k, v in sorted(summary.items()))


class VisionSystem:
    def __init__(self, camera_index: int = 0, confidence: float = 0.4,
                 headless: bool = True, draw_overlay: bool = True):
        self.camera_index = camera_index
        self.confidence   = confidence
        self.headless     = headless
        self.draw_overlay = draw_overlay
        self.model        = None

        self._lock            = threading.Lock()
        self._latest_labels   = []
        self._latest_sentence = "Starting vision system..."
        self._scene_changed   = False
        self._prev_scene_key  = ""
        self._running         = False
        self._thread          = None
        self._display_frame   = None     # frame WITH overlay (for display)
        self._raw_frame       = None     # frame WITHOUT overlay (for OCR)
        self._fps             = 0.0
        self._status_text     = "Ready"

    def start(self):
        print(f"[Vision] Loading {MODEL_NAME}...", flush=True)
        if IS_PI:
            self.model = CVDNNModel(MODEL_NAME, conf=self.confidence,
                                    iou=IOU_THRESHOLD, imgsz=IMGSZ)
        else:
            self.model = YOLO(MODEL_NAME)
        # Warm up
        try:
            self.model(np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8), verbose=False)
        except Exception:
            pass
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[Vision] Started ({MODEL_NAME}, "
              f"{DETECT_WIDTH}x{DETECT_HEIGHT}, skip={SKIP_FRAMES}, "
              f"conf={self.confidence}).", flush=True)

    def stop(self):
        self._running = False

    def get_sentence(self) -> str:
        with self._lock:
            return self._latest_sentence

    def get_labels(self) -> list:
        with self._lock:
            return list(self._latest_labels)

    def get_frame(self):
        """Return the display frame (with overlay)."""
        with self._lock:
            return self._display_frame.copy() if self._display_frame is not None else None

    def get_raw_frame(self):
        """Return a clean frame without overlay (for OCR)."""
        with self._lock:
            return self._raw_frame.copy() if self._raw_frame is not None else None

    def has_scene_changed(self) -> bool:
        with self._lock:
            changed = self._scene_changed
            self._scene_changed = False
            return changed

    def set_status(self, text: str):
        with self._lock:
            self._status_text = text

    def _draw_overlay(self, frame, detections):
        h_in, w_in = frame.shape[:2]
        scale_x = DISPLAY_WIDTH / w_in
        scale_y = DISPLAY_HEIGHT / h_in
        frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                           interpolation=cv2.INTER_LINEAR)
        h, w = frame.shape[:2]

        for d in detections:
            x1, y1, x2, y2 = d["box"]
            x1 = int(x1 * scale_x); x2 = int(x2 * scale_x)
            y1 = int(y1 * scale_y); y2 = int(y2 * scale_y)
            color = (0, 0, 255) if d["label"] in HAZARD_OBJECTS else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            # box coords are in capture-frame space (DETECT_WIDTH), not display
            dist = _estimate_distance(d["label"], d["box"][3] - d["box"][1],
                                       DETECT_WIDTH)
            label_text = f'{d["label"]} {dist}' if dist else d["label"]
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label_text, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Header
        cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 30), -1)
        cv2.putText(frame, "VisionAssist",
                    (15, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 180), 2)
        cv2.putText(frame, "[D]escribe  [R]ead  [M]ute  [H]elp  [Q]uit",
                    (220, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Bottom panel
        panel_h = 100
        cv2.rectangle(frame, (0, h - panel_h), (w, h), (25, 25, 25), -1)
        cv2.putText(frame, f"FPS: {self._fps:.1f}",
                    (15, h - panel_h + 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 180), 2)
        status_color = (0, 200, 255) if self._status_text == "Ready" else (0, 0, 255)
        cv2.putText(frame, f"Status: {self._status_text}",
                    (160, h - panel_h + 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, status_color, 2)
        s = self._latest_sentence
        max_chars = 80
        lines = []
        while len(s) > max_chars:
            cut = s.rfind(" ", 0, max_chars)
            if cut == -1: cut = max_chars
            lines.append(s[:cut])
            s = s[cut:].strip()
        lines.append(s)
        for i, ln in enumerate(lines[:2]):
            cv2.putText(frame, ln, (15, h - panel_h + 58 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        return frame

    def _open_camera(self):
        """Open camera — picamera2 for Pi CSI, OpenCV for USB/desktop."""
        if PICAMERA_AVAILABLE:
            print("[Vision] Using picamera2 (CSI)...", flush=True)
            cam = Picamera2()
            config = cam.create_still_configuration(
                main={"size": (DETECT_WIDTH, DETECT_HEIGHT),
                      "format": "RGB888"},
                buffer_count=2,
            )
            cam.configure(config)
            cam.start()
            time.sleep(1)  # warm-up
            return ("picamera2", cam)
        else:
            cap = cv2.VideoCapture(self.camera_index)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, DETECT_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DETECT_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
            if not cap.isOpened():
                return None
            return ("opencv", cap)

    def _read_frame(self, cam_info):
        """Read one frame from whichever camera backend."""
        kind, cam = cam_info
        if kind == "picamera2":
            frame = cam.capture_array()
            # picamera2 gives RGB, OpenCV wants BGR
            return True, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            return cam.read()

    def _close_camera(self, cam_info):
        kind, cam = cam_info
        if kind == "picamera2":
            cam.stop()
        else:
            cam.release()

    def _loop(self):
        cam_info = self._open_camera()
        if cam_info is None:
            print("[Vision] ERROR: Cannot open camera.", flush=True)
            return

        frame_count = 0
        last_t = time.time()
        last_detections = []
        from collections import deque
        recent_label_sets = deque(maxlen=3)

        while self._running:
            ret, frame = self._read_frame(cam_info)
            if not ret:
                time.sleep(0.05)
                continue

            frame_count += 1
            run_detection = (frame_count % SKIP_FRAMES == 0)

            if run_detection:
                h, w = frame.shape[:2]
                results = self.model(
                    frame,
                    conf=self.confidence,
                    iou=IOU_THRESHOLD,
                    imgsz=IMGSZ,
                    verbose=False,
                    agnostic_nms=True,    # better dedup across classes
                )
                detections = []
                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        label  = self.model.names[cls_id]
                        conf   = float(box.conf[0])
                        if label in IGNORE_OBJECTS:
                            continue
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        # Reject tiny boxes (likely false positives)
                        bw, bh = x2 - x1, y2 - y1
                        if bw < 20 or bh < 20:
                            continue
                        cx = (x1 + x2) / 2
                        area = bw * bh
                        detections.append({
                            "label": label, "cx": cx, "area": area, "conf": conf,
                            "box": (x1, y1, x2, y2),
                        })

                # Temporal smoothing — only keep labels confirmed in >=2 of last 3 frames
                # (High-confidence detections pass through immediately)
                current_labels = set(d["label"] for d in detections)
                recent_label_sets.append(current_labels)
                if len(recent_label_sets) >= 2:
                    label_counts = {}
                    for label_set in recent_label_sets:
                        for lbl in label_set:
                            label_counts[lbl] = label_counts.get(lbl, 0) + 1
                    confirmed = {l for l, c in label_counts.items() if c >= 2}
                    detections = [
                        d for d in detections
                        if d["label"] in confirmed or d["conf"] >= 0.65
                    ]

                labels = [d["label"] for d in detections]
                sentence = build_context_sentence(detections, w, h)
                scene_key = _make_scene_key(detections, w)
                changed = (scene_key != self._prev_scene_key)
                last_detections = detections

                now = time.time()
                if now - last_t > 0:
                    self._fps = 1.0 / (now - last_t) * SKIP_FRAMES
                last_t = now

                with self._lock:
                    self._latest_labels   = labels
                    self._latest_sentence = sentence
                    self._scene_changed   = changed
                    self._prev_scene_key  = scene_key

            # Always store raw frame for OCR (clean, no overlay)
            with self._lock:
                self._raw_frame = frame.copy()

            # Build display frame with overlay
            if self.draw_overlay and not self.headless:
                display = self._draw_overlay(frame.copy(), last_detections)
            else:
                display = frame

            with self._lock:
                self._display_frame = display

        self._close_camera(cam_info)
        print("[Vision] Stopped.", flush=True)
