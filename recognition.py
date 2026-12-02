"""Handwriting OCR, YOLO11/Vision object detection, digit preprocessing, and accuracy helpers."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

PROJECT_DIR = Path(__file__).resolve().parent
VISION_OCR_BIN = PROJECT_DIR / "vision_ocr"
MODEL_PATH = PROJECT_DIR / "handwriting_model.h5"
METRICS_PATH = PROJECT_DIR / "handwriting_model_metrics.json"
YOLO_WEIGHTS_PATH = PROJECT_DIR / "yolo11s.pt"


@dataclass
class OCRLineResult:
    """Single detected text line with confidence and normalized bounding box."""

    line_number: int
    text: str
    confidence_pct: float
    x: float
    y: float
    width: float
    height: float


@dataclass
class OCRDetectionResult:
    """Full OCR detection payload for an uploaded image."""

    lines: list[OCRLineResult]
    full_text: str
    average_confidence_pct: float
    annotated_image: Image.Image


@dataclass
class AccuracyMetrics:
    """Accuracy rates computed against user-supplied expected text."""

    char_accuracy_pct: float
    word_accuracy_pct: float
    exact_line_matches: int
    total_expected_words: int


@dataclass
class ObjectPrediction:
    """Single object prediction (aggregated or per-category confidence)."""

    rank: int
    label: str
    raw_label: str
    confidence_pct: float
    count: int = 1


@dataclass
class DetectedObjectBox:
    """Localized bounding-box detection."""

    label: str
    confidence_pct: float
    x: float
    y: float
    width: float
    height: float


@dataclass
class ObjectRecognitionResult:
    """Combined classification and localized detection results for an image."""

    classifications: list[ObjectPrediction]
    detections: list[DetectedObjectBox]
    top_label: str
    top_confidence_pct: float
    elapsed_ms: float
    engine_name: str = "YOLO11s"
    annotated_image: Image.Image | None = None


@dataclass
class ObjectAccuracyResult:
    """Top-1 / Top-K match evaluation against a user-supplied expected label."""

    accuracy_pct: float
    matched_rank: int | None
    status_label: str


class _VisionServer:
    """Persistent stdin/stdout Swift Vision worker for low-latency OCR/Vision."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if not VISION_OCR_BIN.exists():
            raise FileNotFoundError(
                "Vision helper binary not found. Compile vision_ocr.swift first."
            )
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [str(VISION_OCR_BIN), "serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        return self._proc

    def request(self, payload: dict[str, str]) -> dict:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                raw_line = proc.stdout.readline()
            except BrokenPipeError:
                self._proc = None
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                raw_line = proc.stdout.readline()

            if not raw_line:
                err = proc.stderr.read() if proc.stderr else ""
                self._proc = None
                raise RuntimeError(err.strip() or "Vision worker exited unexpectedly.")

            parsed = json.loads(raw_line)
            if "error" in parsed:
                raise RuntimeError(parsed["error"])
            return parsed


_VISION_SERVER = _VisionServer()

_COLOR_PALETTE = [
    "#16A34A",
    "#2563EB",
    "#EA580C",
    "#7C3AED",
    "#0D9488",
    "#DB2777",
    "#CA8A04",
    "#0891B2",
]


def _color_for_label(label: str) -> str:
    if label == "Person":
        return "#2563EB"
    if label == "Face":
        return "#7C3AED"
    idx = sum(ord(ch) for ch in label) % len(_COLOR_PALETTE)
    return _COLOR_PALETTE[idx]


def _format_label(raw_label: str) -> str:
    """Convert snake_case or lowercase labels into clean readable text."""
    cleaned = raw_label.replace("_", " ").strip()
    return cleaned[:1].upper() + cleaned[1:] if cleaned else "Unknown"


def _levenshtein_distance(seq_a: str | list[str], seq_b: str | list[str]) -> int:
    """Compute Levenshtein edit distance between two strings or token lists."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len_b
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev = curr
    return prev[len_b]


def evaluate_text_accuracy(detected_text: str, expected_text: str) -> AccuracyMetrics:
    """Calculate character and word accuracy percentages against expected text."""
    norm_detected = " ".join(detected_text.split())
    norm_expected = " ".join(expected_text.split())

    if not norm_expected:
        return AccuracyMetrics(
            char_accuracy_pct=0.0,
            word_accuracy_pct=0.0,
            exact_line_matches=0,
            total_expected_words=0,
        )

    char_dist = _levenshtein_distance(norm_expected, norm_detected)
    char_denom = max(len(norm_expected), len(norm_detected), 1)
    char_acc = max(0.0, (1.0 - char_dist / char_denom) * 100.0)

    expected_words = norm_expected.split()
    detected_words = norm_detected.split()
    word_dist = _levenshtein_distance(expected_words, detected_words)
    word_denom = max(len(expected_words), len(detected_words), 1)
    word_acc = max(0.0, (1.0 - word_dist / word_denom) * 100.0)

    expected_lines = [line.strip() for line in expected_text.splitlines() if line.strip()]
    detected_lines = [line.strip() for line in detected_text.splitlines() if line.strip()]
    exact_matches = sum(
        1 for exp, det in zip(expected_lines, detected_lines) if exp == det
    )

    return AccuracyMetrics(
        char_accuracy_pct=char_acc,
        word_accuracy_pct=word_acc,
        exact_line_matches=exact_matches,
        total_expected_words=len(expected_words),
    )


def evaluate_object_accuracy(
    result: ObjectRecognitionResult,
    expected_label: str,
) -> ObjectAccuracyResult:
    """Check whether an expected object label appears in detected labels or boxes."""
    target = " ".join(expected_label.lower().replace("_", " ").split())
    if not target:
        return ObjectAccuracyResult(
            accuracy_pct=0.0,
            matched_rank=None,
            status_label="No target provided",
        )

    for item in result.classifications:
        candidate = item.label.lower()
        if target == candidate or target in candidate or candidate in target:
            if item.rank == 1:
                return ObjectAccuracyResult(
                    accuracy_pct=100.0,
                    matched_rank=1,
                    status_label="Top-1 exact match",
                )
            return ObjectAccuracyResult(
                accuracy_pct=100.0,
                matched_rank=item.rank,
                status_label=f"Detected at rank #{item.rank}",
            )

    for box in result.detections:
        candidate = box.label.lower()
        if target == candidate or target in candidate or candidate in target:
            return ObjectAccuracyResult(
                accuracy_pct=100.0,
                matched_rank=1,
                status_label=f"Matched {box.label.lower()} box",
            )

    return ObjectAccuracyResult(
        accuracy_pct=0.0,
        matched_rank=None,
        status_label="Not detected",
    )


def _draw_boxes(
    image: Image.Image,
    boxes: list[tuple[float, float, float, float, str, str]],
) -> Image.Image:
    """Draw labeled bounding boxes onto a copy of an RGB image."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    img_w, img_h = annotated.size
    stroke = max(2, min(img_w, img_h) // 200)

    for x, y, width, height, tag, color in boxes:
        left = max(0, int(x * img_w))
        top = max(0, int(y * img_h))
        right = min(img_w - 1, int((x + width) * img_w))
        bottom = min(img_h - 1, int((y + height) * img_h))

        draw.rectangle([left, top, right, bottom], outline=color, width=stroke)
        tag_top = max(0, top - 22)
        draw.rectangle([left, tag_top, left + len(tag) * 7 + 10, tag_top + 20], fill=color)
        draw.text((left + 5, tag_top + 4), tag, fill="#FFFFFF")

    return annotated


def decode_base64_image(image_data_url: str) -> Image.Image:
    """Decode a data URL or raw base64 image into a PIL RGB image."""
    raw = (
        image_data_url.split(",", 1)[1]
        if "," in image_data_url
        else image_data_url
    )
    return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")


def run_yolo_objects(
    image: Image.Image,
    model,
    device: str,
    *,
    min_confidence_pct: float = 25.0,
    imgsz: int = 640,
    annotate: bool = False,
) -> ObjectRecognitionResult:
    """Run YOLO11s multi-object bounding-box detection on a PIL image."""
    normalized = ImageOps.exif_transpose(image).convert("RGB")
    img_w, img_h = normalized.size
    conf_thresh = max(0.05, min(0.95, min_confidence_pct / 100.0))

    t0 = time.perf_counter()
    results = model.predict(
        normalized,
        imgsz=imgsz,
        conf=conf_thresh,
        iou=0.45,
        device=device,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    detections: list[DetectedObjectBox] = []
    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        names = results[0].names
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        for xyxy, conf, cls_idx in zip(xyxy_list, conf_list, cls_list):
            x1, y1, x2, y2 = xyxy
            raw_name = str(names[int(cls_idx)])
            detections.append(
                DetectedObjectBox(
                    label=_format_label(raw_name),
                    confidence_pct=float(conf) * 100.0,
                    x=max(0.0, min(1.0, x1 / img_w)),
                    y=max(0.0, min(1.0, y1 / img_h)),
                    width=max(0.0, min(1.0, (x2 - x1) / img_w)),
                    height=max(0.0, min(1.0, (y2 - y1) / img_h)),
                )
            )

    detections.sort(key=lambda d: d.confidence_pct, reverse=True)

    # Group detections by class, keeping highest confidence + instance count per object class.
    grouped: dict[str, dict] = {}
    for det in detections:
        entry = grouped.get(det.label)
        if entry is None:
            grouped[det.label] = {
                "label": det.label,
                "confidence_pct": det.confidence_pct,
                "count": 1,
            }
        else:
            entry["count"] += 1
            entry["confidence_pct"] = max(entry["confidence_pct"], det.confidence_pct)

    sorted_groups = sorted(
        grouped.values(),
        key=lambda g: g["confidence_pct"],
        reverse=True,
    )
    classifications = [
        ObjectPrediction(
            rank=idx,
            label=item["label"],
            raw_label=item["label"].lower().replace(" ", "_"),
            confidence_pct=item["confidence_pct"],
            count=item["count"],
        )
        for idx, item in enumerate(sorted_groups, start=1)
    ]

    # Prefer highlighting held/foreground non-person object in Top Detected KPI when present.
    non_person = next((c for c in classifications if c.label != "Person"), None)
    featured = non_person or (classifications[0] if classifications else None)
    top_label = featured.label if featured is not None else "No object detected"
    top_conf = featured.confidence_pct if featured is not None else 0.0

    annotated: Image.Image | None = None
    if annotate:
        box_tuples = [
            (
                det.x,
                det.y,
                det.width,
                det.height,
                f"{det.label} ({det.confidence_pct:.0f}%)",
                _color_for_label(det.label),
            )
            for det in detections
        ]
        annotated = _draw_boxes(normalized, box_tuples)

    return ObjectRecognitionResult(
        classifications=classifications,
        detections=detections,
        top_label=top_label,
        top_confidence_pct=top_conf,
        elapsed_ms=elapsed_ms,
        engine_name="YOLO11s",
        annotated_image=annotated,
    )


def _parse_vision_object_payload(
    payload: dict,
    min_confidence_pct: float,
    image: Image.Image | None = None,
) -> ObjectRecognitionResult:
    """Convert raw Vision JSON object output into structured predictions and boxes."""
    classifications: list[ObjectPrediction] = []
    for entry in payload.get("classifications", []):
        conf_pct = float(entry["confidence"]) * 100.0
        if conf_pct < min_confidence_pct:
            continue
        classifications.append(
            ObjectPrediction(
                rank=len(classifications) + 1,
                label=_format_label(entry["label"]),
                raw_label=entry["label"],
                confidence_pct=conf_pct,
            )
        )

    detections = [
        DetectedObjectBox(
            label=_format_label(entry["label"]),
            confidence_pct=float(entry["confidence"]) * 100.0,
            x=float(entry["x"]),
            y=float(entry["y"]),
            width=float(entry["width"]),
            height=float(entry["height"]),
        )
        for entry in payload.get("detections", [])
    ]

    annotated: Image.Image | None = None
    if image is not None:
        boxes = [
            (
                det.x,
                det.y,
                det.width,
                det.height,
                f"{det.label} ({det.confidence_pct:.0f}%)",
                _color_for_label(det.label),
            )
            for det in detections
        ]
        annotated = _draw_boxes(image, boxes)

    if classifications:
        top_label = classifications[0].label
        top_conf = classifications[0].confidence_pct
    elif detections:
        top_label = detections[0].label
        top_conf = detections[0].confidence_pct
    else:
        top_label = "No strong match"
        top_conf = 0.0

    return ObjectRecognitionResult(
        classifications=classifications,
        detections=detections,
        top_label=top_label,
        top_confidence_pct=top_conf,
        elapsed_ms=float(payload.get("elapsedMs", 0.0)),
        engine_name="Apple Vision",
        annotated_image=annotated,
    )


def run_vision_ocr(image: Image.Image) -> OCRDetectionResult:
    """Run native macOS Vision handwriting/text recognition on a PIL image."""
    normalized = ImageOps.exif_transpose(image).convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        normalized.save(tmp.name, format="PNG")
        payload = _VISION_SERVER.request({"mode": "ocr", "path": tmp.name})

    lines = [
        OCRLineResult(
            line_number=idx,
            text=entry["text"],
            confidence_pct=float(entry["confidence"]) * 100.0,
            x=float(entry["x"]),
            y=float(entry["y"]),
            width=float(entry["width"]),
            height=float(entry["height"]),
        )
        for idx, entry in enumerate(payload.get("lines", []), start=1)
    ]

    boxes = [
        (
            item.x,
            item.y,
            item.width,
            item.height,
            f"#{item.line_number} ({item.confidence_pct:.0f}%)",
            "#16A34A" if item.confidence_pct >= 80.0 else "#D97706",
        )
        for item in lines
    ]
    annotated = _draw_boxes(normalized, boxes)
    return OCRDetectionResult(
        lines=lines,
        full_text=payload.get("fullText", ""),
        average_confidence_pct=float(payload.get("averageConfidence", 0.0)) * 100.0,
        annotated_image=annotated,
    )


def run_vision_objects(
    image: Image.Image,
    min_confidence_pct: float = 5.0,
) -> ObjectRecognitionResult:
    """Run Vision object classification and localization on an uploaded PIL image."""
    normalized = ImageOps.exif_transpose(image).convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        normalized.save(tmp.name, format="PNG")
        payload = _VISION_SERVER.request({"mode": "objects", "path": tmp.name})
    return _parse_vision_object_payload(payload, min_confidence_pct, image=normalized)


def run_vision_objects_base64(
    image_data_url: str,
    min_confidence_pct: float = 5.0,
) -> ObjectRecognitionResult:
    """Run low-latency Vision object detection directly on a live base64 frame."""
    payload = _VISION_SERVER.request(
        {"mode": "objects", "imageBase64": image_data_url}
    )
    return _parse_vision_object_payload(payload, min_confidence_pct, image=None)


def preprocess_digit_image(
    image: Image.Image,
    invert_mode: str = "auto",
) -> Image.Image | None:
    """Convert an image of a single digit into a centered 28x28 MNIST-style image."""
    gray = ImageOps.exif_transpose(image).convert("L")
    arr = np.asarray(gray, dtype=np.uint8)

    border_pixels = np.concatenate(
        [arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]]
    )
    should_invert = (
        invert_mode == "invert"
        or (invert_mode == "auto" and float(np.median(border_pixels)) > 127.0)
    )
    if should_invert:
        arr = 255 - arr

    threshold = max(25, int(np.percentile(arr, 70) * 0.6))
    cleaned = np.where(arr > threshold, arr, 0).astype(np.uint8)
    cleaned_img = Image.fromarray(cleaned, mode="L")

    bbox = cleaned_img.getbbox()
    if bbox is None:
        return None

    cropped = cleaned_img.crop(bbox)
    width, height = cropped.size
    scale = 20.0 / max(width, height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cropped.resize(new_size, Image.Resampling.LANCZOS)

    canvas_28 = Image.new("L", (28, 28), color=0)
    offset_x = (28 - new_size[0]) // 2
    offset_y = (28 - new_size[1]) // 2
    canvas_28.paste(resized, (offset_x, offset_y))
    return canvas_28


def load_mnist_metrics() -> dict[str, float | int] | None:
    """Read saved MNIST test accuracy metrics if present."""
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text())
