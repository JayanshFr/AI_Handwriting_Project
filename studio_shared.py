"""Shared cached models, sample generators, history logging, and UI cards."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from recognition import (
    MODEL_PATH,
    OCRDetectionResult,
    ObjectRecognitionResult,
    YOLO_WEIGHTS_PATH,
    evaluate_object_accuracy,
    evaluate_text_accuracy,
    load_mnist_metrics,
    run_vision_ocr,
)

SUPPORTED_IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tiff"]
ENGINE_YOLO = "YOLO11s (80 objects)"
ENGINE_VISION = "Apple Vision (broad)"


@st.cache_resource
def load_digit_model():
    """Load and cache the trained Keras digit-recognition model."""
    import tensorflow as tf

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_resource
def load_yolo_detector():
    """Load and warm up YOLO11s on Apple Silicon MPS (or CPU fallback)."""
    import torch
    from ultralytics import YOLO

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    weights = str(YOLO_WEIGHTS_PATH) if YOLO_WEIGHTS_PATH.exists() else "yolo11s.pt"
    model = YOLO(weights)
    dummy = Image.new("RGB", (320, 240), (128, 128, 128))
    model.predict(dummy, imgsz=480, conf=0.25, device=device, verbose=False)
    return model, device


def resolve_secret_or_env(key_name: str) -> str:
    """Safely look up an API key from environment variables or st.secrets."""
    if env_val := os.environ.get(key_name, ""):
        return env_val
    try:
        return str(st.secrets.get(key_name, ""))
    except Exception:
        return ""


def make_sample_note_image() -> tuple[Image.Image, str]:
    """Generate a crisp sample note image along with its expected text."""
    expected = "Project Review 2026\nCheck accuracy & confidence\nDeadline: Friday 5 PM"
    img = Image.new("RGB", (760, 260), (252, 251, 247))
    draw = ImageDraw.Draw(img)
    # Subtle ruled paper lines
    for y in (88, 154, 220):
        draw.line([(28, y), (732, y)], fill=(224, 228, 236), width=2)
    draw.text((40, 42), "Project Review 2026", fill=(22, 24, 34), font_size=36)
    draw.text((40, 108), "Check accuracy & confidence", fill=(22, 24, 34), font_size=34)
    draw.text((40, 174), "Deadline: Friday 5 PM", fill=(22, 24, 34), font_size=34)
    return img, expected


def get_sample_object_image() -> tuple[Image.Image, str]:
    """Load a bundled multi-object photo sample (bus + people) or fallback."""
    try:
        import ultralytics

        sample_path = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
        if sample_path.exists():
            return Image.open(sample_path).convert("RGB"), "bus"
    except Exception:
        pass
    img, _ = make_sample_note_image()
    return img, "document"


def make_sample_digit_image(digit: int = 7) -> tuple[Image.Image, str]:
    """Generate a clean sample digit image on light paper."""
    img = Image.new("RGB", (280, 280), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    if digit == 7:
        draw.line([(72, 62), (208, 62), (118, 226)], fill=(15, 15, 20), width=22)
    elif digit == 3:
        draw.arc([80, 48, 198, 142], start=210, end=90, fill=(15, 15, 20), width=20)
        draw.arc([80, 132, 198, 228], start=270, end=150, fill=(15, 15, 20), width=20)
    else:
        draw.text((92, 38), str(digit), fill=(15, 15, 20), font_size=185)
    return img, str(digit)


def record_run(
    *,
    signature: str,
    mode: str,
    engine: str,
    summary: str,
    confidence_pct: float,
    accuracy_pct: float | None = None,
    latency_ms: float | None = None,
) -> None:
    """Append a deduplicated run record to session activity history."""
    if st.session_state.get("last_recorded_signature") == signature:
        return
    st.session_state["last_recorded_signature"] = signature
    history: list[dict[str, Any]] = st.session_state.setdefault("run_history", [])
    history.append(
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Mode": mode,
            "Model": engine,
            "Result": summary,
            "Confidence (%)": round(confidence_pct, 1),
            "Accuracy (%)": round(accuracy_pct, 1) if accuracy_pct is not None else None,
            "Latency (ms)": round(latency_ms, 0) if latency_ms is not None else None,
        }
    )
    if len(history) > 100:
        del history[:-100]


@st.dialog("Model & pipeline details", position="right", width="medium")
def open_model_drawer(section: str) -> None:
    """Right-hand drawer explaining model architecture, benchmarks, and tips."""
    if section == "handwriting":
        st.subheader("Apple Vision Handwriting OCR", icon=":material/edit_note:")
        st.markdown(
            "- **Engine:** Native macOS `VNRecognizeTextRequest` (`.accurate` level with automatic language detection).\n"
            "- **Runs locally:** No images leave your Mac.\n"
            "- **Accuracy metric:** Computed via Levenshtein character & word edit distance when you enter expected text."
        )
    elif section == "objects":
        st.subheader("YOLO11s & Apple Vision", icon=":material/category:")
        st.markdown(
            "- **Primary detector (`YOLO11s`):** Multi-object bounding-box detector across 80 everyday COCO classes (`bottle`, `cup`, `cell phone`, `laptop`, `book`, `person`, etc.) accelerated on Apple Silicon `MPS`.\n"
            "- **Secondary detector (`Apple Vision`):** Broad 1,300+ category classifier with person, face, animal, and foreground saliency boxes.\n"
            "- **Accuracy check:** Enter an expected label to measure Top-1 or Top-K match accuracy."
        )
    elif section == "digits":
        metrics = load_mnist_metrics()
        acc_str = (
            f"{float(metrics['test_accuracy']) * 100.0:.2f}%"
            if metrics is not None
            else "N/A"
        )
        st.subheader("Custom MNIST CNN", icon=":material/pin:")
        st.markdown(
            f"- **Trained model:** `handwriting_model.h5` (TensorFlow / Keras `Sequential` CNN).\n"
            f"- **Evaluated test accuracy:** **{acc_str}** across `10,000` MNIST test digits.\n"
            "- **Preprocessing:** Automatically crops, scales to `20px`, and centers strokes in a `28x28` frame."
        )
    else:
        st.subheader("Unified AI Assistant", icon=":material/smart_toy:")
        st.markdown(
            "- **Local AI (Default):** Automatically chooses Handwriting OCR, YOLO11s Object Detection, or MNIST Digit classification based on your prompt.\n"
            "- **Optional LLM Brain:** Connect **Gemini**, **OpenAI**, or **Ollama** in the `AI engine` popover to combine tool measurements with multimodal reasoning."
        )


def card_header(
    title: str,
    caption: str | None = None,
    *,
    certified: bool = False,
    drawer_section: str | None = None,
    key_prefix: str = "card",
):
    """Render a consistent card header with optional certified badge and info menu."""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            badge = " :green-badge[:material/verified: On-device]" if certified else ""
            st.markdown(f"**{title}**{badge}")
            if caption:
                st.caption(caption)
        controls = st.container(
            horizontal=True, horizontal_alignment="right", width="content"
        )
        if drawer_section is not None:
            action = controls.menu_button(
                ":material/more_vert:",
                [":material/menu_book: Model details"],
                type="tertiary",
                help="View model & accuracy details",
                key=f"{key_prefix}_menu",
            )
            if action:
                open_model_drawer(drawer_section)
        return controls


def render_empty_state(icon: str, heading: str, description: str) -> None:
    """Render a calm, lightweight empty state inside a results card."""
    st.markdown(f"#### {icon} {heading}")
    st.caption(description)


def render_ocr_results(
    result: OCRDetectionResult,
    expected_text: str,
    *,
    min_line_conf: float = 0.0,
    source_name: str = "upload",
) -> None:
    """Display OCR text, confidence percentages, interactive filter, and accuracy."""
    accuracy = (
        evaluate_text_accuracy(result.full_text, expected_text)
        if expected_text.strip()
        else None
    )

    record_run(
        signature=f"ocr:{source_name}:{hash(result.full_text)}:{expected_text.strip()}",
        mode="Handwriting OCR",
        engine="Apple Vision",
        summary=f"{len(result.lines)} line(s), {len(result.full_text.split())} words",
        confidence_pct=result.average_confidence_pct,
        accuracy_pct=accuracy.char_accuracy_pct if accuracy is not None else None,
    )

    kpi_cols = st.columns(3 if accuracy is not None else 2)
    kpi_cols[0].metric(
        label="Detected lines",
        value=str(len(result.lines)),
        delta=f"{len(result.full_text.split())} words",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    kpi_cols[1].metric(
        label="Average confidence",
        value=f"{result.average_confidence_pct:.1f}%",
        delta="Apple Vision OCR",
        delta_arrow="off",
        border=True,
        height="stretch",
        chart_data=[round(line.confidence_pct, 1) for line in result.lines] or None,
        chart_type="bar",
    )
    if accuracy is not None:
        kpi_cols[2].metric(
            label="Character accuracy rate",
            value=f"{accuracy.char_accuracy_pct:.1f}%",
            delta=f"Word accuracy: {accuracy.word_accuracy_pct:.1f}%",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    if not result.lines:
        st.warning(
            "No handwriting or text was detected. Try a clearer, well-lit image.",
            title="No text detected",
        )
        return

    st.text_area(
        "Detected text",
        value=result.full_text,
        height=140,
        key=f"detected_text_{abs(hash(result.full_text))}",
    )

    filtered_lines = [
        item for item in result.lines if item.confidence_pct >= min_line_conf
    ]
    lines_df = pd.DataFrame(
        [
            {
                "Line": item.line_number,
                "Detected text": item.text,
                "Confidence (%)": round(item.confidence_pct, 1),
            }
            for item in filtered_lines
        ]
    )

    with st.container(horizontal=True):
        st.download_button(
            "Download text",
            data=result.full_text,
            file_name="detected_handwriting.txt",
            mime="text/plain",
            icon=":material/download:",
        )
        st.download_button(
            "Export CSV",
            data=lines_df.to_csv(index=False),
            file_name="handwriting_confidence_report.csv",
            mime="text/csv",
            icon=":material/table_view:",
        )

    table_tab, chart_tab = st.tabs(
        ["Line breakdown", "Confidence chart"],
        on_change="rerun",
    )
    if table_tab.open:
        with table_tab:
            st.dataframe(
                lines_df,
                column_config={
                    "Line": st.column_config.NumberColumn("Line", width="small"),
                    "Detected text": st.column_config.TextColumn(
                        "Detected text", width="large"
                    ),
                    "Confidence (%)": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0,
                        max_value=100,
                        format="%.1f%%",
                    ),
                },
                hide_index=True,
                alt="Detected text lines and per-line recognition confidence percentages",
            )
    if chart_tab.open:
        with chart_tab:
            chart_df = pd.DataFrame(
                {
                    "Line": [f"Line {item.line_number}" for item in filtered_lines],
                    "Confidence": [item.confidence_pct / 100.0 for item in filtered_lines],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0, "max": 1},
                    "series": [
                        {"type": "bar", "encode": {"x": "Line", "y": "Confidence"}}
                    ],
                },
                height=220,
                alt=(
                    f"Recognition confidence across {len(filtered_lines)} lines, "
                    f"averaging {result.average_confidence_pct:.1f} percent"
                ),
            )


def render_object_results(
    result: ObjectRecognitionResult,
    expected_object: str,
    *,
    is_live: bool = False,
    class_filter: list[str] | None = None,
    source_name: str = "upload",
) -> None:
    """Display detected objects, confidence scores, and optional accuracy check."""
    accuracy = (
        evaluate_object_accuracy(result, expected_object)
        if expected_object.strip()
        else None
    )

    if not is_live or result.detections:
        record_run(
            signature=(
                f"obj:{source_name}:{result.engine_name}:{result.top_label}:"
                f"{round(result.top_confidence_pct, 1)}:{len(result.detections)}"
            ),
            mode="Objects (Live)" if is_live else "Objects (Upload)",
            engine=result.engine_name,
            summary=f"{result.top_label} ({len(result.detections)} boxes)",
            confidence_pct=result.top_confidence_pct,
            accuracy_pct=accuracy.accuracy_pct if accuracy is not None else None,
            latency_ms=result.elapsed_ms,
        )

    visible_classifications = (
        [c for c in result.classifications if c.label in class_filter]
        if class_filter
        else result.classifications
    )
    visible_detections = (
        [d for d in result.detections if d.label in class_filter]
        if class_filter
        else result.detections
    )

    kpi_cols = st.columns(3 if accuracy is not None else 2)
    kpi_cols[0].metric(
        label="Featured object",
        value=result.top_label,
        delta=(
            f"{result.top_confidence_pct:.1f}% confidence"
            if result.top_confidence_pct > 0
            else result.engine_name
        ),
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    latency_label = (
        f"{result.engine_name} · {result.elapsed_ms:.0f} ms"
        if is_live and result.elapsed_ms > 0
        else f"{result.engine_name} · {len(visible_detections)} boxes"
    )
    kpi_cols[1].metric(
        label="Detected objects",
        value=str(
            len(visible_detections)
            if result.engine_name == "YOLO11s"
            else len(visible_classifications)
        ),
        delta=latency_label,
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    if accuracy is not None:
        kpi_cols[2].metric(
            label="Accuracy rate",
            value=f"{accuracy.accuracy_pct:.0f}%",
            delta=accuracy.status_label,
            delta_color="normal" if accuracy.accuracy_pct > 0 else "inverse",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    if visible_detections:
        with st.container(horizontal=True):
            for det in visible_detections[:6]:
                st.badge(
                    f"{det.label} · {det.confidence_pct:.0f}%",
                    icon=":material/center_focus_strong:",
                    color="green" if det.label != "Person" else "blue",
                )

    if not visible_classifications and not visible_detections:
        st.warning(
            "No object crossed the active filter or confidence threshold. "
            "Adjust the threshold or clear the class filter.",
            title="No objects detected",
        )
        return

    objects_df = pd.DataFrame(
        [
            {
                "Rank": item.rank,
                "Object": item.label,
                "Count": item.count,
                "Confidence (%)": round(item.confidence_pct, 1),
            }
            for item in visible_classifications
        ]
    )

    if not is_live:
        st.download_button(
            "Export object report",
            data=objects_df.to_csv(index=False),
            file_name="object_recognition_report.csv",
            mime="text/csv",
            icon=":material/download:",
        )

    table_tab, chart_tab = st.tabs(
        ["Detected objects", "Confidence chart"],
        on_change="rerun",
    )
    if table_tab.open:
        with table_tab:
            st.dataframe(
                objects_df,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", width="small"),
                    "Object": st.column_config.TextColumn("Object", width="medium"),
                    "Count": st.column_config.NumberColumn("Count", width="small"),
                    "Confidence (%)": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0,
                        max_value=100,
                        format="%.1f%%",
                    ),
                },
                hide_index=True,
                alt="Detected objects ranked by confidence percentage",
            )
    if chart_tab.open:
        with chart_tab:
            top_items = visible_classifications[:8]
            chart_df = pd.DataFrame(
                {
                    "Object": [item.label for item in top_items],
                    "Confidence": [item.confidence_pct / 100.0 for item in top_items],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0, "max": 1},
                    "series": [
                        {"type": "bar", "encode": {"x": "Object", "y": "Confidence"}}
                    ],
                },
                height=220,
                alt=(
                    f"Top detected objects led by {result.top_label} at "
                    f"{result.top_confidence_pct:.1f} percent confidence"
                ),
            )


def render_digit_prediction(
    processed_img: Image.Image,
    expected_digit: str | None = None,
    *,
    source_name: str = "canvas",
) -> None:
    """Run CNN inference on a 28x28 grayscale digit image and render results."""
    if not MODEL_PATH.exists():
        st.error(
            "Model file `handwriting_model.h5` was not found. "
            "Run `python train_model.py` to train and save the model.",
            title="Model not found",
        )
        return

    with st.skeleton(height=280):
        model = load_digit_model()
        input_data = (np.asarray(processed_img, dtype="float32") / 255.0).reshape(
            1, 28, 28, 1
        )
        probabilities = model.predict(input_data, verbose=0)[0]
        predicted_digit = int(np.argmax(probabilities))
        confidence_pct = float(np.max(probabilities) * 100.0)

        metrics = load_mnist_metrics()
        model_acc_pct = (
            float(metrics["test_accuracy"]) * 100.0 if metrics is not None else None
        )
        sample_acc = (
            100.0 if str(predicted_digit) == expected_digit else 0.0
        ) if expected_digit is not None else model_acc_pct

        record_run(
            signature=f"digit:{source_name}:{predicted_digit}:{round(confidence_pct, 2)}:{expected_digit}",
            mode="Digits",
            engine="MNIST CNN",
            summary=f"Digit {predicted_digit}",
            confidence_pct=confidence_pct,
            accuracy_pct=sample_acc,
        )

        kpi_cols = st.columns(3 if expected_digit is not None else 2)
        kpi_cols[0].metric(
            label="Predicted digit",
            value=str(predicted_digit),
            delta=f"{confidence_pct:.2f}% confidence",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        if model_acc_pct is not None:
            kpi_cols[1].metric(
                label="Model accuracy rate",
                value=f"{model_acc_pct:.2f}%",
                delta="10,000 MNIST test samples",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
        else:
            kpi_cols[1].metric(
                label="Confidence",
                value=f"{confidence_pct:.2f}%",
                border=True,
                height="stretch",
            )

        if expected_digit is not None:
            is_match = str(predicted_digit) == expected_digit
            kpi_cols[2].metric(
                label="Sample accuracy",
                value="100%" if is_match else "0%",
                delta=f"Expected {expected_digit}",
                delta_color="normal" if is_match else "inverse",
                delta_arrow="off",
                border=True,
                height="stretch",
            )

        preview_col, chart_col = st.columns([1, 2.2])
        with preview_col:
            st.image(
                processed_img,
                width=112,
                caption="28x28 normalized input",
                alt=f"Preprocessed 28 by 28 grayscale digit classified as {predicted_digit}",
            )
        with chart_col:
            prob_df = pd.DataFrame(
                {
                    "Digit": [str(d) for d in range(10)],
                    "Confidence": probabilities.astype(float),
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": prob_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 0, "max": 1},
                    "series": [
                        {"type": "bar", "encode": {"x": "Digit", "y": "Confidence"}}
                    ],
                },
                height=210,
                alt=(
                    f"Confidence distribution across digits 0 to 9, peaking at "
                    f"digit {predicted_digit} with {confidence_pct:.1f} percent"
                ),
            )
