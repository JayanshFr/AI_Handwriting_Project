from __future__ import annotations

import os
import uuid
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from ai_agent import run_ai_orchestrator, stream_text_chunks
from live_camera import live_object_camera
from recognition import (
    MODEL_PATH,
    OCRDetectionResult,
    ObjectRecognitionResult,
    YOLO_WEIGHTS_PATH,
    decode_base64_image,
    evaluate_object_accuracy,
    evaluate_text_accuracy,
    load_mnist_metrics,
    preprocess_digit_image,
    run_vision_objects,
    run_vision_objects_base64,
    run_vision_ocr,
    run_yolo_objects,
)

st.set_page_config(
    page_title="Vision & Handwriting Studio",
    page_icon=":material/document_scanner:",
    layout="wide",
)

MODE_AI_ASSISTANT = ":material/smart_toy: AI Assistant"
MODE_HANDWRITING = ":material/edit_note: Handwriting"
MODE_OBJECTS = ":material/category: Objects"
MODE_DIGIT_UPLOAD = ":material/pin: Digit upload"
MODE_DIGIT_DRAW = ":material/draw: Draw digit"
ENGINE_YOLO = "YOLO11s (80 objects)"
ENGINE_VISION = "Apple Vision (broad)"
SUPPORTED_IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tiff"]

AI_SUGGESTIONS = {
    ":material/document_scanner: Analyze everything in my image": (
        "Analyze everything in this image: detect objects and read any handwriting."
    ),
    ":material/edit_note: Read handwriting & confidence": (
        "Read the handwritten text in this image with confidence scores."
    ),
    ":material/category: Detect objects (bottle, phone, etc.)": (
        "Detect all objects in this image with bounding boxes and confidence percentages."
    ),
    ":material/pin: Classify single digit (0-9)": (
        "Classify the single handwritten digit (0-9) in this image."
    ),
}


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


def render_empty_state(icon: str, heading: str, description: str) -> None:
    """Render a clean, lightweight empty state inside a results card."""
    st.markdown(f"#### {icon} {heading}")
    st.caption(description)


def _resolve_secret_or_env(key_name: str) -> str:
    """Safely look up an API key from environment variables or st.secrets."""
    if env_val := os.environ.get(key_name, ""):
        return env_val
    try:
        return str(st.secrets.get(key_name, ""))
    except Exception:
        return ""


def _render_ai_assistant_mode() -> None:
    """Render the unified AI Assistant chat interface that orchestrates all tools."""
    messages: list[dict[str, Any]] = st.session_state.setdefault("ai_messages", [])
    last_context: dict[str, Any] = st.session_state.setdefault("ai_last_context", {})

    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
        st.caption(
            "Attach a photo or note in the chat box below — the AI automatically runs "
            "Handwriting OCR, YOLO11s Object Detection, or the MNIST Digit CNN."
        )
        with st.popover("AI engine", icon=":material/tune:"):
            provider = st.selectbox(
                "Reasoning engine",
                ["Local AI (Offline)", "Gemini", "OpenAI", "Ollama (Local)"],
                key="ai_provider",
            )
            default_models = {
                "Local AI (Offline)": "",
                "Gemini": "gemini-2.5-flash",
                "OpenAI": "gpt-4o-mini",
                "Ollama (Local)": "llama3.2-vision",
            }
            if provider in ("Gemini", "OpenAI"):
                env_key = "GEMINI_API_KEY" if provider == "Gemini" else "OPENAI_API_KEY"
                api_key = st.text_input(
                    f"{provider} API key (optional)",
                    type="password",
                    placeholder=f"Uses {env_key} if set",
                    key=f"ai_api_key_{provider}",
                )
                model_name = st.text_input(
                    "Model",
                    value=default_models[provider],
                    key=f"ai_model_{provider}",
                )
            elif provider == "Ollama (Local)":
                api_key = ""
                model_name = st.text_input(
                    "Ollama vision model",
                    value=default_models[provider],
                    key="ai_model_ollama",
                )
            else:
                api_key = ""
                model_name = ""
                st.caption("Runs 100% locally with Apple Vision OCR, YOLO11s, and MNIST CNN.")

        if st.button(
            "Clear chat",
            icon=":material/delete_sweep:",
            type="tertiary",
            disabled=not messages,
            key="ai_clear_chat",
        ):
            st.session_state["ai_messages"] = []
            st.session_state["ai_last_context"] = {}
            st.rerun()

    # Render conversation history.
    for msg in messages:
        avatar = ":material/smart_toy:" if msg["role"] == "assistant" else None
        with st.chat_message(msg["role"], avatar=avatar):
            if msg.get("user_image") is not None:
                st.image(
                    msg["user_image"],
                    width=260,
                    alt="Image uploaded by user in chat",
                )
            if steps := msg.get("steps"):
                secs = msg.get("seconds", 1)
                label = f"Completed in {secs} second{'s' if secs != 1 else ''}"
                with st.status(label, type="compact", state="complete"):
                    for step in steps:
                        with st.status(step["label"], type="step", state="complete"):
                            st.markdown(step["detail"])

            st.markdown(msg["content"])

            if msg.get("annotated_image") is not None:
                st.image(
                    msg["annotated_image"],
                    width=420,
                    alt=msg.get("image_alt", "Annotated detection image"),
                )
            if chart_opt := msg.get("chart"):
                st.echarts_chart(
                    chart_opt,
                    height=220,
                    alt=msg.get("chart_alt", "Detection confidence chart"),
                    key=f"ai_chart_{msg['id']}",
                )
            if msg["role"] == "assistant":
                st.feedback(
                    "thumbs",
                    key=f"ai_feedback_{msg['id']}",
                    persist_state="session",
                )

    suggestions_slot = st.empty()
    submission = st.chat_input(
        "Ask the AI or attach an image (e.g. 'Detect objects' or 'Read handwriting')...",
        accept_file=True,
        file_type=SUPPORTED_IMAGE_TYPES,
        submit_mode="stop",
        key="ai_chat_input",
    )

    prompt_text = ""
    uploaded_img: Image.Image | None = None
    if submission:
        prompt_text = (
            submission.text
            if hasattr(submission, "text")
            else str(submission)
        ).strip()
        files = getattr(submission, "files", None) or []
        if files:
            uploaded_img = Image.open(files[0]).convert("RGB")
        if not prompt_text and uploaded_img is not None:
            prompt_text = "Analyze everything in this image."

    if not messages and not prompt_text:
        selected_chip = suggestions_slot.pills(
            "Suggested prompts",
            list(AI_SUGGESTIONS.keys()),
            label_visibility="collapsed",
            key="ai_suggestion_pills",
        )
        if selected_chip:
            prompt_text = AI_SUGGESTIONS[selected_chip]

    if prompt_text:
        suggestions_slot.empty()
        user_msg_id = uuid.uuid4().hex
        messages.append(
            {
                "id": user_msg_id,
                "role": "user",
                "content": prompt_text,
                "user_image": uploaded_img,
            }
        )
        with st.chat_message("user"):
            if uploaded_img is not None:
                st.image(
                    uploaded_img,
                    width=260,
                    alt="Image uploaded by user in chat",
                )
            st.markdown(prompt_text)

        active_image = (
            uploaded_img
            or last_context.get("image")
            or st.session_state.get("live_obj_latest_image")
        )
        has_new_img = uploaded_img is not None

        resolved_key = api_key
        if not resolved_key and provider == "Gemini":
            resolved_key = _resolve_secret_or_env("GEMINI_API_KEY")
        elif not resolved_key and provider == "OpenAI":
            resolved_key = _resolve_secret_or_env("OPENAI_API_KEY")

        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            with st.status(":shimmer[Analyzing]", type="compact") as status_box:
                turn = run_ai_orchestrator(
                    prompt=prompt_text,
                    image=active_image,
                    has_new_image=has_new_img,
                    yolo_loader=load_yolo_detector,
                    digit_loader=load_digit_model,
                    last_context=last_context,
                    provider=provider,
                    api_key=resolved_key,
                    model_name=model_name,
                )
                for step in turn.steps:
                    with st.status(step.label, type="step", state="complete"):
                        st.markdown(step.detail)
                status_box.update(
                    label=(
                        f"Completed in {turn.seconds} "
                        f"second{'s' if turn.seconds != 1 else ''}"
                    ),
                    state="complete",
                )

            streamed_reply = st.write_stream(
                stream_text_chunks(turn.response_text),
                cursor=":primary[▍]",
            )

            assistant_msg_id = uuid.uuid4().hex
            if turn.annotated_image is not None:
                st.image(
                    turn.annotated_image,
                    width=420,
                    alt=turn.image_alt or "Annotated AI detection output",
                )
            if turn.chart_option is not None:
                st.echarts_chart(
                    turn.chart_option,
                    height=220,
                    alt=turn.chart_alt or "AI confidence chart",
                    key=f"ai_chart_{assistant_msg_id}",
                )

        if turn.context_update:
            st.session_state["ai_last_context"] = turn.context_update

        messages.append(
            {
                "id": assistant_msg_id,
                "role": "assistant",
                "content": str(streamed_reply),
                "steps": [
                    {"label": s.label, "detail": s.detail} for s in turn.steps
                ],
                "seconds": turn.seconds,
                "annotated_image": turn.annotated_image,
                "image_alt": turn.image_alt,
                "chart": turn.chart_option,
                "chart_alt": turn.chart_alt,
            }
        )
        st.rerun()


def render_digit_prediction(
    processed_img: Image.Image,
    expected_digit: str | None = None,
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
                        {
                            "type": "bar",
                            "encode": {"x": "Digit", "y": "Confidence"},
                        }
                    ],
                },
                height=210,
                alt=(
                    f"Confidence distribution across digits 0 to 9, peaking at "
                    f"digit {predicted_digit} with {confidence_pct:.1f} percent"
                ),
            )


def render_ocr_results(result: OCRDetectionResult, expected_text: str) -> None:
    """Display OCR text, confidence percentages, and optional accuracy metrics."""
    accuracy = (
        evaluate_text_accuracy(result.full_text, expected_text)
        if expected_text.strip()
        else None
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
        height=150,
        key=f"detected_text_{abs(hash(result.full_text))}",
    )

    lines_df = pd.DataFrame(
        [
            {
                "Line": item.line_number,
                "Detected text": item.text,
                "Confidence (%)": round(item.confidence_pct, 1),
            }
            for item in result.lines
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
                    "Line": [f"Line {item.line_number}" for item in result.lines],
                    "Confidence": [item.confidence_pct / 100.0 for item in result.lines],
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
                    f"Recognition confidence across {len(result.lines)} detected lines, "
                    f"averaging {result.average_confidence_pct:.1f} percent"
                ),
            )


def render_object_results(
    result: ObjectRecognitionResult,
    expected_object: str,
    *,
    is_live: bool = False,
) -> None:
    """Display detected objects, confidence scores, and optional accuracy check."""
    accuracy = (
        evaluate_object_accuracy(result, expected_object)
        if expected_object.strip()
        else None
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
        else f"{result.engine_name} · {len(result.detections)} boxes"
    )
    kpi_cols[1].metric(
        label="Detected objects",
        value=str(
            len(result.detections)
            if result.engine_name == "YOLO11s"
            else len(result.classifications)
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

    if result.detections:
        with st.container(horizontal=True):
            for det in result.detections[:6]:
                st.badge(
                    f"{det.label} · {det.confidence_pct:.0f}%",
                    icon=":material/center_focus_strong:",
                    color="green" if det.label != "Person" else "blue",
                )

    if not result.classifications and not result.detections:
        st.warning(
            "No object crossed the confidence threshold. Hold the object steady "
            "with good lighting or lower the minimum confidence slider.",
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
            for item in result.classifications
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
            top_items = result.classifications[:8]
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


@st.fragment
def render_live_objects_fragment(engine_choice: str) -> None:
    """Run real-time webcam object detection inside an isolated fragment."""
    cam_key = "live_object_camera"
    state_key = "live_obj_state"
    live_state = st.session_state.setdefault(
        state_key,
        {"ack_seq": 0, "result": None, "error": None},
    )

    use_yolo = engine_choice == ENGINE_YOLO
    default_conf = 25 if use_yolo else 8

    left_col, right_col = st.columns([1, 1.35], gap="medium")
    with left_col:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                live_active = st.toggle("Live camera", value=True, key="live_cam_active")
                mirror_cam = st.toggle("Mirror", value=True, key="live_cam_mirror")

            expected_object = st.text_input(
                "Expected object (optional, for accuracy rate)",
                placeholder="e.g. bottle, cup, cell phone, laptop",
                key="live_expected_object",
            )
            min_conf = st.slider(
                "Minimum confidence (%)",
                min_value=5,
                max_value=80,
                value=default_conf,
                key=f"live_object_min_conf_{'yolo' if use_yolo else 'vision'}",
            )

            cam_state = st.session_state.get(cam_key)
            frame_payload = (
                cam_state.get("frame")
                if isinstance(cam_state, dict)
                else getattr(cam_state, "frame", None)
            )
            if isinstance(frame_payload, dict) and frame_payload.get("dataUrl"):
                seq = int(frame_payload.get("seq", 0))
                if seq != live_state["ack_seq"]:
                    try:
                        frame_img = decode_base64_image(frame_payload["dataUrl"])
                        st.session_state["live_obj_latest_image"] = frame_img
                        if use_yolo:
                            yolo_model, yolo_device = load_yolo_detector()
                            live_state["result"] = run_yolo_objects(
                                frame_img,
                                yolo_model,
                                yolo_device,
                                min_confidence_pct=float(min_conf),
                                imgsz=480,
                                annotate=False,
                            )
                        else:
                            live_state["result"] = run_vision_objects_base64(
                                frame_payload["dataUrl"],
                                min_confidence_pct=float(min_conf),
                            )
                        live_state["error"] = None
                    except Exception as exc:
                        live_state["error"] = str(exc)
                    live_state["ack_seq"] = seq

            current_result: ObjectRecognitionResult | None = live_state["result"]
            box_payload = (
                [
                    {
                        "label": det.label,
                        "confidence": det.confidence_pct,
                        "x": det.x,
                        "y": det.y,
                        "width": det.width,
                        "height": det.height,
                    }
                    for det in current_result.detections
                ]
                if current_result is not None
                else []
            )
            elapsed_ms = current_result.elapsed_ms if current_result is not None else 0.0

            live_object_camera(
                key=cam_key,
                active=live_active,
                mirror=mirror_cam,
                interval_ms=100 if use_yolo else 160,
                detections=box_payload,
                ack_seq=live_state["ack_seq"],
                elapsed_ms=elapsed_ms,
            )

    with right_col:
        with st.container(border=True):
            if live_state["error"] is not None:
                st.error(live_state["error"], title="Live detection error")
            elif current_result is None:
                if use_yolo:
                    with st.skeleton(height=240):
                        load_yolo_detector()
                        render_empty_state(
                            ":material/videocam:",
                            "YOLO11s ready — waiting for camera frame",
                            "Allow camera access when prompted. Hold up a bottle, cup, "
                            "phone, laptop, or book to detect it live.",
                        )
                else:
                    render_empty_state(
                        ":material/videocam:",
                        "Waiting for live camera frame",
                        "Allow camera access when prompted to see live detections.",
                    )
            else:
                render_object_results(
                    current_result,
                    expected_object,
                    is_live=True,
                )


st.title("Vision & handwriting studio", icon=":material/document_scanner:")
st.caption(
    "Ask the AI assistant to handle any task, or switch directly into Handwriting, "
    "Live Objects, or Digit modes."
)

mode = st.segmented_control(
    "Workspace mode",
    [
        MODE_AI_ASSISTANT,
        MODE_HANDWRITING,
        MODE_OBJECTS,
        MODE_DIGIT_UPLOAD,
        MODE_DIGIT_DRAW,
    ],
    default=MODE_AI_ASSISTANT,
    label_visibility="collapsed",
    key="recognition_mode",
)

if mode == MODE_AI_ASSISTANT:
    _render_ai_assistant_mode()

elif mode == MODE_HANDWRITING:
    left_col, right_col = st.columns([1, 1.35], gap="medium")
    with left_col:
        with st.container(border=True):
            uploaded_file = st.file_uploader(
                "Upload handwritten image",
                type=SUPPORTED_IMAGE_TYPES,
                key="note_uploader",
                help="Supports PNG, JPG, JPEG, WEBP, BMP, and TIFF.",
            )
            expected_text = st.text_area(
                "Expected text (optional, for accuracy rate)",
                placeholder="Paste or type the actual text to measure character and word accuracy...",
                height=96,
                key="expected_note_text",
            )

            if uploaded_file is not None:
                source_image = Image.open(uploaded_file)
                try:
                    ocr_result = run_vision_ocr(source_image)
                    ocr_error = None
                except Exception as exc:
                    ocr_result = None
                    ocr_error = str(exc)

                if ocr_result is not None:
                    st.image(
                        ocr_result.annotated_image,
                        caption="Highlighted lines (green ≥ 80%, amber < 80% confidence)",
                        alt=(
                            f"Uploaded handwritten image with {len(ocr_result.lines)} "
                            "detected text regions"
                        ),
                        width="stretch",
                    )
            else:
                ocr_result = None
                ocr_error = None

    with right_col:
        with st.container(border=True):
            if uploaded_file is None:
                render_empty_state(
                    ":material/upload_file:",
                    "Upload a handwritten note or document",
                    "Extract every line of text with confidence percentages, annotated "
                    "bounding boxes, and optional accuracy verification.",
                )
            elif ocr_error is not None:
                st.error(ocr_error, title="Recognition error")
            elif ocr_result is not None:
                render_ocr_results(ocr_result, expected_text)

elif mode == MODE_OBJECTS:
    with st.container(horizontal=True, vertical_alignment="center"):
        object_source = st.segmented_control(
            "Object detection source",
            [":material/videocam: Live camera", ":material/upload_file: Upload image"],
            default=":material/videocam: Live camera",
            label_visibility="collapsed",
            key="object_source_mode",
        )
        engine_choice = st.segmented_control(
            "Object detector",
            [ENGINE_YOLO, ENGINE_VISION],
            default=ENGINE_YOLO,
            label_visibility="collapsed",
            key="object_engine_choice",
        )

    selected_engine = engine_choice or ENGINE_YOLO
    if object_source == ":material/videocam: Live camera":
        render_live_objects_fragment(selected_engine)
    else:
        use_yolo = selected_engine == ENGINE_YOLO
        left_col, right_col = st.columns([1, 1.35], gap="medium")
        with left_col:
            with st.container(border=True):
                uploaded_obj = st.file_uploader(
                    "Upload image for object recognition",
                    type=SUPPORTED_IMAGE_TYPES,
                    key="object_uploader",
                    help="Detects bottles, phones, laptops, cups, people, animals, and more.",
                )
                expected_object = st.text_input(
                    "Expected object (optional, for accuracy rate)",
                    placeholder="e.g. bottle, laptop, dog, cup, person",
                    key="expected_object_label",
                )
                min_conf = st.slider(
                    "Minimum confidence (%)",
                    min_value=5,
                    max_value=80,
                    value=25 if use_yolo else 5,
                    key=f"object_min_conf_{'yolo' if use_yolo else 'vision'}",
                )

                if uploaded_obj is not None:
                    obj_image = Image.open(uploaded_obj)
                    try:
                        if use_yolo:
                            yolo_model, yolo_device = load_yolo_detector()
                            obj_result = run_yolo_objects(
                                obj_image,
                                yolo_model,
                                yolo_device,
                                min_confidence_pct=float(min_conf),
                                imgsz=640,
                                annotate=True,
                            )
                        else:
                            obj_result = run_vision_objects(
                                obj_image, min_confidence_pct=float(min_conf)
                            )
                        obj_error = None
                    except Exception as exc:
                        obj_result = None
                        obj_error = str(exc)

                    if obj_result is not None and obj_result.annotated_image is not None:
                        st.image(
                            obj_result.annotated_image,
                            caption=f"Annotated detections ({obj_result.engine_name})",
                            alt=(
                                f"Uploaded image analyzed for objects, top match "
                                f"{obj_result.top_label}"
                            ),
                            width="stretch",
                        )
                else:
                    obj_result = None
                    obj_error = None

        with right_col:
            with st.container(border=True):
                if uploaded_obj is None:
                    render_empty_state(
                        ":material/category:",
                        "Upload a photo to detect objects",
                        "Identify multiple everyday objects (bottles, phones, laptops, "
                        "cups, people, etc.) with bounding boxes and confidence percentages.",
                    )
                elif obj_error is not None:
                    st.error(obj_error, title="Object recognition error")
                elif obj_result is not None:
                    render_object_results(obj_result, expected_object)

elif mode == MODE_DIGIT_UPLOAD:
    left_col, right_col = st.columns([1, 1.35], gap="medium")
    with left_col:
        with st.container(border=True):
            uploaded_digit = st.file_uploader(
                "Upload single-digit image (0-9)",
                type=SUPPORTED_IMAGE_TYPES,
                key="digit_uploader",
            )
            invert_choice = st.segmented_control(
                "Stroke contrast",
                ["Auto", "Invert", "Keep"],
                default="Auto",
                key="digit_invert_mode",
                help="Auto inverts dark ink on white paper to match MNIST.",
            )
            expected_digit_choice = st.selectbox(
                "Expected digit (optional, for sample accuracy)",
                options=["None"] + [str(d) for d in range(10)],
                key="expected_digit_select",
            )
            if uploaded_digit is not None:
                raw_digit_img = Image.open(uploaded_digit)
                st.image(
                    raw_digit_img,
                    caption="Uploaded digit",
                    alt="Uploaded single handwritten digit image",
                    width="stretch",
                )
            else:
                raw_digit_img = None

    with right_col:
        with st.container(border=True):
            if raw_digit_img is None:
                render_empty_state(
                    ":material/pin:",
                    "Upload a single handwritten digit",
                    "Classifies digits 0 to 9 with our MNIST CNN model (99.14% "
                    "test accuracy) and displays the full probability distribution.",
                )
            else:
                invert_key = (invert_choice or "Auto").lower()
                processed = preprocess_digit_image(raw_digit_img, invert_mode=invert_key)
                if processed is not None:
                    expected = (
                        None
                        if expected_digit_choice == "None"
                        else expected_digit_choice
                    )
                    render_digit_prediction(processed, expected_digit=expected)
                else:
                    st.warning(
                        "Could not isolate a digit stroke. Try switching Stroke "
                        "contrast between Auto, Invert, and Keep.",
                        title="No stroke found",
                    )

else:
    left_col, right_col = st.columns([1, 1.35], gap="medium")
    with left_col:
        with st.container(border=True):
            st.subheader("Draw a digit", icon=":material/draw:")
            st.caption("Draw any single digit (0-9) inside the canvas.")
            canvas_result = st_canvas(
                fill_color="rgba(255, 165, 0, 0.3)",
                stroke_width=18,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280,
                width=280,
                drawing_mode="freedraw",
                return_image_data=True,
                key="canvas",
            )

    with right_col:
        with st.container(border=True):
            if canvas_result.image_data is not None:
                canvas_img = Image.fromarray(
                    canvas_result.image_data.astype("uint8"), "RGBA"
                )
                processed = preprocess_digit_image(canvas_img, invert_mode="keep")
                if processed is not None:
                    render_digit_prediction(processed)
                else:
                    render_empty_state(
                        ":material/draw:",
                        "Waiting for a drawing",
                        "Draw a single digit on the canvas to run real-time CNN prediction.",
                    )
            else:
                render_empty_state(
                    ":material/draw:",
                    "Waiting for a drawing",
                    "Draw a single digit on the canvas to run real-time CNN prediction.",
                )
