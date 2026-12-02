"""Live webcam & uploaded image object detection using YOLO11s and Apple Vision."""

from __future__ import annotations

import streamlit as st
from PIL import Image

from live_camera import live_object_camera
from recognition import (
    ObjectRecognitionResult,
    decode_base64_image,
    run_vision_objects,
    run_vision_objects_base64,
    run_yolo_objects,
)
from studio_shared import (
    ENGINE_VISION,
    ENGINE_YOLO,
    SUPPORTED_IMAGE_TYPES,
    card_header,
    get_sample_object_image,
    load_yolo_detector,
    render_empty_state,
    render_object_results,
)

st.caption(
    "Real-time multi-object bounding-box detection powered by YOLO11s on Apple Silicon "
    "MPS, plus broad Apple Vision classification."
)

with st.container(horizontal=True, vertical_alignment="center"):
    object_source = st.segmented_control(
        "Object detection source",
        [":material/videocam: Live camera", ":material/upload_file: Upload photo"],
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
use_yolo = selected_engine == ENGINE_YOLO


@st.fragment
def render_live_objects_fragment(is_yolo: bool) -> None:
    """Run real-time webcam object detection inside an isolated fragment."""
    cam_key = "live_object_camera"
    state_key = "live_obj_state"
    live_state = st.session_state.setdefault(
        state_key,
        {"ack_seq": 0, "result": None, "error": None},
    )

    default_conf = 25 if is_yolo else 8
    left_col, right_col = st.columns([1, 1.35], gap="medium")

    with left_col:
        with st.container(border=True):
            card_header(
                "Live camera feed",
                "Real-time bounding-box overlay",
                certified=True,
                drawer_section="objects",
                key_prefix="live_cam",
            )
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
                key=f"live_object_min_conf_{'yolo' if is_yolo else 'vision'}",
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
                        if is_yolo:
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
                interval_ms=100 if is_yolo else 160,
                detections=box_payload,
                ack_seq=live_state["ack_seq"],
                elapsed_ms=elapsed_ms,
            )

    with right_col:
        with st.container(border=True):
            controls = card_header(
                "Live detection telemetry",
                f"Active engine: {ENGINE_YOLO if is_yolo else ENGINE_VISION}",
                key_prefix="live_out",
            )
            latest_img = st.session_state.get("live_obj_latest_image")
            if latest_img is not None and controls.button(
                "Ask AI",
                icon=":material/smart_toy:",
                type="tertiary",
                key="live_send_to_ai",
            ):
                st.session_state["handoff_to_assistant"] = {
                    "image": latest_img,
                    "prompt": "Analyze the objects and details in this camera snapshot.",
                }
                st.switch_page("app_pages/assistant.py")

            if live_state["error"] is not None:
                st.error(live_state["error"], title="Live detection error")
            elif current_result is None:
                if is_yolo:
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
                labels = [c.label for c in current_result.classifications[:8]]
                selected_classes: list[str] | None = None
                if len(labels) > 1:
                    picked = st.pills(
                        "Filter objects",
                        labels,
                        selection_mode="multi",
                        key="live_class_filter",
                    )
                    if picked:
                        selected_classes = list(picked)

                render_object_results(
                    current_result,
                    expected_object,
                    is_live=True,
                    class_filter=selected_classes,
                    source_name="live_cam",
                )


if object_source == ":material/videocam: Live camera":
    render_live_objects_fragment(use_yolo)
else:
    left_col, right_col = st.columns([1, 1.35], gap="medium")
    with left_col:
        with st.container(border=True):
            card_header(
                "Photo input",
                "Multi-object bounding boxes & confidence",
                certified=True,
                drawer_section="objects",
                key_prefix="obj_upload_in",
            )
            uploaded_obj = st.file_uploader(
                "Upload image for object recognition",
                type=SUPPORTED_IMAGE_TYPES,
                key="object_uploader",
                help="Detects bottles, phones, laptops, cups, people, animals, and more.",
            )

            with st.container(horizontal=True):
                if st.button(
                    "Try sample photo",
                    icon=":material/auto_awesome:",
                    key="obj_try_sample",
                ):
                    sample_img, sample_expected = get_sample_object_image()
                    st.session_state["obj_sample_img"] = sample_img
                    st.session_state["expected_object_label"] = sample_expected

                if st.button(
                    "Clear sample",
                    icon=":material/close:",
                    type="tertiary",
                    disabled="obj_sample_img" not in st.session_state,
                    key="obj_clear_sample",
                ):
                    st.session_state.pop("obj_sample_img", None)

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

            obj_image: Image.Image | None = None
            source_name = "upload"
            if uploaded_obj is not None:
                obj_image = Image.open(uploaded_obj)
                source_name = uploaded_obj.name
            elif "obj_sample_img" in st.session_state:
                obj_image = st.session_state["obj_sample_img"]
                source_name = "sample_photo"

            if obj_image is not None:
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
            controls = card_header(
                "Detection results",
                f"Engine: {selected_engine}",
                key_prefix="obj_upload_out",
            )
            if obj_image is not None and controls.button(
                "Ask AI",
                icon=":material/smart_toy:",
                type="tertiary",
                key="obj_send_to_ai",
            ):
                st.session_state["handoff_to_assistant"] = {
                    "image": obj_image,
                    "prompt": "Identify every object and summarize this photo.",
                }
                st.switch_page("app_pages/assistant.py")

            if obj_image is None:
                render_empty_state(
                    ":material/category:",
                    "Upload a photo or click Try sample photo",
                    "Identify multiple everyday objects (bottles, phones, laptops, "
                    "cups, people, etc.) with bounding boxes and confidence percentages.",
                )
            elif obj_error is not None:
                st.error(obj_error, title="Object recognition error")
            elif obj_result is not None:
                labels = [c.label for c in obj_result.classifications[:8]]
                selected_classes = None
                if len(labels) > 1:
                    picked = st.pills(
                        "Filter objects",
                        labels,
                        selection_mode="multi",
                        key="upload_class_filter",
                    )
                    if picked:
                        selected_classes = list(picked)

                render_object_results(
                    obj_result,
                    expected_object,
                    is_live=False,
                    class_filter=selected_classes,
                    source_name=source_name,
                )
