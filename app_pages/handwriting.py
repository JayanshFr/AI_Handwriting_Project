"""Handwriting OCR page with sample demo, line filtering, and accuracy checks."""

from __future__ import annotations

import streamlit as st
from PIL import Image

from recognition import run_vision_ocr
from studio_shared import (
    SUPPORTED_IMAGE_TYPES,
    card_header,
    make_sample_note_image,
    render_empty_state,
    render_ocr_results,
)

st.caption(
    "Upload handwritten notes or documents—or try a built-in sample—to extract text "
    "with per-line confidence percentages and character/word accuracy rates."
)

left_col, right_col = st.columns([1, 1.35], gap="medium")

with left_col:
    with st.container(border=True):
        card_header(
            "Input image",
            "Apple Vision on-device OCR",
            certified=True,
            drawer_section="handwriting",
            key_prefix="ocr_input",
        )

        uploaded_file = st.file_uploader(
            "Upload handwritten image",
            type=SUPPORTED_IMAGE_TYPES,
            key="note_uploader",
            help="Supports PNG, JPG, JPEG, WEBP, BMP, and TIFF.",
        )

        with st.container(horizontal=True):
            if st.button(
                "Try sample note",
                icon=":material/auto_awesome:",
                key="ocr_try_sample",
            ):
                sample_img, sample_expected = make_sample_note_image()
                st.session_state["ocr_sample_img"] = sample_img
                st.session_state["expected_note_text"] = sample_expected

            if st.button(
                "Clear sample",
                icon=":material/close:",
                type="tertiary",
                disabled="ocr_sample_img" not in st.session_state,
                key="ocr_clear_sample",
            ):
                st.session_state.pop("ocr_sample_img", None)

        expected_text = st.text_area(
            "Expected text (optional, for accuracy rate)",
            placeholder="Paste or type the actual text to measure character and word accuracy...",
            height=92,
            key="expected_note_text",
        )

        min_line_conf = st.slider(
            "Minimum line confidence filter (%)",
            min_value=0,
            max_value=95,
            value=0,
            key="ocr_min_line_conf",
        )

        source_image: Image.Image | None = None
        source_name = "upload"
        if uploaded_file is not None:
            source_image = Image.open(uploaded_file)
            source_name = uploaded_file.name
        elif "ocr_sample_img" in st.session_state:
            source_image = st.session_state["ocr_sample_img"]
            source_name = "sample_note"

        if source_image is not None:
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
        controls = card_header(
            "Recognition results",
            "Extracted text, confidence, and accuracy",
            key_prefix="ocr_output",
        )
        if source_image is not None and controls.button(
            "Ask AI",
            icon=":material/smart_toy:",
            type="tertiary",
            key="ocr_send_to_ai",
        ):
            st.session_state["handoff_to_assistant"] = {
                "image": source_image,
                "prompt": "Read and summarize this handwritten note with confidence scores.",
            }
            st.switch_page("app_pages/assistant.py")

        if source_image is None:
            render_empty_state(
                ":material/upload_file:",
                "Upload a handwritten note or click Try sample note",
                "Extract every line of text with confidence percentages, annotated "
                "bounding boxes, and optional accuracy verification.",
            )
        elif ocr_error is not None:
            st.error(ocr_error, title="Recognition error")
        elif ocr_result is not None:
            render_ocr_results(
                ocr_result,
                expected_text,
                min_line_conf=float(min_line_conf),
                source_name=source_name,
            )
