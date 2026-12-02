"""Single handwritten digit classification (Draw live or Upload photo)."""

from __future__ import annotations

import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from recognition import preprocess_digit_image
from studio_shared import (
    SUPPORTED_IMAGE_TYPES,
    card_header,
    make_sample_digit_image,
    render_digit_prediction,
    render_empty_state,
)

st.caption(
    "Classify single digits (0-9) using our custom MNIST CNN trained to 99.14% test "
    "accuracy—either draw live or upload a digit photo."
)

digit_mode = st.segmented_control(
    "Digit input method",
    [":material/draw: Draw live", ":material/upload_file: Upload photo"],
    default=":material/draw: Draw live",
    label_visibility="collapsed",
    key="digit_input_mode",
)

if digit_mode == ":material/draw: Draw live":
    left_col, right_col = st.columns([1, 1.35], gap="medium")
    with left_col:
        with st.container(border=True):
            card_header(
                "Drawing canvas",
                "Draw a single digit 0-9 in white",
                certified=True,
                drawer_section="digits",
                key_prefix="digit_draw_in",
            )
            stroke_w = st.slider(
                "Brush thickness (px)",
                min_value=10,
                max_value=32,
                value=18,
                key="digit_brush_width",
            )
            canvas_result = st_canvas(
                fill_color="rgba(255, 165, 0, 0.3)",
                stroke_width=stroke_w,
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
            card_header(
                "CNN prediction",
                "Normalized 28x28 input & class probabilities",
                key_prefix="digit_draw_out",
            )
            if canvas_result.image_data is not None:
                canvas_img = Image.fromarray(
                    canvas_result.image_data.astype("uint8"), "RGBA"
                )
                processed = preprocess_digit_image(canvas_img, invert_mode="keep")
                if processed is not None:
                    render_digit_prediction(processed, source_name="draw_canvas")
                else:
                    render_empty_state(
                        ":material/draw:",
                        "Waiting for a drawing",
                        "Draw any digit (0-9) on the canvas to run live CNN prediction.",
                    )
            else:
                render_empty_state(
                    ":material/draw:",
                    "Waiting for a drawing",
                    "Draw any digit (0-9) on the canvas to run live CNN prediction.",
                )
else:
    left_col, right_col = st.columns([1, 1.35], gap="medium")
    with left_col:
        with st.container(border=True):
            card_header(
                "Digit photo input",
                "Works on paper or dark backgrounds",
                certified=True,
                drawer_section="digits",
                key_prefix="digit_up_in",
            )
            uploaded_digit = st.file_uploader(
                "Upload single-digit image (0-9)",
                type=SUPPORTED_IMAGE_TYPES,
                key="digit_uploader",
            )
            with st.container(horizontal=True):
                if st.button(
                    "Sample digit 7",
                    icon=":material/auto_awesome:",
                    key="digit_sample_7",
                ):
                    img, exp = make_sample_digit_image(7)
                    st.session_state["digit_sample_img"] = img
                    st.session_state["expected_digit_select"] = exp

                if st.button(
                    "Sample digit 3",
                    icon=":material/auto_awesome:",
                    key="digit_sample_3",
                ):
                    img, exp = make_sample_digit_image(3)
                    st.session_state["digit_sample_img"] = img
                    st.session_state["expected_digit_select"] = exp

                if st.button(
                    "Clear",
                    icon=":material/close:",
                    type="tertiary",
                    disabled="digit_sample_img" not in st.session_state,
                    key="digit_clear_sample",
                ):
                    st.session_state.pop("digit_sample_img", None)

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

            raw_digit_img: Image.Image | None = None
            source_name = "upload"
            if uploaded_digit is not None:
                raw_digit_img = Image.open(uploaded_digit)
                source_name = uploaded_digit.name
            elif "digit_sample_img" in st.session_state:
                raw_digit_img = st.session_state["digit_sample_img"]
                source_name = "sample_digit"

            if raw_digit_img is not None:
                st.image(
                    raw_digit_img,
                    caption="Uploaded digit",
                    alt="Uploaded single handwritten digit image",
                    width="stretch",
                )

    with right_col:
        with st.container(border=True):
            card_header(
                "CNN prediction",
                "MNIST model confidence & sample accuracy",
                key_prefix="digit_up_out",
            )
            if raw_digit_img is None:
                render_empty_state(
                    ":material/pin:",
                    "Upload a digit photo or click a sample button",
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
                    render_digit_prediction(
                        processed, expected_digit=expected, source_name=source_name
                    )
                else:
                    st.warning(
                        "Could not isolate a digit stroke. Try switching Stroke "
                        "contrast between Auto, Invert, and Keep.",
                        title="No stroke found",
                    )
