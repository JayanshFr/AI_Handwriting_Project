"""Main entrypoint for Vision & Handwriting AI Exhibition Studio."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_icon=":material/emoji_events:",
    layout="wide",
)

if "run_history" not in st.session_state:
    st.session_state["run_history"] = []

pages = [
    st.Page(
        "app_pages/exhibition.py",
        title="Showcase",
        icon=":material/emoji_events:",
        default=True,
        help=(
            "AI Exhibition overview with live model benchmarks, architecture diagram, "
            "and quick-launch cards for every demo station."
        ),
    ),
    st.Page(
        "app_pages/assistant.py",
        title="AI Assistant",
        icon=":material/smart_toy:",
        help=(
            "Chat with the Vision & Handwriting AI to detect objects, transcribe "
            "handwriting, classify digits, and check accuracy in one place."
        ),
    ),
    st.Page(
        "app_pages/handwriting.py",
        title="Handwriting OCR",
        icon=":material/edit_note:",
        help=(
            "Upload handwritten notes or test the built-in sample to inspect "
            "line-by-line confidence scores and character/word accuracy rates."
        ),
    ),
    st.Page(
        "app_pages/objects.py",
        title="Live Objects",
        icon=":material/category:",
        help=(
            "Detect everyday objects live on your webcam or from uploaded photos "
            "using YOLO11s on Apple Silicon MPS or Apple Vision."
        ),
    ),
    st.Page(
        "app_pages/digits.py",
        title="Digits (0-9)",
        icon=":material/pin:",
        help=(
            "Draw digits on an interactive canvas or upload digit photos for "
            "real-time MNIST CNN classification."
        ),
    ),
    st.Page(
        "app_pages/activity.py",
        title="Activity",
        icon=":material/analytics:",
        help=(
            "Review session telemetry, confidence trends, measured accuracy, "
            "and export detection history as CSV."
        ),
    ),
]

page = st.navigation(pages, position="top")
st.title(page.title, icon=page.icon, anchor=False)
page.run()
