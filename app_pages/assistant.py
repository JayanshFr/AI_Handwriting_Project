"""AI Assistant chat page that orchestrates OCR, YOLO11s, and MNIST CNN."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from PIL import Image

from ai_agent import run_ai_orchestrator, stream_text_chunks
from studio_shared import (
    SUPPORTED_IMAGE_TYPES,
    get_sample_object_image,
    load_digit_model,
    load_yolo_detector,
    make_sample_digit_image,
    make_sample_note_image,
    open_model_drawer,
    record_run,
    resolve_secret_or_env,
)

AI_SUGGESTIONS = {
    ":material/document_scanner: Analyze everything": (
        "Analyze everything in this image: detect objects and read any handwriting."
    ),
    ":material/edit_note: Read handwriting": (
        "Read the handwritten text in this image with confidence scores."
    ),
    ":material/category: Detect objects": (
        "Detect all objects in this image with bounding boxes and confidence percentages."
    ),
    ":material/pin: Classify digit (0-9)": (
        "Classify the single handwritten digit (0-9) in this image."
    ),
}

if "ai_messages" not in st.session_state:
    st.session_state["ai_messages"] = []
if "ai_last_context" not in st.session_state:
    st.session_state["ai_last_context"] = {}

messages: list[dict[str, Any]] = st.session_state["ai_messages"]
last_context: dict[str, Any] = st.session_state["ai_last_context"]

# Accept handoffs sent from Handwriting OCR or Live Objects pages.
handoff = st.session_state.pop("handoff_to_assistant", None)
if isinstance(handoff, dict) and handoff.get("image") is not None:
    st.session_state["ai_staged_image"] = handoff["image"]
    st.session_state["ai_staged_prompt"] = handoff.get(
        "prompt", "Analyze everything in this image."
    )

with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(
        "Attach an image below or load a sample — the AI automatically runs "
        "Handwriting OCR, YOLO11s Object Detection, and MNIST Digit classification."
    )
    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
        sample_pick = st.menu_button(
            "Try sample",
            [
                ":material/edit_note: Handwritten note",
                ":material/directions_bus: Street objects photo",
                ":material/pin: Handwritten digit 7",
            ],
            icon=":material/auto_awesome:",
            key="ai_sample_menu",
        )
        if sample_pick == ":material/edit_note: Handwritten note":
            img, exp = make_sample_note_image()
            st.session_state["ai_staged_image"] = img
            st.session_state["ai_staged_prompt"] = (
                f"Read the handwriting and check accuracy against: {exp}"
            )
        elif sample_pick == ":material/directions_bus: Street objects photo":
            img, exp = get_sample_object_image()
            st.session_state["ai_staged_image"] = img
            st.session_state["ai_staged_prompt"] = (
                f"Detect all objects in this photo and check accuracy against: {exp}"
            )
        elif sample_pick == ":material/pin: Handwritten digit 7":
            img, exp = make_sample_digit_image(7)
            st.session_state["ai_staged_image"] = img
            st.session_state["ai_staged_prompt"] = (
                f"Classify this single digit and check accuracy against: {exp}"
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
                st.caption(
                    "Runs 100% locally with Apple Vision OCR, YOLO11s, and MNIST CNN."
                )

        if st.button("Model info", icon=":material/info:", type="tertiary", key="ai_info_btn"):
            open_model_drawer("assistant")

        if st.button(
            "Clear",
            icon=":material/delete_sweep:",
            type="tertiary",
            disabled=not messages,
            key="ai_clear_chat",
        ):
            st.session_state["ai_messages"] = []
            st.session_state["ai_last_context"] = {}
            st.session_state.pop("ai_staged_image", None)
            st.session_state.pop("ai_staged_prompt", None)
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
        submission.text if hasattr(submission, "text") else str(submission)
    ).strip()
    files = getattr(submission, "files", None) or []
    if files:
        uploaded_img = Image.open(files[0]).convert("RGB")
    if not prompt_text and uploaded_img is not None:
        prompt_text = "Analyze everything in this image."
elif st.session_state.get("ai_staged_image") is not None:
    uploaded_img = st.session_state.pop("ai_staged_image")
    prompt_text = st.session_state.pop(
        "ai_staged_prompt", "Analyze everything in this image."
    )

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
        resolved_key = resolve_secret_or_env("GEMINI_API_KEY")
    elif not resolved_key and provider == "OpenAI":
        resolved_key = resolve_secret_or_env("OPENAI_API_KEY")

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

    record_run(
        signature=f"ai:{assistant_msg_id}",
        mode="AI Assistant",
        engine=provider,
        summary=prompt_text[:48],
        confidence_pct=100.0,
        latency_ms=float(turn.seconds * 1000),
    )

    if turn.context_update:
        st.session_state["ai_last_context"] = turn.context_update

    messages.append(
        {
            "id": assistant_msg_id,
            "role": "assistant",
            "content": str(streamed_reply),
            "steps": [{"label": s.label, "detail": s.detail} for s in turn.steps],
            "seconds": turn.seconds,
            "annotated_image": turn.annotated_image,
            "image_alt": turn.image_alt,
            "chart": turn.chart_option,
            "chart_alt": turn.chart_alt,
        }
    )
    st.rerun()
