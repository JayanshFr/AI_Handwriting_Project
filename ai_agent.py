"""AI orchestrator combining Handwriting OCR, YOLO11s objects, MNIST CNN, and optional LLMs."""

from __future__ import annotations

import base64
import io
import os
import time
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
import pandas as pd
from PIL import Image

from recognition import (
    MODEL_PATH,
    OCRDetectionResult,
    ObjectRecognitionResult,
    evaluate_object_accuracy,
    evaluate_text_accuracy,
    load_mnist_metrics,
    preprocess_digit_image,
    run_vision_ocr,
    run_yolo_objects,
)


@dataclass
class AgentStep:
    """Single tool or reasoning step recorded for transparent chat replay."""

    label: str
    detail: str


@dataclass
class AgentTurnResult:
    """Complete structured reply produced by the AI orchestrator."""

    response_text: str
    steps: list[AgentStep]
    seconds: int
    annotated_image: Image.Image | None = None
    image_alt: str = ""
    chart_option: dict[str, Any] | None = None
    chart_alt: str = ""
    context_update: dict[str, Any] = field(default_factory=dict)


def detect_requested_tasks(prompt: str, has_new_image: bool) -> list[str]:
    """Infer which vision/handwriting tools should run for the user's request."""
    lower = prompt.lower()

    wants_digit = any(
        kw in lower
        for kw in ("digit", "mnist", "single number", "0-9", "0 to 9", "classify number")
    )
    wants_ocr = any(
        kw in lower
        for kw in (
            "handwrit",
            "read",
            "text",
            "ocr",
            "note",
            "transcribe",
            "written",
            "document",
            "sentence",
            "word",
            "letter",
        )
    )
    wants_objects = any(
        kw in lower
        for kw in (
            "object",
            "detect",
            "bottle",
            "phone",
            "laptop",
            "cup",
            "person",
            "thing",
            "scene",
            "photo",
            "camera",
            "identify",
            "what is this",
            "what's in",
            "whats in",
        )
    )
    wants_all = any(
        kw in lower
        for kw in ("everything", "all", "full analysis", "both", "analyze this")
    )

    if wants_all:
        return ["objects", "ocr"]

    tasks: list[str] = []
    if wants_ocr:
        tasks.append("ocr")
    if wants_objects:
        tasks.append("objects")
    if wants_digit:
        tasks.append("digit")

    if not tasks and has_new_image:
        # Run both object detection and handwriting OCR on new unprompted/general images.
        tasks = ["objects", "ocr"]

    return tasks


def extract_expected_value(prompt: str) -> str | None:
    """Extract an optional expected target when user asks to check accuracy."""
    lower = prompt.lower()
    for marker in ("accuracy against:", "expected:", "ground truth:", "compare with:"):
        if marker in lower:
            idx = lower.index(marker) + len(marker)
            candidate = prompt[idx:].strip().strip('"').strip("'")
            if candidate:
                return candidate
    return None


def _image_to_base64_jpeg(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _call_gemini(
    prompt: str,
    tool_summary: str,
    image: Image.Image | None,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> str:
    parts: list[dict[str, Any]] = [
        {
            "text": (
                "You are the Vision & Handwriting Studio AI assistant. Answer the user clearly "
                "and concisely using the exact vision model outputs below (do not invent "
                "confidence scores or accuracy numbers).\n\n"
                f"### Tool outputs\n{tool_summary}\n\n"
                f"### User request\n{prompt}"
            )
        }
    ]
    if image is not None:
        parts.append(
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": _image_to_base64_jpeg(image),
                }
            }
        )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    resp = httpx.post(
        url,
        json={"contents": [{"parts": parts}]},
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai_compatible(
    prompt: str,
    tool_summary: str,
    image: Image.Image | None,
    base_url: str,
    api_key: str,
    model_name: str,
) -> str:
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are the Vision & Handwriting Studio AI assistant. Answer clearly and "
                "concisely grounded in the exact tool results below.\n\n"
                f"### Tool outputs\n{tool_summary}\n\n"
                f"### User request\n{prompt}"
            ),
        }
    ]
    if image is not None:
        b64 = _image_to_base64_jpeg(image)
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    resp = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers=headers,
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": content}],
        },
        timeout=45.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def stream_text_chunks(text: str) -> Generator[str, None, None]:
    """Yield word-sized chunks for smooth st.write_stream display."""
    words = text.split(" ")
    for idx, word in enumerate(words):
        yield word if idx == len(words) - 1 else word + " "
        time.sleep(0.012)


def run_ai_orchestrator(
    *,
    prompt: str,
    image: Image.Image | None,
    has_new_image: bool,
    yolo_loader: Any,
    digit_loader: Any,
    last_context: dict[str, Any],
    provider: str = "Local AI (Offline)",
    api_key: str = "",
    model_name: str = "",
) -> AgentTurnResult:
    """Route the user's request to OCR, YOLO11s, and/or MNIST CNN and build a reply."""
    started = time.perf_counter()
    steps: list[AgentStep] = []
    tasks = detect_requested_tasks(prompt, has_new_image)
    expected_target = extract_expected_value(prompt)

    if image is None and tasks:
        return AgentTurnResult(
            response_text=(
                "Attach an image using the paperclip icon in the chat box below "
                "(handwritten note, object photo, or single digit) and tell me what "
                "you want me to detect."
            ),
            steps=[
                AgentStep(
                    "Checking inputs",
                    "No image was attached or cached in this chat yet.",
                )
            ],
            seconds=max(1, round(time.perf_counter() - started)),
        )

    ocr_res: OCRDetectionResult | None = last_context.get("ocr") if not has_new_image else None
    obj_res: ObjectRecognitionResult | None = (
        last_context.get("objects") if not has_new_image else None
    )
    digit_res: dict[str, Any] | None = (
        last_context.get("digit") if not has_new_image else None
    )

    steps.append(
        AgentStep(
            "Routing request",
            f"Selected tools: {', '.join(tasks) if tasks else 'follow-up on cached results'}",
        )
    )

    annotated_img: Image.Image | None = None
    image_alt = ""
    chart_option: dict[str, Any] | None = None
    chart_alt = ""

    if image is not None and "objects" in tasks:
        yolo_model, yolo_device = yolo_loader()
        obj_res = run_yolo_objects(
            image,
            yolo_model,
            yolo_device,
            min_confidence_pct=25.0,
            imgsz=640,
            annotate=True,
        )
        steps.append(
            AgentStep(
                "YOLO11s object detector",
                (
                    f"Detected {len(obj_res.detections)} box(es) in "
                    f"{obj_res.elapsed_ms:.0f} ms — featured: {obj_res.top_label} "
                    f"({obj_res.top_confidence_pct:.1f}%)"
                ),
            )
        )
        if obj_res.detections:
            annotated_img = obj_res.annotated_image
            image_alt = (
                f"Annotated image with {len(obj_res.detections)} detected object boxes"
            )
            chart_df = pd.DataFrame(
                {
                    "Object": [c.label for c in obj_res.classifications[:8]],
                    "Confidence": [
                        round(c.confidence_pct / 100.0, 4)
                        for c in obj_res.classifications[:8]
                    ],
                }
            )
            chart_option = {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": [
                    {"type": "bar", "encode": {"x": "Object", "y": "Confidence"}}
                ],
            }
            chart_alt = (
                f"Detected objects led by {obj_res.top_label} at "
                f"{obj_res.top_confidence_pct:.1f} percent confidence"
            )

    if image is not None and "ocr" in tasks:
        ocr_res = run_vision_ocr(image)
        steps.append(
            AgentStep(
                "Apple Vision Handwriting OCR",
                (
                    f"Found {len(ocr_res.lines)} line(s) with "
                    f"{ocr_res.average_confidence_pct:.1f}% average confidence"
                ),
            )
        )
        if ocr_res.lines and (annotated_img is None or "objects" not in tasks):
            annotated_img = ocr_res.annotated_image
            image_alt = (
                f"Handwritten image with {len(ocr_res.lines)} recognized text lines"
            )
            chart_df = pd.DataFrame(
                {
                    "Line": [f"Line {line.line_number}" for line in ocr_res.lines],
                    "Confidence": [
                        round(line.confidence_pct / 100.0, 4)
                        for line in ocr_res.lines
                    ],
                }
            )
            chart_option = {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": [
                    {"type": "bar", "encode": {"x": "Line", "y": "Confidence"}}
                ],
            }
            chart_alt = (
                f"OCR confidence across {len(ocr_res.lines)} lines, averaging "
                f"{ocr_res.average_confidence_pct:.1f} percent"
            )

    if image is not None and "digit" in tasks and MODEL_PATH.exists():
        processed = preprocess_digit_image(image, invert_mode="auto")
        if processed is not None:
            digit_model = digit_loader()
            arr = (np.asarray(processed, dtype="float32") / 255.0).reshape(1, 28, 28, 1)
            probs = digit_model.predict(arr, verbose=0)[0]
            pred_digit = int(np.argmax(probs))
            conf_pct = float(np.max(probs) * 100.0)
            metrics = load_mnist_metrics()
            test_acc = (
                float(metrics["test_accuracy"]) * 100.0 if metrics is not None else None
            )
            digit_res = {
                "digit": pred_digit,
                "confidence_pct": conf_pct,
                "model_test_accuracy_pct": test_acc,
                "probabilities": [float(p) for p in probs],
            }
            steps.append(
                AgentStep(
                    "MNIST CNN digit classifier",
                    f"Predicted digit {pred_digit} ({conf_pct:.2f}% confidence)",
                )
            )
            chart_df = pd.DataFrame(
                {
                    "Digit": [str(d) for d in range(10)],
                    "Confidence": [round(float(p), 4) for p in probs],
                }
            )
            chart_option = {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": [
                    {"type": "bar", "encode": {"x": "Digit", "y": "Confidence"}}
                ],
            }
            chart_alt = (
                f"Digit probability distribution peaking at {pred_digit} with "
                f"{conf_pct:.1f} percent confidence"
            )

    # Build grounded tool summary for local response or optional multimodal LLM synthesis.
    summary_sections: list[str] = []

    if obj_res is not None and ("objects" in tasks or (not tasks and obj_res.detections)):
        if obj_res.classifications:
            items_md = "\n".join(
                f"- **{c.label}** ({c.count}x) — **{c.confidence_pct:.1f}%** confidence"
                for c in obj_res.classifications[:8]
            )
            sec = (
                f"### Object Detection (YOLO11s · {obj_res.elapsed_ms:.0f} ms)\n"
                f"**Featured object:** `{obj_res.top_label}` ({obj_res.top_confidence_pct:.1f}% confidence)\n\n"
                f"{items_md}"
            )
            if expected_target:
                obj_acc = evaluate_object_accuracy(obj_res, expected_target)
                sec += (
                    f"\n\n**Accuracy check (`{expected_target}`):** "
                    f"**{obj_acc.accuracy_pct:.0f}%** ({obj_acc.status_label})"
                )
            summary_sections.append(sec)
        else:
            summary_sections.append(
                "### Object Detection (YOLO11s)\nNo everyday COCO objects crossed the 25% confidence threshold."
            )

    if ocr_res is not None and ("ocr" in tasks or (not tasks and ocr_res.lines)):
        if ocr_res.lines:
            lines_md = "\n".join(
                f"- Line {line.line_number}: `{line.text}` (**{line.confidence_pct:.1f}%** confidence)"
                for line in ocr_res.lines
            )
            sec = (
                f"### Handwriting & Text OCR (Apple Vision)\n"
                f"**Average confidence:** {ocr_res.average_confidence_pct:.1f}% across {len(ocr_res.lines)} line(s)\n\n"
                f"**Extracted text:**\n```\n{ocr_res.full_text}\n```\n\n"
                f"{lines_md}"
            )
            if expected_target:
                text_acc = evaluate_text_accuracy(ocr_res.full_text, expected_target)
                sec += (
                    f"\n\n**Accuracy check:** Character accuracy **{text_acc.char_accuracy_pct:.1f}%** · "
                    f"Word accuracy **{text_acc.word_accuracy_pct:.1f}%**"
                )
            summary_sections.append(sec)
        elif "ocr" in tasks:
            summary_sections.append(
                "### Handwriting & Text OCR (Apple Vision)\nNo readable handwriting or text was detected in this image."
            )

    if digit_res is not None and ("digit" in tasks or not tasks):
        acc_note = (
            f" · Model MNIST test accuracy: **{digit_res['model_test_accuracy_pct']:.2f}%**"
            if digit_res.get("model_test_accuracy_pct") is not None
            else ""
        )
        sec = (
            f"### Handwritten Digit Classifier (MNIST CNN)\n"
            f"**Predicted digit:** `{digit_res['digit']}` — **{digit_res['confidence_pct']:.2f}%** confidence"
            f"{acc_note}"
        )
        if expected_target and expected_target.isdigit():
            match = str(digit_res["digit"]) == expected_target
            sec += (
                f"\n\n**Sample accuracy (`{expected_target}`):** **{'100%' if match else '0%'}**"
            )
        summary_sections.append(sec)

    local_summary = (
        "\n\n".join(summary_sections)
        if summary_sections
        else (
            "I am ready to analyze handwriting, objects, or digits. Attach an image in "
            "the chat box and ask something like *\"Read this note\"*, *\"Detect objects\"*, "
            "or *\"Analyze everything in this image\"*."
        )
    )

    final_text = local_summary
    resolved_key = api_key.strip()

    if provider == "Gemini" and resolved_key:
        try:
            final_text = _call_gemini(
                prompt=prompt,
                tool_summary=local_summary,
                image=image,
                api_key=resolved_key,
                model_name=model_name or "gemini-2.5-flash",
            )
            steps.append(AgentStep("Gemini synthesis", f"Generated response with {model_name or 'gemini-2.5-flash'}"))
        except Exception as exc:
            steps.append(AgentStep("Gemini fallback", f"Used local results ({exc})"))
    elif provider == "OpenAI" and resolved_key:
        try:
            final_text = _call_openai_compatible(
                prompt=prompt,
                tool_summary=local_summary,
                image=image,
                base_url="https://api.openai.com/v1",
                api_key=resolved_key,
                model_name=model_name or "gpt-4o-mini",
            )
            steps.append(AgentStep("OpenAI synthesis", f"Generated response with {model_name or 'gpt-4o-mini'}"))
        except Exception as exc:
            steps.append(AgentStep("OpenAI fallback", f"Used local results ({exc})"))
    elif provider == "Ollama (Local)":
        try:
            final_text = _call_openai_compatible(
                prompt=prompt,
                tool_summary=local_summary,
                image=image,
                base_url=os.environ.get("OLLAMA_HOST", "http://localhost:11434") + "/v1",
                api_key="ollama",
                model_name=model_name or "llama3.2-vision",
            )
            steps.append(AgentStep("Ollama synthesis", f"Generated response with {model_name or 'llama3.2-vision'}"))
        except Exception as exc:
            steps.append(AgentStep("Ollama fallback", f"Used local results ({exc})"))

    elapsed_sec = max(1, round(time.perf_counter() - started))
    return AgentTurnResult(
        response_text=final_text,
        steps=steps,
        seconds=elapsed_sec,
        annotated_image=annotated_img,
        image_alt=image_alt,
        chart_option=chart_option,
        chart_alt=chart_alt,
        context_update={
            "image": image,
            "ocr": ocr_res,
            "objects": obj_res,
            "digit": digit_res,
        },
    )
