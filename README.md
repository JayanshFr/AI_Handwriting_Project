# Vision & Handwriting Studio

A Streamlit web application for handwriting recognition, live webcam object detection, and handwritten digit classification.

## Features

- **Unified AI Assistant:** Chat interface (`Local AI` offline tool-orchestrator by default, with optional `Gemini`, `OpenAI`, or `Ollama` integration) that accepts uploaded images and automatically routes to Handwriting OCR, YOLO11s Object Detection, and MNIST Digit classification with step-by-step tool calls, confidence scores, and accuracy checks.
- **Handwriting OCR:** Upload handwritten notes or documents to extract text with per-line confidence percentages, bounding boxes, CSV/TXT export, and optional character/word accuracy calculation (`Apple Vision` via `vision_ocr.swift`).
- **Live & Uploaded Object Detection:** Real-time webcam bounding-box detection and uploaded-image object detection powered by **YOLO11s** (80 everyday objects on Apple Silicon `MPS` / CPU) with an optional **Apple Vision** broad-category mode.
- **Handwritten Digit Classification (`0`–`9`):** Upload a single-digit image or draw on the interactive canvas using a custom CNN trained on MNIST (`99.14%` test accuracy).

## Setup (macOS)

1. Install Python dependencies:
   ```bash
   python3 -m venv venv_stable
   ./venv_stable/bin/pip install -r requirements.txt
   ```
2. Compile the native macOS Vision helper:
   ```bash
   swiftc -O vision_ocr.swift -o vision_ocr
   ```
3. (Optional) Re-train the MNIST CNN model:
   ```bash
   ./venv_stable/bin/python train_model.py
   ```
4. Run the app:
   ```bash
   ./venv_stable/bin/streamlit run app.py --server.port 8501
   ```
