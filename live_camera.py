"""CCv2 live webcam component with real-time bounding-box overlay."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

_HTML = """
<div class="cam-shell">
  <div class="cam-stage">
    <video id="cam-video" autoplay playsinline muted></video>
    <canvas id="cam-overlay"></canvas>
    <div id="cam-pill" class="cam-pill">Starting camera...</div>
  </div>
  <div id="cam-error" class="cam-error" hidden>
    <div id="cam-error-text" class="cam-error-text"></div>
    <button id="cam-retry" type="button" class="cam-btn">Retry camera</button>
  </div>
</div>
"""

_CSS = """
.cam-shell {
  font-family: var(--st-font, system-ui, sans-serif);
  color: var(--st-text-color, #09090b);
  width: 100%;
}

.cam-stage {
  position: relative;
  width: 100%;
  aspect-ratio: 4 / 3;
  background: #09090b;
  border: 1px solid var(--st-border-color, #27272a);
  border-radius: var(--st-base-radius, 8px);
  overflow: hidden;
}

#cam-video {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

#cam-overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}

.cam-pill {
  position: absolute;
  top: 10px;
  left: 10px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.02em;
  background: rgba(9, 9, 11, 0.72);
  color: #fafafa;
  border: 1px solid rgba(255, 255, 255, 0.18);
  backdrop-filter: blur(6px);
}

.cam-pill.is-live {
  border-color: rgba(34, 197, 94, 0.6);
}

.cam-error {
  margin-top: 8px;
  padding: 10px 12px;
  border-radius: var(--st-base-radius, 8px);
  border: 1px solid var(--st-red-color, #dc2626);
  background: var(--st-red-background-color, rgba(220, 38, 38, 0.08));
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.cam-error[hidden] {
  display: none;
}

.cam-error-text {
  font-size: 13px;
  color: var(--st-text-color, #09090b);
}

.cam-btn {
  border: 1px solid var(--st-border-color, #e4e4e7);
  background: var(--st-primary-color, #18181b);
  color: #ffffff;
  border-radius: var(--st-button-radius, 8px);
  padding: 6px 12px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
}
"""

_JS = """
const INSTANCES = new WeakMap();

const BOX_PALETTE = [
  "#16a34a",
  "#2563eb",
  "#ea580c",
  "#7c3aed",
  "#0d9488",
  "#db2777",
  "#ca8a04",
  "#0891b2",
];

function colorForLabel(label) {
  if (label === "Person") return "#2563eb";
  if (label === "Face") return "#7c3aed";
  let hash = 0;
  for (let i = 0; i < label.length; i += 1) {
    hash += label.charCodeAt(i);
  }
  return BOX_PALETTE[hash % BOX_PALETTE.length];
}

function drawDetections(state) {
  const { video, overlay, detections } = state;
  const rect = overlay.getBoundingClientRect();
  const displayW = Math.max(1, Math.round(rect.width || video.clientWidth || 640));
  const displayH = Math.max(1, Math.round(rect.height || video.clientHeight || 480));
  if (overlay.width !== displayW || overlay.height !== displayH) {
    overlay.width = displayW;
    overlay.height = displayH;
  }

  const ctx = overlay.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, displayW, displayH);

  if (!state.active || !Array.isArray(detections) || detections.length === 0) {
    return;
  }

  const vidW = video.videoWidth || displayW;
  const vidH = video.videoHeight || displayH;
  const scale = Math.max(displayW / vidW, displayH / vidH);
  const renderedW = vidW * scale;
  const renderedH = vidH * scale;
  const offsetX = (displayW - renderedW) / 2;
  const offsetY = (displayH - renderedH) / 2;

  ctx.font = "600 12px Inter, system-ui, sans-serif";
  ctx.textBaseline = "middle";

  for (const det of detections) {
    const x = offsetX + det.x * renderedW;
    const y = offsetY + det.y * renderedH;
    const w = det.width * renderedW;
    const h = det.height * renderedH;
    const color = colorForLabel(det.label || "");

    ctx.lineWidth = 2.5;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, w, h);

    const text = `${det.label} ${Math.round(det.confidence)}%`;
    const padX = 6;
    const tagW = Math.ceil(ctx.measureText(text).width) + padX * 2;
    const tagH = 22;
    const tagX = Math.max(0, Math.min(x, displayW - tagW));
    const tagY = y >= tagH + 2 ? y - tagH - 2 : Math.min(y + 4, displayH - tagH);

    ctx.fillStyle = color;
    ctx.fillRect(tagX, tagY, tagW, tagH);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(text, tagX + padX, tagY + tagH / 2);
  }
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;

  let state = INSTANCES.get(parentElement);
  if (!state) {
    const video = parentElement.querySelector("#cam-video");
    const overlay = parentElement.querySelector("#cam-overlay");
    const pill = parentElement.querySelector("#cam-pill");
    const errorBox = parentElement.querySelector("#cam-error");
    const errorText = parentElement.querySelector("#cam-error-text");
    const retryBtn = parentElement.querySelector("#cam-retry");

    if (!video || !overlay || !pill || !errorBox || !errorText || !retryBtn) {
      return;
    }

    const captureCanvas = document.createElement("canvas");
    state = {
      video,
      overlay,
      pill,
      errorBox,
      errorText,
      retryBtn,
      captureCanvas,
      stream: null,
      starting: false,
      unmounted: false,
      timerId: null,
      seq: 0,
      inFlight: false,
      lastSendAt: 0,
      active: false,
      mirror: true,
      intervalMs: 180,
      detections: [],
    };
    INSTANCES.set(parentElement, state);

    const clearTimer = () => {
      if (state.timerId !== null) {
        clearTimeout(state.timerId);
        state.timerId = null;
      }
    };

    const stopCamera = () => {
      clearTimer();
      state.inFlight = false;
      if (state.stream) {
        for (const track of state.stream.getTracks()) {
          track.stop();
        }
        state.stream = null;
      }
      state.video.srcObject = null;
      drawDetections(state);
    };

    const scheduleNext = (delayMs) => {
      clearTimer();
      if (state.unmounted || !state.active) return;
      state.timerId = setTimeout(captureAndSend, Math.max(80, delayMs));
    };

    const captureAndSend = () => {
      if (state.unmounted || !state.active || !state.stream) return;
      if (state.video.readyState < 2 || !state.video.videoWidth) {
        scheduleNext(150);
        return;
      }
      const now = Date.now();
      if (state.inFlight && now - state.lastSendAt < 1800) {
        scheduleNext(120);
        return;
      }

      const targetW = Math.min(480, state.video.videoWidth);
      const targetH = Math.max(
        1,
        Math.round((state.video.videoHeight / state.video.videoWidth) * targetW)
      );
      if (
        state.captureCanvas.width !== targetW ||
        state.captureCanvas.height !== targetH
      ) {
        state.captureCanvas.width = targetW;
        state.captureCanvas.height = targetH;
      }

      const ctx = state.captureCanvas.getContext("2d");
      if (!ctx) return;
      ctx.save();
      if (state.mirror) {
        ctx.translate(targetW, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(state.video, 0, 0, targetW, targetH);
      ctx.restore();

      const dataUrl = state.captureCanvas.toDataURL("image/jpeg", 0.72);
      state.seq += 1;
      state.inFlight = true;
      state.lastSendAt = now;
      setTriggerValue("frame", { dataUrl, seq: state.seq, ts: now });
      scheduleNext(1850);
    };

    const startCamera = async () => {
      if (state.starting || state.stream || state.unmounted || !state.active) return;
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        state.errorText.textContent =
          "Camera access requires a modern browser on localhost or HTTPS.";
        state.errorBox.hidden = false;
        state.pill.textContent = "UNAVAILABLE";
        state.pill.classList.remove("is-live");
        return;
      }

      state.starting = true;
      state.errorBox.hidden = true;
      state.pill.textContent = "Starting camera...";
      state.pill.classList.remove("is-live");

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "environment",
            width: { ideal: 640 },
            height: { ideal: 480 },
          },
          audio: false,
        });
        if (state.unmounted || !state.active) {
          for (const track of stream.getTracks()) track.stop();
          state.starting = false;
          return;
        }
        state.stream = stream;
        state.video.srcObject = stream;
        await state.video.play();
        state.starting = false;
        scheduleNext(120);
      } catch (err) {
        state.starting = false;
        const msg =
          err && err.name === "NotAllowedError"
            ? "Camera permission denied. Allow camera access in your browser and click Retry."
            : "Could not access webcam. Check camera connection and click Retry.";
        state.errorText.textContent = msg;
        state.errorBox.hidden = false;
        state.pill.textContent = "CAMERA BLOCKED";
        state.pill.classList.remove("is-live");
      }
    };

    state.startCamera = startCamera;
    state.stopCamera = stopCamera;
    state.scheduleNext = scheduleNext;
    retryBtn.onclick = () => {
      stopCamera();
      startCamera();
    };
  }

  state.unmounted = false;
  state.active = Boolean(data?.active);
  state.mirror = Boolean(data?.mirror ?? true);
  state.intervalMs = Number(data?.intervalMs ?? 180);
  state.detections = Array.isArray(data?.detections) ? data.detections : [];
  state.video.style.transform = state.mirror ? "scaleX(-1)" : "none";

  const ackSeq = Number(data?.ackSeq ?? 0);
  if (state.inFlight && ackSeq >= state.seq) {
    state.inFlight = false;
    if (state.active && state.stream) {
      state.scheduleNext(state.intervalMs);
    }
  }

  if (state.active) {
    const latency = data?.elapsedMs ? `${Math.round(data.elapsedMs)} ms` : "LIVE";
    state.pill.textContent = state.stream ? `LIVE · ${latency}` : "Starting camera...";
    state.pill.classList.toggle("is-live", Boolean(state.stream));
    if (!state.stream && !state.starting) {
      state.startCamera();
    }
  } else {
    state.pill.textContent = "PAUSED";
    state.pill.classList.remove("is-live");
    if (state.stream) {
      state.stopCamera();
    }
  }

  drawDetections(state);

  return () => {
    state.unmounted = true;
    state.stopCamera();
  };
}
"""

_LIVE_CAMERA_COMPONENT = st.components.v2.component(
    "live_object_camera",
    html=_HTML,
    css=_CSS,
    js=_JS,
    isolate_styles=True,
)


def live_object_camera(
    *,
    active: bool,
    mirror: bool,
    interval_ms: int,
    detections: list[dict[str, Any]],
    ack_seq: int,
    elapsed_ms: float,
    key: str = "live_object_camera",
    on_frame_change: Callable[[], None] | None = None,
):
    """Mount the live webcam overlay component and return its trigger payload."""
    return _LIVE_CAMERA_COMPONENT(
        key=key,
        data={
            "active": active,
            "mirror": mirror,
            "intervalMs": interval_ms,
            "detections": detections,
            "ackSeq": ack_seq,
            "elapsedMs": elapsed_ms,
        },
        on_frame_change=on_frame_change or (lambda: None),
        width="stretch",
        height="content",
    )
