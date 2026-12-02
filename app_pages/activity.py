"""Session telemetry and prediction history dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from studio_shared import render_empty_state

st.caption(
    "Live session metrics, confidence trends, and exportable log across all "
    "handwriting, object detection, digit, and AI assistant runs."
)

history = st.session_state.get("run_history", [])

if not history:
    with st.container(border=True):
        render_empty_state(
            ":material/analytics:",
            "No detections recorded in this session yet",
            "Run an analysis in AI Assistant, Handwriting OCR, Live Objects, or Digits "
            "and your confidence, accuracy, and latency telemetry will appear here.",
        )
else:
    df = pd.DataFrame(history)

    modes = sorted(df["Mode"].unique().tolist())
    with st.container(horizontal=True, vertical_alignment="center"):
        selected_modes = st.pills(
            "Filter by mode",
            modes,
            selection_mode="multi",
            key="activity_mode_filter",
        )
        if st.button(
            "Clear history",
            icon=":material/delete_sweep:",
            type="tertiary",
            key="activity_clear",
        ):
            st.session_state["run_history"] = []
            st.session_state.pop("last_recorded_signature", None)
            st.rerun()

    filtered = df[df["Mode"].isin(selected_modes)] if selected_modes else df
    avg_conf = float(filtered["Confidence (%)"].mean())
    acc_series = filtered["Accuracy (%)"].dropna()
    avg_acc = f"{acc_series.mean():.1f}%" if not acc_series.empty else "—"
    lat_series = filtered["Latency (ms)"].dropna()
    avg_lat = f"{lat_series.mean():.0f} ms" if not lat_series.empty else "—"

    with st.grid(4, gap="medium"):
        st.metric(
            "Total runs",
            str(len(filtered)),
            border=True,
            height="stretch",
        )
        st.metric(
            "Average confidence",
            f"{avg_conf:.1f}%",
            chart_data=filtered["Confidence (%)"].tail(12).tolist(),
            chart_type="area",
            border=True,
            height="stretch",
        )
        st.metric(
            "Measured accuracy",
            avg_acc,
            delta=f"{len(acc_series)} checked",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Average latency",
            avg_lat,
            border=True,
            height="stretch",
        )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Detection log", icon=":material/history:")
            st.download_button(
                "Export CSV",
                data=filtered.to_csv(index=False),
                file_name="studio_activity_log.csv",
                mime="text/csv",
                icon=":material/download:",
            )

        st.dataframe(
            filtered.iloc[::-1],
            column_config={
                "Confidence (%)": st.column_config.ProgressColumn(
                    "Confidence",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
                "Accuracy (%)": st.column_config.ProgressColumn(
                    "Accuracy",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
                "Latency (ms)": st.column_config.NumberColumn(
                    "Latency",
                    format="%d ms",
                ),
            },
            hide_index=True,
            alt="Chronological session log of AI, OCR, object detection, and digit predictions",
        )
