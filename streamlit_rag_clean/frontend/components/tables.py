"""Complaint tables with color-coded urgency, status and sentiment."""

import pandas as pd
import streamlit as st

from components import theme as t

RECENT_COLUMNS = {
    "complaint_id": "Complaint ID",
    "text": "Complaint Text",
    "department": "Department",
    "sentiment": "Sentiment",
    "urgency": "Urgency",
    "created_at": "Date",
    "status_label": "Status",
}

MANAGEMENT_COLUMNS = {
    "complaint_id": "Complaint ID",
    "text": "Complaint Text / Transcript",
    "source": "Source",
    "department": "Department",
    "sentiment": "Sentiment",
    "urgency": "Urgency",
    "needs_review": "Needs Review",
    "created_at": "Date",
    "status_label": "Status",
}


def _urgency_cell_style(value: str) -> str:
    if value not in t.URGENCY_BG:
        return ""
    return f"background-color: {t.URGENCY_BG[value]}; color: {t.URGENCY_TEXT[value]}; font-weight: 600;"


def _status_cell_style(value: str) -> str:
    if value not in t.STATUS_STYLE:
        return ""
    background, text = t.STATUS_STYLE[value]
    return f"background-color: {background}; color: {text}; font-weight: 600;"


def _sentiment_cell_style(value: str) -> str:
    if value not in t.SENTIMENT_TEXT:
        return ""
    return f"color: {t.SENTIMENT_TEXT[value]}; font-weight: 600;"


def _build_display_table(complaints: pd.DataFrame, column_map: dict) -> pd.DataFrame:
    display = complaints[list(column_map)].rename(columns=column_map).copy()
    display["Date"] = pd.to_datetime(display["Date"]).dt.strftime("%d %b %Y, %H:%M")
    if "Needs Review" in display.columns:
        display["Needs Review"] = display["Needs Review"].map({True: "Yes", False: "No"}).fillna("No")
    return display


def _apply_cell_styles(display: pd.DataFrame):
    """Color only the columns that exist in this table."""
    styled = display.style
    column_styles = {
        "Urgency": _urgency_cell_style,
        "Status": _status_cell_style,
        "Sentiment": _sentiment_cell_style,
    }
    for column, style_function in column_styles.items():
        if column in display.columns:
            styled = styled.map(style_function, subset=[column])
    return styled


def _show_table(display: pd.DataFrame, text_column: str) -> None:
    st.dataframe(
        _apply_cell_styles(display),
        hide_index=True,
        column_config={text_column: st.column_config.TextColumn(width="large")},
    )


def render_recent_table(complaints: pd.DataFrame) -> None:
    if complaints.empty:
        st.info("No complaints match the selected filters.")
        return
    display = _build_display_table(complaints, RECENT_COLUMNS)
    _show_table(display, "Complaint Text")


def render_complaints_table(complaints: pd.DataFrame) -> None:
    if complaints.empty:
        st.info("No complaints match the current search or filters.")
        return
    display = _build_display_table(complaints, MANAGEMENT_COLUMNS)
    _show_table(display, "Complaint Text / Transcript")
