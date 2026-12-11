"""Display of complaint details and analysis results. Every value shown comes from the backend response."""

from html import escape

import pandas as pd
import streamlit as st

from components import theme as t
from components.rtl import RTL_CSS, RTL_MARKER

NOT_SET = "Not set"


def _has_value(value) -> bool:
    if value is None:
        return False
    return not (isinstance(value, float) and pd.isna(value))


def _result_card(label: str, value_html: str) -> str:
    return (
        '<div class="card">'
        f'<div class="card-label">{label}</div>'
        f'<div class="card-value text-value">{value_html}</div>'
        "</div>"
    )


def _pill(text: str, background: str, foreground: str) -> str:
    return (
        f'<span class="urgency-badge" style="{t.pill_style(background, foreground)}">'
        f"{escape(text)}</span>"
    )


def _urgency_pill(urgency) -> str:
    if urgency in t.URGENCY_BG:
        return _pill(urgency, t.URGENCY_BG[urgency], t.URGENCY_TEXT[urgency])
    return _pill(urgency or NOT_SET, "#E2E8F0", "#334155")


def _status_pill(status_label: str) -> str:
    background, foreground = t.STATUS_STYLE.get(status_label, ("#E2E8F0", "#334155"))
    return _pill(status_label, background, foreground)


def _needs_review_pill(needs_review: bool) -> str:
    label = "Yes" if needs_review else "No"
    background, foreground = t.NEEDS_REVIEW_STYLE[label]
    return _pill(label, background, foreground)


def _sentiment_html(sentiment) -> str:
    if not _has_value(sentiment):
        return NOT_SET
    color = t.SENTIMENT_TEXT.get(sentiment, t.TEXT)
    return f'<span style="color: {color}">{escape(sentiment)}</span>'


def _text_or_not_set(value) -> str:
    return escape(str(value)) if _has_value(value) else NOT_SET


def render_complaint_overview(row) -> None:
    """Show the complaint text and its basic details."""
    st.markdown(
        '<div class="card">'
        '<div class="card-label">Complaint text / transcript</div>'
        f'<div class="card-value text-value">{escape(row["text"])}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    col_id, col_source, col_date, col_status = st.columns(4)
    col_id.markdown(f"**Complaint ID**  \n{escape(row['complaint_id'])}")
    col_source.markdown(f"**Source**  \n{escape(str(row['source']))}")
    col_date.markdown(f"**Date**  \n{row['created_at']:%d %b %Y, %H:%M}")
    col_status.markdown(f"**Status**  \n{_status_pill(row['status_label'])}", unsafe_allow_html=True)


def _analysis_fields(analysis: dict) -> list[tuple[str, str]]:
    """Build the (label, html) pairs. Optional backend fields appear only when they have a value."""
    fields = [
        ("Department", _text_or_not_set(analysis.get("department"))),
        ("Sentiment", _sentiment_html(analysis.get("sentiment"))),
        ("Sentiment Score", f"{analysis['sentiment_score']:.2f}" if _has_value(analysis.get("sentiment_score")) else NOT_SET),
        ("Urgency", _urgency_pill(analysis.get("urgency"))),
        ("Priority Score", str(int(analysis["priority_score"])) if _has_value(analysis.get("priority_score")) else NOT_SET),
        ("Needs Human Review", _needs_review_pill(bool(analysis.get("needs_review")))),
    ]
    if _has_value(analysis.get("review_reason")):
        fields.append(("Review Reason", escape(str(analysis["review_reason"]))))
    if _has_value(analysis.get("assigned_queue")):
        fields.append(("Assigned Queue", escape(str(analysis["assigned_queue"]))))
    if _has_value(analysis.get("model_version")):
        fields.append(("Model Version", escape(str(analysis["model_version"]))))
    return fields


def render_analysis_results(complaint_id: str, analysis: dict) -> None:
    """Show the analysis fields returned by the backend."""
    st.markdown(f"#### Analysis results for {escape(complaint_id)}")
    st.info("These results come from the backend analysis service.")

    fields = _analysis_fields(analysis)
    for start in range(0, len(fields), 4):
        columns = st.columns(4)
        for column, (label, value_html) in zip(columns, fields[start:start + 4]):
            column.markdown(_result_card(label, value_html), unsafe_allow_html=True)

    render_suggested_reply(analysis.get("suggested_reply"))


def render_suggested_reply(reply) -> None:
    """Show the suggested_reply text exactly as the backend returned it (Arabic Markdown, right-to-left)."""
    st.markdown("#### Suggested reply")
    if not _has_value(reply) or not str(reply).strip():
        st.info("The backend did not return a suggested reply for this complaint.")
        return
    st.markdown(RTL_CSS, unsafe_allow_html=True)
    st.markdown(RTL_MARKER, unsafe_allow_html=True)
    st.markdown(str(reply))
