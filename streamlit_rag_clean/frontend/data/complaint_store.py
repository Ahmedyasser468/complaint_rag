"""Complaint storage. Reads and writes go through the FastAPI backend.

The backend has no owner field, so complaints are not linked to users.
Every complaint the backend returns is shown to managers, and nothing is kept in the browser.
"""

import pandas as pd
import streamlit as st

from data import api_client

CACHE_TTL_SECONDS = 5

# Columns of the dashboard row. Each one comes from a field the backend returns.
COMPLAINT_COLUMNS = [
    "complaint_id", "api_id", "text", "source", "department",
    "sentiment", "sentiment_score", "urgency", "priority_score",
    "needs_review", "review_reason", "assigned_queue", "model_version", "suggested_reply",
    "status", "status_label", "created_at",
]
# Fields shown in the analysis results. All of them come from the backend response.
ANALYSIS_FIELDS = [
    "department", "sentiment", "sentiment_score", "urgency", "priority_score",
    "needs_review", "review_reason", "assigned_queue", "model_version", "suggested_reply",
]


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_complaint_rows() -> list[dict]:
    return [api_client.normalize_complaint(item) for item in api_client.list_complaints()]


def _clear_cache() -> None:
    _fetch_complaint_rows.clear()


def get_all_complaints() -> pd.DataFrame:
    """Return every complaint the backend returned (up to 500), newest first."""
    try:
        rows = _fetch_complaint_rows()
    except api_client.ApiError as error:
        st.error(str(error))
        return pd.DataFrame(columns=COMPLAINT_COLUMNS)
    return pd.DataFrame(rows, columns=COMPLAINT_COLUMNS)


def is_list_truncated(complaints: pd.DataFrame) -> bool:
    """True when the backend returned the maximum, so older complaints may be missing."""
    return len(complaints) >= api_client.LIST_LIMIT_MAX


def submit_text_complaint(text: str) -> dict:
    row = api_client.normalize_complaint(api_client.submit_text(text))
    _clear_cache()
    return row


def submit_audio_complaint(audio_bytes: bytes, mime_type: str) -> dict:
    row = api_client.normalize_complaint(api_client.submit_audio(audio_bytes, mime_type))
    _clear_cache()
    return row


def update_complaint_status(api_id: int, status: str) -> None:
    """Send a manager's status change to the backend. 'status' must be a backend value."""
    api_client.update_status(api_id, status)
    _clear_cache()


def filter_complaints(
    complaints: pd.DataFrame,
    search: str = "",
    departments: list[str] | None = None,
    urgencies: list[str] | None = None,
    statuses: list[str] | None = None,
) -> pd.DataFrame:
    """Return the rows matching every filter. Empty filters mean 'all'.

    'statuses' holds backend status values, not labels.
    """
    filtered = complaints
    term = (search or "").strip()
    if term:
        matches_id = filtered["complaint_id"].str.contains(term, case=False, regex=False)
        matches_text = filtered["text"].str.contains(term, case=False, regex=False)
        filtered = filtered[matches_id | matches_text]
    if departments:
        filtered = filtered[filtered["department"].isin(departments)]
    if urgencies:
        filtered = filtered[filtered["urgency"].isin(urgencies)]
    if statuses:
        filtered = filtered[filtered["status"].isin(statuses)]
    return filtered


def get_recent_complaints(complaints: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    return complaints.sort_values("created_at", ascending=False).head(limit)


def analysis_from_row(row) -> dict:
    """Extract the analysis fields from a complaint row (a pandas Series or a dict)."""
    return {field: row[field] for field in ANALYSIS_FIELDS}
