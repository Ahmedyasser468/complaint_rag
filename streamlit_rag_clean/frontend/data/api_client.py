"""Client for the Complaint Management FastAPI backend (described by openapi.json).

Every request to the backend goes through this file. The base URL comes from the
COMPLAINT_API_URL environment variable and defaults to the local backend.
"""

import os

import pandas as pd
import requests

API_BASE_URL = os.environ.get("COMPLAINT_API_URL", "http://127.0.0.1:8000").rstrip("/")
READ_TIMEOUT_SECONDS = 15
# Text and audio analysis take 10 to 25 seconds, so these calls get more time.
ANALYSIS_TIMEOUT_SECONDS = 120
# Smart Support Assistant (POST /rag/ask) keeps its own timeout.
ASSISTANT_TIMEOUT_SECONDS = 90
DISPLAY_TIMEZONE = "Africa/Cairo"
LIST_LIMIT_MAX = 500  # maximum 'limit' accepted by GET /complaints

# Status values exactly as the backend returns them. Labels are for display only.
STATUS_LABELS = {
    "received": "Received",
    "routed": "Routed",
    "in_progress": "In Progress",
    "resolved": "Resolved",
    "failed": "Failed",  # returned by the backend, but PATCH does not accept it
}
# The only values PATCH /complaints/{id}/status accepts (StatusUpdate pattern).
SETTABLE_STATUSES = ["received", "routed", "in_progress", "resolved"]

FALLBACK_ERRORS = {
    404: "That complaint was not found.",
    413: "The file is too large. The maximum size is 25 MB.",
    415: "This audio format is not supported.",
}


class ApiError(Exception):
    """An error the user can read. Raised for connection, timeout and backend errors."""


def _error_message(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list) and detail and isinstance(detail[0], dict):
        return f"The input is not valid: {detail[0].get('msg', 'please check the values')}."
    return FALLBACK_ERRORS.get(response.status_code, f"The backend returned an error ({response.status_code}).")


def _send(method: str, path: str, timeout: float, **kwargs):
    url = f"{API_BASE_URL}{path}"
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.Timeout:
        raise ApiError("The backend took too long to respond. Please try again.") from None
    except requests.ConnectionError:
        raise ApiError(f"Cannot reach the backend at {API_BASE_URL}. Make sure it is running.") from None
    if response.status_code >= 400:
        raise ApiError(_error_message(response))
    return response.json()


def submit_text(text: str) -> dict:
    """POST /complaints/text. Returns a ComplaintOut."""
    return _send("POST", "/complaints/text", ANALYSIS_TIMEOUT_SECONDS, json={"text": text})


def submit_audio(audio_bytes: bytes, mime_type: str = "audio/wav") -> dict:
    """POST /complaints/audio (multipart field 'file'). Returns a ComplaintOut."""
    files = {"file": ("complaint.wav", audio_bytes, mime_type)}
    return _send("POST", "/complaints/audio", ANALYSIS_TIMEOUT_SECONDS, files=files)


def list_complaints(limit: int = LIST_LIMIT_MAX) -> list[dict]:
    """GET /complaints. Returns a list of ComplaintOut, newest first."""
    return _send("GET", "/complaints", READ_TIMEOUT_SECONDS, params={"limit": limit})


def update_status(api_id: int, status: str) -> dict:
    """PATCH /complaints/{id}/status. Returns the updated ComplaintOut."""
    if status not in SETTABLE_STATUSES:
        raise ValueError(f"The backend does not accept the status '{status}'.")
    return _send(
        "PATCH",
        f"/complaints/{api_id}/status",
        READ_TIMEOUT_SECONDS,
        json={"status": status},
    )


def ask_rag(question: str) -> dict:
    """POST /rag/ask. Returns the RagAnswer as {'mode': str, 'answer': str, 'cases': list[dict]}.

    The schema does not list the possible 'mode' values, so the value is passed through unchanged.
    """
    raw = _send("POST", "/rag/ask", ASSISTANT_TIMEOUT_SECONDS, json={"question": question})
    if not isinstance(raw, dict) or not isinstance(raw.get("answer"), str):
        raise ApiError("The assistant returned an unexpected response. Please try again.")
    cases = raw.get("cases") if isinstance(raw.get("cases"), list) else []
    return {
        "mode": str(raw.get("mode") or "unknown"),
        "answer": raw["answer"],
        "cases": [case for case in cases if isinstance(case, dict)],
    }


TREND_COUNT_FIELDS = ("by_department", "by_sentiment", "by_urgency", "by_status")


def get_trends() -> dict:
    """GET /dashboard/trends. Returns TrendsOut: total plus counts by department, sentiment, urgency and status."""
    raw = _send("GET", "/dashboard/trends", READ_TIMEOUT_SECONDS)
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("total"), int)
        or any(not isinstance(raw.get(field), dict) for field in TREND_COUNT_FIELDS)
    ):
        raise ApiError("The trends response from the backend was not in the expected format.")
    return {"total": raw["total"], **{field: raw[field] for field in TREND_COUNT_FIELDS}}


def get_health() -> dict:
    """GET /health. Returns HealthOut: overall status and the state text of each model."""
    raw = _send("GET", "/health", READ_TIMEOUT_SECONDS)
    if not isinstance(raw, dict) or not isinstance(raw.get("status"), str) or not isinstance(raw.get("models"), dict):
        raise ApiError("The health response from the backend was not in the expected format.")
    return {"status": raw["status"], "models": raw["models"]}


def _title_or_none(value) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip().title()
    return None


def _to_display_time(value: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        # The backend sends UTC. A timestamp without a zone is read as UTC.
        timestamp = timestamp.tz_localize("UTC")
    # Convert once, from the timestamp's own zone (or UTC) to Cairo time, then drop the zone.
    return timestamp.tz_convert(DISPLAY_TIMEZONE).tz_localize(None)


def normalize_complaint(raw: dict) -> dict:
    """Convert one ComplaintOut into the row the dashboard uses.

    Only fields the backend returns are kept. 'status' is the backend value,
    'status_label' is the display text. Urgency and sentiment are title-cased
    for display only; the raw backend text is not changed.
    """
    status = raw.get("status") or ""
    return {
        "complaint_id": f"CMP-{raw['id']}",
        "api_id": raw["id"],
        "text": raw.get("text") or "",
        "source": raw.get("source") or "Not set",
        "department": raw.get("department") or "Not set",
        "sentiment": _title_or_none(raw.get("sentiment")),
        "sentiment_score": raw.get("sentiment_score"),
        "urgency": _title_or_none(raw.get("urgency")),
        "priority_score": raw.get("priority_score"),
        "needs_review": bool(raw.get("needs_human_review")),
        "review_reason": raw.get("review_reason") or None,
        "assigned_queue": raw.get("assigned_queue") or None,
        "model_version": raw.get("model_version") or None,
        "suggested_reply": raw.get("suggested_reply") or None,
        "status": status,
        "status_label": STATUS_LABELS.get(status, status or "Not set"),
        "created_at": _to_display_time(raw["created_at"]),
    }
