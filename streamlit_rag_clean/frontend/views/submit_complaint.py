"""Page: submit a complaint by text or voice. Analysis is produced by the backend."""

import streamlit as st

from components.analysis_view import render_analysis_results
from data import api_client
from data.complaint_store import analysis_from_row, submit_audio_complaint, submit_text_complaint

LAST_SUBMISSION_KEY = "last_submission"
ANALYSIS_SPINNER_TEXT = "Analyzing the complaint on the backend. This can take 10 to 25 seconds."
# Same limits as TextComplaintIn in openapi.json.
TEXT_MIN_LENGTH = 3
TEXT_MAX_LENGTH = 5000


def _store_result(row: dict, source: str) -> None:
    st.session_state[LAST_SUBMISSION_KEY] = {
        "complaint_id": row["complaint_id"],
        "source": source,
        "analysis": analysis_from_row(row),
    }


def _submit_text(text: str) -> None:
    """Validate and send one text complaint. Runs only on button click."""
    cleaned_text = (text or "").strip()
    if len(cleaned_text) < TEXT_MIN_LENGTH:
        st.warning(f"Please enter the complaint text (at least {TEXT_MIN_LENGTH} characters) before analyzing.")
        return
    if len(cleaned_text) > TEXT_MAX_LENGTH:
        st.warning(f"The complaint text is too long. The maximum is {TEXT_MAX_LENGTH} characters.")
        return

    try:
        with st.spinner(ANALYSIS_SPINNER_TEXT):
            row = submit_text_complaint(cleaned_text)
    except api_client.ApiError as error:
        st.error(str(error))
        return
    _store_result(row, "Text")


def _submit_audio(audio_bytes: bytes, mime_type: str) -> None:
    try:
        with st.spinner(ANALYSIS_SPINNER_TEXT):
            row = submit_audio_complaint(audio_bytes, mime_type)
    except api_client.ApiError as error:
        st.error(str(error))
        return
    _store_result(row, "Audio")


def _show_last_submission(source: str) -> None:
    """Keep the latest result visible on this tab until another submission."""
    submission = st.session_state.get(LAST_SUBMISSION_KEY)
    if submission and submission["source"] == source:
        st.success(f"Complaint {submission['complaint_id']} was analyzed by the backend.")
        render_analysis_results(submission["complaint_id"], submission["analysis"])


def _render_text_tab() -> None:
    st.caption("Describe the complaint in your own words, then analyze it.")
    complaint_text = st.text_area(
        "Complaint text",
        height=160,
        placeholder="Write the customer complaint here...",
        key="complaint_text",
    )
    if st.button("Analyze Complaint", type="primary", key="analyze_text"):
        _submit_text(complaint_text)
    _show_last_submission("Text")


def _render_voice_tab() -> None:
    st.caption("Record the complaint, then analyze it. The backend transcribes the recording and analyzes it.")
    recording = st.audio_input("Record complaint", key="complaint_audio")
    if recording is None:
        st.info("Press the microphone to start recording and press it again to stop.")
    else:
        mime_type = getattr(recording, "type", "") or "audio/wav"
        st.audio(recording.getvalue(), format=mime_type)
        if st.button("Analyze Complaint", type="primary", key="analyze_voice"):
            _submit_audio(recording.getvalue(), mime_type)
    _show_last_submission("Audio")


def render() -> None:
    st.title("Submit Complaint")
    st.caption("Submit a complaint by text or voice. Analysis is produced by the backend.")
    text_tab, voice_tab = st.tabs(["Text complaint", "Voice complaint"])
    with text_tab:
        _render_text_tab()
    with voice_tab:
        _render_voice_tab()
