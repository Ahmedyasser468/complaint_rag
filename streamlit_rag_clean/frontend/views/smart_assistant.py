"""Page: Smart Support Assistant. Sends a technical question to POST /rag/ask and shows the answer and related cases."""

from html import escape

import streamlit as st

from components.rtl import RTL_CSS, RTL_MARKER
from data import api_client

QUESTION_MIN_LENGTH = 3   # RagAnswer question limits from openapi.json
QUESTION_MAX_LENGTH = 2000
QUESTION_KEY = "assistant_question"
RESULT_KEY = "assistant_result"
ASK_SPINNER_TEXT = "Searching previous cases and generating an answer. This can take up to a minute."



def is_mock_mode(mode: str) -> bool:
    """True when the backend's mode value says it is mock mode. The schema gives no list of mode values."""
    return "mock" in (mode or "").lower()


def _ask(question: str) -> None:
    """Send the question to the backend. Runs only when the Ask button is pressed."""
    cleaned = (question or "").strip()
    if len(cleaned) < QUESTION_MIN_LENGTH:
        st.warning(f"Please type your question (at least {QUESTION_MIN_LENGTH} characters).")
        return
    if len(cleaned) > QUESTION_MAX_LENGTH:
        st.warning(f"The question is too long. The maximum is {QUESTION_MAX_LENGTH} characters.")
        return

    try:
        with st.spinner(ASK_SPINNER_TEXT):
            result = api_client.ask_rag(cleaned)
    except api_client.ApiError as error:
        st.session_state[RESULT_KEY] = None
        st.error(str(error))
        return
    st.session_state[RESULT_KEY] = {"question": cleaned, "result": result}


def _format_score(score) -> str:
    return f"{score:.2f}" if isinstance(score, (int, float)) else str(score)


def _render_cases(cases: list[dict]) -> None:
    st.markdown("#### Related previous cases")
    if not cases:
        st.info("The backend returned no related previous cases for this question.")
        return
    for case in cases:
        with st.container(border=True):
            st.markdown(
                f"**Case {escape(str(case.get('case', '-')))}** · "
                f"row {escape(str(case.get('row_index', '-')))} · "
                f"score {_format_score(case.get('score', '-'))}"
            )
            st.markdown("**Description**")
            st.markdown(RTL_MARKER, unsafe_allow_html=True)
            st.markdown(str(case.get("description", "")))
            st.markdown("**Solution**")
            st.markdown(RTL_MARKER, unsafe_allow_html=True)
            st.markdown(str(case.get("solution", "")))


def _render_result(result: dict) -> None:
    mode = result["mode"]
    if is_mock_mode(mode):
        st.warning(
            "MOCK MODE: the backend returned a sample answer, not a real result. "
            f"Do not rely on it for support decisions. (Backend mode: {mode})"
        )
    else:
        st.caption(f"Backend mode: {mode}")

    st.markdown("#### Answer")
    st.markdown(RTL_MARKER, unsafe_allow_html=True)
    st.markdown(result["answer"])
    _render_cases(result["cases"])


def render() -> None:
    st.title("Smart Support Assistant")
    st.caption("Ask a technical question. The answer and related previous cases come from the backend.")
    st.markdown(RTL_CSS, unsafe_allow_html=True)

    with st.form("assistant_form"):
        st.text_area(
            "Your technical question",
            key=QUESTION_KEY,
            height=120,
            placeholder="For example: Outlook shows Not Responding every time I open it",
        )
        ask_clicked = st.form_submit_button("Ask", type="primary")

    if ask_clicked:
        _ask(st.session_state.get(QUESTION_KEY, ""))

    stored = st.session_state.get(RESULT_KEY)
    if stored:
        st.markdown(f"**Question:** {escape(stored['question'])}")
        _render_result(stored["result"])
