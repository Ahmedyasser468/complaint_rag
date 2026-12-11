"""Role state stored in st.session_state.

The current role ('user' or 'manager') and the display name are kept per
browser session. Nothing is saved after the app restarts.
"""

import streamlit as st

from data.auth import MANAGER_DISPLAY_NAME, ROLE_MANAGER, ROLE_USER

ROLE_KEY = "auth_role"
USER_KEY = "auth_user"
STEP_KEY = "auth_step"

STEP_WELCOME = "welcome"
STEP_USER_LOGIN = "user_login"
STEP_MANAGER_LOGIN = "manager_login"

# Page and widget state that must not carry over to the next person who logs in.
VIEW_STATE_KEYS = [
    "last_submission", "navigation_page", "complaint_text", "complaint_audio",
    "complaints_search", "complaints_department", "complaints_urgency", "complaints_status",
    "complaints_selected_id", "user_full_name",
    "assistant_question", "assistant_result",
    "manager_username", "manager_password", "complaints_flash",
]


def init_auth_state() -> None:
    if ROLE_KEY not in st.session_state:
        st.session_state[ROLE_KEY] = None
    if USER_KEY not in st.session_state:
        st.session_state[USER_KEY] = {}
    if STEP_KEY not in st.session_state:
        st.session_state[STEP_KEY] = STEP_WELCOME


def is_logged_in() -> bool:
    return st.session_state[ROLE_KEY] is not None


def get_current_role() -> str | None:
    return st.session_state[ROLE_KEY]


def get_current_user() -> dict:
    """Return {'name': ...} for the person shown in the sidebar."""
    return st.session_state[USER_KEY]


def get_auth_step() -> str:
    return st.session_state[STEP_KEY]


def set_auth_step(step: str) -> None:
    st.session_state[STEP_KEY] = step


def _start_session(role: str, user: dict) -> None:
    st.session_state[ROLE_KEY] = role
    st.session_state[USER_KEY] = user
    st.session_state[STEP_KEY] = STEP_WELCOME


def log_in_user(full_name: str) -> None:
    _start_session(ROLE_USER, {"name": full_name.strip()})


def log_in_manager() -> None:
    _start_session(ROLE_MANAGER, {"name": MANAGER_DISPLAY_NAME})


def log_out() -> None:
    """Clear the session and return to the welcome page. Runs as a button callback."""
    for key in VIEW_STATE_KEYS:
        st.session_state.pop(key, None)
    st.session_state[ROLE_KEY] = None
    st.session_state[USER_KEY] = {}
    st.session_state[STEP_KEY] = STEP_WELCOME
