"""Welcome page, user name entry and the demo manager sign-in.

The sign-in is a local role switch. The backend has no authentication, so it does not protect data.
"""

import streamlit as st

from data.auth import check_manager_credentials, validate_user_name
from data.session import (
    STEP_MANAGER_LOGIN,
    STEP_USER_LOGIN,
    STEP_WELCOME,
    get_auth_step,
    log_in_manager,
    log_in_user,
    set_auth_step,
)


def render_auth_flow() -> None:
    """Show the page for the current login step. Called only when nobody is signed in."""
    step = get_auth_step()
    if step == STEP_USER_LOGIN:
        _render_user_login()
    elif step == STEP_MANAGER_LOGIN:
        _render_manager_login()
    else:
        _render_welcome()


def _role_card_html(tag: str, title: str, text: str) -> str:
    return (
        '<div class="role-card">'
        f'<div class="role-card-tag">{tag}</div>'
        f'<div class="role-card-title">{title}</div>'
        f'<div class="role-card-text">{text}</div>'
        "</div>"
    )


def _render_welcome() -> None:
    st.markdown(
        '<div class="welcome-hero">'
        '<div class="welcome-title">Complaint Intelligence</div>'
        '<div class="welcome-subtitle">Submit customer complaints by text or voice and review '
        "the backend analysis. Choose how you want to continue.</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    col_user, col_manager = st.columns(2, gap="large")
    with col_user:
        st.markdown(
            _role_card_html(
                "Customer",
                "Continue as User",
                "Submit a complaint by text or voice and read the analysis for it.",
            ),
            unsafe_allow_html=True,
        )
        st.button(
            "Continue as User",
            key="welcome_continue_user",
            on_click=set_auth_step,
            args=(STEP_USER_LOGIN,),
        )
    with col_manager:
        st.markdown(
            _role_card_html(
                "Staff",
                "Login as Manager (demo)",
                "View all complaints and charts, search and filter them, and update their status.",
            ),
            unsafe_allow_html=True,
        )
        st.button(
            "Login as Manager",
            key="welcome_login_manager",
            type="primary",
            on_click=set_auth_step,
            args=(STEP_MANAGER_LOGIN,),
        )


def _render_user_login() -> None:
    st.button(
        "Back to welcome",
        key="user_back",
        on_click=set_auth_step,
        args=(STEP_WELCOME,),
    )
    st.title("Continue as User")
    st.caption("Enter your name. Complaints you submit are not linked to your name, because the backend does not store owners yet.")
    with st.form("user_login_form"):
        full_name = st.text_input("Full Name", key="user_full_name", placeholder="For example: Ahmed Mostafa")
        submitted = st.form_submit_button("Continue", type="primary")

    if submitted:
        errors = validate_user_name(full_name)
        for error in errors:
            st.error(error)
        if not errors:
            log_in_user(full_name)
            st.rerun()


def _render_manager_login() -> None:
    st.button(
        "Back to welcome",
        key="manager_back",
        on_click=set_auth_step,
        args=(STEP_WELCOME,),
    )
    st.title("Manager Login")
    st.warning(
        "Demo sign-in only. The backend has no authentication, so this screen does not protect "
        "complaint data. Anyone who can reach the backend can read all complaints."
    )
    with st.form("manager_login_form"):
        username = st.text_input("Username", key="manager_username")
        password = st.text_input("Password", type="password", key="manager_password")
        submitted = st.form_submit_button("Login", type="primary")

    if submitted:
        if check_manager_credentials(username, password):
            log_in_manager()
            st.rerun()
        else:
            st.error("Incorrect username or password. Please check your details and try again.")

    st.caption("Demo credentials: username `admin`, password `admin123`. Replace before any real use.")
