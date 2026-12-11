"""Sidebar: navigation for the signed-in role, the current name and logout."""

from html import escape

import streamlit as st

from data import api_client
from data.auth import ROLE_MANAGER, ROLE_USER
from data.session import get_current_role, get_current_user, log_out

# Users submit complaints and use the assistant. Managers see the dashboard and complaint lists.
# The backend cannot yet say which complaints belong to which user, so users see no lists.
NAVIGATION_BY_ROLE = {
    ROLE_MANAGER: ["Overview", "Complaints"],
    ROLE_USER: ["Submit Complaint", "Smart Support Assistant"],
}

ROLE_LABELS = {ROLE_MANAGER: "Manager view (demo)", ROLE_USER: "User view"}


def allowed_pages(role: str | None) -> list[str]:
    return NAVIGATION_BY_ROLE.get(role, [])


def render_sidebar() -> str:
    """Draw the sidebar and return the selected page name."""
    role = get_current_role()
    user = get_current_user()
    with st.sidebar:
        st.markdown('<div class="sidebar-title">Complaint Intelligence</div>', unsafe_allow_html=True)
        st.markdown(
            f'<span class="role-badge {role}">{ROLE_LABELS[role]}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="sidebar-user">{escape(user["name"])}</div>', unsafe_allow_html=True)
        st.divider()
        selected_page = st.radio(
            "Navigation",
            allowed_pages(role),
            label_visibility="collapsed",
            key="navigation_page",
        )
        st.divider()
        st.button("Log out", key="logout_button", on_click=log_out)
        st.caption(f"Backend: {api_client.API_BASE_URL}")
    return selected_page
