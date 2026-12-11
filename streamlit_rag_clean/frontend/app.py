"""Egyptian Arabic Complaint Intelligence Dashboard.

Run with:  python -m streamlit run app.py
"""

from html import escape

import streamlit as st

from components.sidebar import ROLE_LABELS, allowed_pages, render_sidebar
from components.styles import inject_styles
from data.session import get_current_role, get_current_user, init_auth_state, is_logged_in
from views import auth, complaints, overview, smart_assistant, submit_complaint

PAGE_RENDERERS = {
    "Overview": overview.render,
    "Submit Complaint": submit_complaint.render,
    "Smart Support Assistant": smart_assistant.render,
    "Complaints": complaints.render,
}

# Must be the first Streamlit call in the script.
st.set_page_config(page_title="Complaint Intelligence Dashboard", layout="wide")

inject_styles()
init_auth_state()

# Nobody signed in: show the welcome / login pages only.
if not is_logged_in():
    auth.render_auth_flow()
    st.stop()

selected_page = render_sidebar()

# Defensive check: the sidebar only offers pages allowed for the current role.
role = get_current_role()
if selected_page not in allowed_pages(role):
    st.error("You do not have access to this page.")
    st.stop()

# Strip above each page so the active role is obvious (teal = Manager, navy = User).
st.markdown(
    f'<div class="role-strip {role}">{ROLE_LABELS[role]} · signed in as '
    f"{escape(get_current_user()['name'])}</div>",
    unsafe_allow_html=True,
)
PAGE_RENDERERS[selected_page]()
