"""Global styles. All colors come from components/theme.py."""

from string import Template

import streamlit as st

from components import theme as t

_CSS_TEMPLATE = Template("""
<style>
    /* Base */
    .stApp { background-color: $background; color: $text; font-family: "Segoe UI", system-ui, sans-serif; }
    .block-container { padding-top: 2rem; max-width: 1400px; }
    header[data-testid="stHeader"] { background-color: $background; }
    footer { visibility: hidden; }
    h1 { color: $text; font-size: 1.85rem; font-weight: 700; letter-spacing: -0.01em; }
    h2, h3, h4 { color: $text; font-weight: 600; }
    [data-testid="stCaptionContainer"] { color: $muted; }
    hr { border-color: $border; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background-color: $navy; }
    section[data-testid="stSidebar"] * { color: $sidebar_text; }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: $sidebar_muted !important; }
    section[data-testid="stSidebar"] hr { border-color: $navy_soft; }
    .sidebar-title { font-size: 1.15rem; font-weight: 700; letter-spacing: -0.01em; }
    .sidebar-subtitle { font-size: 0.85rem; color: $sidebar_muted !important; }
    .sidebar-user { font-size: 1rem; font-weight: 600; margin-top: 0.3rem; }
    .role-badge {
        display: inline-block;
        padding: 0.15rem 0.7rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }
    .role-badge.manager { background-color: $teal; color: $white !important; }
    section[data-testid="stSidebar"] .role-badge.user {
        background-color: transparent;
        border: 1px solid $sidebar_muted;
        color: $sidebar_text !important;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 8px;
        border: 1px solid $border_strong;
        background-color: $white;
        color: $text;
        font-weight: 600;
        box-shadow: none;
    }
    .stButton > button:hover { border-color: $teal; color: $teal; }
    .stButton > button[kind="primary"] {
        background-color: $teal;
        border-color: $teal;
        color: $white;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: $teal_hover;
        border-color: $teal_hover;
        color: $white;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background-color: transparent;
        border-color: $sidebar_border;
        color: $sidebar_text;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        border-color: $sidebar_muted;
        color: $white;
    }

    /* Inputs, dropdowns and filters share one look */
    [data-testid="stWidgetLabel"] p { color: $text; font-weight: 500; font-size: 0.9rem; }
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div,
    div[data-baseweb="select"] > div {
        border-color: $border_strong !important;
        border-radius: 8px !important;
        background-color: $white !important;
    }
    div[data-baseweb="input"]:focus-within > div,
    div[data-baseweb="textarea"]:focus-within > div,
    div[data-baseweb="select"]:focus-within > div {
        border-color: $teal !important;
        box-shadow: 0 0 0 1px $teal;
    }
    span[data-baseweb="tag"] { background-color: $border !important; }
    span[data-baseweb="tag"] span { color: $text !important; }

    /* Tabs */
    button[data-baseweb="tab"] { font-weight: 600; color: $muted; }
    button[data-baseweb="tab"][aria-selected="true"] { color: $teal; }
    div[data-baseweb="tab-highlight"] { background-color: $teal !important; }
    div[data-baseweb="tab-border"] { background-color: $border !important; }

    /* Cards */
    .card {
        background-color: $white;
        border: 1px solid $border;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        min-height: 96px;
    }
    .card-label {
        color: $muted;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .card-value {
        color: $text;
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.3;
        word-wrap: break-word;
    }
    .card-value.text-value { font-size: 0.98rem; font-weight: 400; line-height: 1.6; }
    .card-hint { color: $muted; font-size: 0.8rem; margin-top: 0.15rem; }

    /* Badges and pills */
    .urgency-badge {
        display: inline-block;
        padding: 0.2rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.8rem;
        letter-spacing: 0.01em;
    }

    /* Welcome page */
    .welcome-hero { text-align: center; padding: 2.5rem 1rem 1.75rem; }
    .welcome-title { color: $text; font-size: 2.1rem; font-weight: 700; letter-spacing: -0.01em; }
    .welcome-subtitle { color: $muted; font-size: 1.02rem; margin-top: 0.5rem; }
    .role-card {
        background-color: $white;
        border: 1px solid $border;
        border-top: 3px solid $teal;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        min-height: 170px;
        margin-bottom: 0.75rem;
    }
    .role-card-tag {
        color: $teal;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .role-card-title { color: $text; font-size: 1.25rem; font-weight: 700; margin: 0.35rem 0; }
    .role-card-text { color: $muted; font-size: 0.95rem; line-height: 1.5; }

    /* Role strip shown above every page */
    .role-strip {
        display: inline-block;
        padding: 0.4rem 0.9rem;
        margin-bottom: 1rem;
        background-color: $white;
        border: 1px solid $border;
        border-radius: 8px;
        color: $muted;
        font-size: 0.85rem;
    }
    .role-strip.manager { border-left: 4px solid $teal; }
    .role-strip.user { border-left: 4px solid $navy_soft; }

    /* Status tracker (user view) */
    .status-tracker { display: flex; gap: 0.5rem; margin: 0.5rem 0 1rem; }
    .tracker-step {
        flex: 1;
        text-align: center;
        padding: 0.6rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.9rem;
        border: 1px solid $border;
        background-color: $background;
        color: $muted;
    }
    .tracker-step.done { background-color: #DCFCE7; border-color: #BBF7D0; color: #166534; }
    .tracker-step.active { background-color: $teal; border-color: $teal; color: $white; }
</style>
""")

APP_CSS = _CSS_TEMPLATE.substitute(
    background=t.BACKGROUND,
    text=t.TEXT,
    muted=t.TEXT_MUTED,
    white=t.WHITE,
    navy=t.NAVY,
    navy_soft=t.NAVY_SOFT,
    teal=t.TEAL,
    teal_hover=t.TEAL_HOVER,
    border=t.BORDER,
    border_strong=t.BORDER_STRONG,
    sidebar_text=t.SIDEBAR_TEXT,
    sidebar_muted=t.SIDEBAR_MUTED,
    sidebar_border=t.SIDEBAR_BORDER,
)


def inject_styles() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)
