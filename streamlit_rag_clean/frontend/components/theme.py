"""Single source of truth for dashboard colors.

styles.py, tables.py, charts.py and analysis_view.py all read from here,
so a color only needs to change in one place.
Colors have meaning: urgency, sentiment and status each use their own set.
"""

# Brand and surfaces
NAVY = "#1E293B"            # primary navy: headings, main text, sidebar
NAVY_SOFT = "#334155"       # secondary navy: sidebar dividers, Total card accent
TEAL = "#0F766E"            # primary actions and the active tracker step
TEAL_HOVER = "#115E59"
BACKGROUND = "#F8FAFC"
WHITE = "#FFFFFF"
TEXT = "#1E293B"
TEXT_MUTED = "#64748B"
BORDER = "#E2E8F0"
BORDER_STRONG = "#CBD5E1"
SIDEBAR_TEXT = "#F8FAFC"
SIDEBAR_MUTED = "#94A3B8"
SIDEBAR_BORDER = "#475569"

# Urgency: solid background. Text color is chosen for contrast.
# Low and High are a shade deeper than the starting palette so white text
# reaches WCAG 4.5:1 contrast (original: Low #16A34A, High #EA580C).
URGENCY_BG = {
    "Low": "#15803D",
    "Medium": "#D97706",
    "High": "#C2410C",
    "Critical": "#DC2626",
}
URGENCY_TEXT = {
    "Low": WHITE,
    "Medium": TEXT,
    "High": WHITE,
    "Critical": WHITE,
}

# Sentiment: darker text tones stay readable on white. Bars use the lighter tones.
SENTIMENT_TEXT = {"Positive": "#15803D", "Neutral": TEXT_MUTED, "Negative": "#B45454"}
SENTIMENT_BAR = {"Positive": "#16A34A", "Neutral": "#94A3B8", "Negative": "#B45454"}

# Status: pale background with dark text. Keys are the display labels.
STATUS_STYLE = {
    "Received": ("#DBEAFE", "#1E40AF"),
    "Routed": ("#E0E7FF", "#3730A3"),
    "In Progress": ("#CCFBF1", "#0F766E"),
    "Resolved": ("#DCFCE7", "#166534"),
    "Failed": ("#FEE2E2", "#991B1B"),
}

# Needs Review: 'Yes' uses the Medium amber, 'No' is a neutral gray.
NEEDS_REVIEW_STYLE = {"Yes": (URGENCY_BG["Medium"], TEXT), "No": ("#E2E8F0", "#334155")}

# Summary card accents, one per meaning.
KPI_ACCENT = {
    "total": NAVY_SOFT,
    "priority": URGENCY_BG["Critical"],
    "open": "#2563EB",
    "resolved": "#16A34A",
}


def pill_style(background: str, text: str) -> str:
    """Inline style for a small colored label (badge or pill)."""
    return f"background-color: {background}; color: {text};"
