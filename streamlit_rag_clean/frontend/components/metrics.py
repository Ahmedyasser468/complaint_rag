"""Summary metric cards, all counted from the complaints the backend returned."""

import streamlit as st

from components import theme as t

HIGH_PRIORITY_URGENCIES = ("High", "Critical")
# Backend statuses that are not finished yet. 'failed' is not counted here.
OPEN_STATUSES = ("received", "routed", "in_progress")
RESOLVED_STATUS = "resolved"


def _share_hint(part: int, total: int) -> str:
    share = part / total if total else 0
    return f"{share:.0%} of complaints in view"


def _card_html(label: str, value: int, hint: str, accent_color: str) -> str:
    return (
        f'<div class="card" style="border-top: 3px solid {accent_color};">'
        f'<div class="card-label">{label}</div>'
        f'<div class="card-value">{value:,}</div>'
        f'<div class="card-hint">{hint}</div>'
        "</div>"
    )


def render_summary_cards(complaints) -> None:
    """Show the four summary cards. Urgency and status are separate fields, so they are counted separately."""
    total = len(complaints)
    high_priority = int(complaints["urgency"].isin(HIGH_PRIORITY_URGENCIES).sum())
    open_count = int(complaints["status"].isin(OPEN_STATUSES).sum())
    resolved_count = int((complaints["status"] == RESOLVED_STATUS).sum())

    cards = [
        ("Total Complaints", total, "All complaints in view", t.KPI_ACCENT["total"]),
        ("High / Critical Complaints", high_priority, _share_hint(high_priority, total), t.KPI_ACCENT["priority"]),
        ("Open Tickets", open_count, "Received, routed or in progress", t.KPI_ACCENT["open"]),
        ("Resolved Tickets", resolved_count, _share_hint(resolved_count, total), t.KPI_ACCENT["resolved"]),
    ]
    for column, (label, value, hint, accent) in zip(st.columns(4), cards):
        column.markdown(_card_html(label, value, hint, accent), unsafe_allow_html=True)
