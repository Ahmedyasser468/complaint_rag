"""Page: Overview dashboard. Counts come from the complaints the backend returned."""

import pandas as pd
import streamlit as st

from components.charts import render_department_chart, render_sentiment_chart
from components.metrics import render_summary_cards
from components.tables import render_recent_table
from data import api_client
from data.complaint_store import filter_complaints, get_all_complaints, get_recent_complaints, is_list_truncated

# (heading, TrendsOut field, label map for display or None)
TREND_SECTIONS = [
    ("By Department", "by_department", None),
    ("By Sentiment", "by_sentiment", None),
    ("By Urgency", "by_urgency", None),
    ("By Status", "by_status", api_client.STATUS_LABELS),
]


def _render_backend_trends() -> None:
    st.subheader("Backend Trends")
    st.caption("Counts for all complaints stored in the backend. The filters above do not change these numbers.")
    try:
        trends = api_client.get_trends()
    except api_client.ApiError as error:
        st.error(str(error))
        return

    st.metric("Total complaints in backend", f"{trends['total']:,}")
    if trends["total"] == 0:
        st.info("The backend has no complaints yet.")
        return

    for column, (heading, field, labels) in zip(st.columns(4), TREND_SECTIONS):
        with column:
            st.markdown(f"**{heading}**")
            counts = trends[field]
            if not counts:
                st.info("No data returned.")
                continue
            names = [labels.get(key, key) if labels else key for key in counts]
            st.dataframe(
                pd.DataFrame({"Value": names, "Count": list(counts.values())}),
                hide_index=True,
            )


def _render_model_health() -> None:
    st.subheader("Model Health")
    try:
        health = api_client.get_health()
    except api_client.ApiError as error:
        st.error(str(error))
        return

    st.markdown(f"**Backend status:** {health['status']}")
    models = health["models"]
    if not models:
        st.info("The backend did not report any models.")
        return
    st.dataframe(
        pd.DataFrame({"Model": list(models), "State": [str(state) for state in models.values()]}),
        hide_index=True,
    )
    if any("mock" in str(state).lower() for state in models.values()):
        st.warning("Some models are still in mock mode. Their results are not real.")


def render() -> None:
    st.title("Overview")
    st.caption("Complaint volume, sentiment and departments, from the backend.")

    all_complaints = get_all_complaints()
    if is_list_truncated(all_complaints):
        st.info(
            f"The backend returned its maximum of {api_client.LIST_LIMIT_MAX} complaints, "
            "so older complaints are not included in these numbers."
        )

    department_options = sorted(all_complaints["department"].dropna().unique())
    urgency_options = sorted(all_complaints["urgency"].dropna().unique())
    col_department, col_urgency = st.columns(2)
    selected_departments = col_department.multiselect(
        "Filter by department", department_options, placeholder="All departments",
    )
    selected_urgencies = col_urgency.multiselect(
        "Filter by urgency", urgency_options, placeholder="All urgency levels",
    )

    complaints = filter_complaints(
        all_complaints, departments=selected_departments, urgencies=selected_urgencies,
    )
    st.caption(f"Showing {len(complaints)} of {len(all_complaints)} complaints. Filters apply to the whole page.")

    render_summary_cards(complaints)

    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment Overview")
        render_sentiment_chart(complaints)
    with right:
        st.subheader("Complaints by Department")
        render_department_chart(complaints)

    st.subheader("Recent Complaints")
    render_recent_table(get_recent_complaints(complaints))

    _render_backend_trends()
    _render_model_health()
