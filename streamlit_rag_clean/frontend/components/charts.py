"""Overview charts, built from the complaints the backend returned. Built with Altair, which ships with Streamlit."""

import altair as alt
import streamlit as st

from components import theme as t

NOT_SET_COLOR = "#CBD5E1"


def _apply_chart_style(chart: alt.Chart) -> alt.Chart:
    """Quiet, consistent axes with no outer frame."""
    return (
        chart.configure_view(stroke=None)
        .configure_axis(
            labelColor=t.TEXT_MUTED,
            titleColor=t.TEXT_MUTED,
            gridColor=t.BORDER,
            domainColor=t.BORDER_STRONG,
            labelFontSize=12,
            titleFontSize=12,
        )
    )


def render_sentiment_chart(complaints) -> None:
    """Count complaints per sentiment value exactly as the backend returns it."""
    if complaints.empty:
        st.info("No complaints to chart.")
        return
    values = complaints["sentiment"].dropna()
    if values.empty:
        st.info("The backend returned no sentiment for these complaints.")
        return
    counts = values.value_counts().rename_axis("Sentiment").reset_index(name="Complaints")
    names = list(counts["Sentiment"])
    colors = [t.SENTIMENT_BAR.get(name, NOT_SET_COLOR) for name in names]
    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("Sentiment:N", sort=names, title="Sentiment"),
            y=alt.Y("Complaints:Q", title="Number of complaints"),
            color=alt.Color("Sentiment:N", scale=alt.Scale(domain=names, range=colors), legend=None),
            tooltip=["Sentiment", "Complaints"],
        )
        .properties(height=300)
    )
    st.altair_chart(_apply_chart_style(chart))


def render_department_chart(complaints) -> None:
    """Count complaints per department, as returned by the backend."""
    if complaints.empty:
        st.info("No complaints to chart.")
        return
    counts = complaints["department"].value_counts().rename_axis("Department").reset_index(name="Complaints")
    chart = (
        alt.Chart(counts)
        .mark_bar(color=t.TEAL, cornerRadiusEnd=3)
        .encode(
            x=alt.X("Complaints:Q", title="Number of complaints"),
            y=alt.Y("Department:N", sort="-x", title=None),
            tooltip=["Department", "Complaints"],
        )
        .properties(height=max(200, 40 * len(counts)))
    )
    st.altair_chart(_apply_chart_style(chart))
