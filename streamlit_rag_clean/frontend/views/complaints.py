"""Manager page: complaints from the backend, with search, filters and status updates."""

import streamlit as st

from components.analysis_view import render_analysis_results, render_complaint_overview
from components.tables import render_complaints_table
from data import api_client
from data.complaint_store import (
    analysis_from_row,
    filter_complaints,
    get_all_complaints,
    is_list_truncated,
    update_complaint_status,
)

ALL_OPTION = "All"
FLASH_KEY = "complaints_flash"
STATUS_LABELS = api_client.STATUS_LABELS
STATUS_BY_LABEL = {label: value for value, label in STATUS_LABELS.items()}


def _select_or_all(container, label: str, options: list[str], key: str) -> str | None:
    """Selectbox with an 'All' choice. Returns None when 'All' is chosen."""
    choice = container.selectbox(label, [ALL_OPTION, *options], key=key)
    return None if choice == ALL_OPTION else choice


def _render_status_controls(row) -> None:
    st.markdown("#### Update status")
    if row["status"] not in api_client.SETTABLE_STATUSES:
        st.caption(
            f"This complaint has the status '{row['status_label']}'. The backend does not accept "
            "that status from the dashboard, so it cannot be changed here."
        )
        return

    complaint_id = row["complaint_id"]
    col_status, col_save = st.columns([3, 1])
    new_status = col_status.selectbox(
        "Status",
        api_client.SETTABLE_STATUSES,
        index=api_client.SETTABLE_STATUSES.index(row["status"]),
        format_func=lambda value: STATUS_LABELS[value],
        key=f"status_{complaint_id}",
    )
    if col_save.button("Save changes", type="primary", key=f"save_{complaint_id}"):
        try:
            update_complaint_status(int(row["api_id"]), new_status)
        except api_client.ApiError as error:
            st.error(str(error))
            return
        st.session_state[FLASH_KEY] = f"{complaint_id} is now {STATUS_LABELS[new_status]}."
        st.rerun()


def render() -> None:
    st.title("Complaints")
    st.caption("Complaints from the backend. Search, filter and update status.")

    flash_message = st.session_state.pop(FLASH_KEY, None)
    if flash_message:
        st.success(flash_message)

    all_complaints = get_all_complaints()
    if is_list_truncated(all_complaints):
        st.info(f"Showing the latest {api_client.LIST_LIMIT_MAX} complaints the backend returns. Older ones are not listed.")

    search_text = st.text_input(
        "Search by complaint ID or text",
        placeholder="For example: CMP-1005 or a word from the complaint",
        key="complaints_search",
    )

    department_options = sorted(all_complaints["department"].dropna().unique())
    urgency_options = sorted(all_complaints["urgency"].dropna().unique())
    col_department, col_urgency, col_status = st.columns(3)
    department = _select_or_all(col_department, "Department", department_options, "complaints_department")
    urgency = _select_or_all(col_urgency, "Urgency", urgency_options, "complaints_urgency")
    status_label = _select_or_all(col_status, "Status", list(STATUS_BY_LABEL), "complaints_status")

    complaints = filter_complaints(
        all_complaints,
        search=search_text,
        departments=[department] if department else None,
        urgencies=[urgency] if urgency else None,
        statuses=[STATUS_BY_LABEL[status_label]] if status_label else None,
    )
    st.caption(f"Showing {len(complaints)} of {len(all_complaints)} complaints")
    render_complaints_table(complaints)

    st.subheader("Complaint Details")
    if complaints.empty:
        st.info("Change the search or filters to choose a complaint.")
        return

    selected_id = st.selectbox(
        "Select a complaint",
        complaints["complaint_id"].tolist(),
        key="complaints_selected_id",
    )
    row = complaints[complaints["complaint_id"] == selected_id].iloc[0]
    render_complaint_overview(row)
    _render_status_controls(row)
    render_analysis_results(row["complaint_id"], analysis_from_row(row))
