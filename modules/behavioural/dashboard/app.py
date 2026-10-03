from pathlib import Path
import sys


# =========================================================
# PROJECT ROOT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =========================================================
# STREAMLIT
# =========================================================

import streamlit as st


# =========================================================
# DASHBOARD IMPORTS
# =========================================================

from src.dashboard.data_loader import DashboardDataLoader

from src.dashboard.styles import load_styles

from src.dashboard.components import (
    render_header,
    render_video_metrics,
    render_summary,
    render_overview_charts,
    render_person_cards,
    render_person_details,
    render_events,
    render_video,
    render_disclaimer,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NeuroBehaviour-Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# FILE PATHS
# =========================================================

REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "reports"
    / "behaviour_report.json"
)

VIDEO_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "videos"
    / "behaviour_analysis.mp4"
)


# =========================================================
# LOAD STYLES
# =========================================================

load_styles()


# =========================================================
# LOAD REPORT
# =========================================================

loader = DashboardDataLoader(
    REPORT_PATH
)

try:

    loader.load()

except FileNotFoundError as error:

    st.error(str(error))
    st.stop()

except Exception as error:

    st.error(
        f"Unable to load behaviour report: {error}"
    )

    st.stop()


# =========================================================
# GET DATA
# =========================================================

project = loader.get_project()

video = loader.get_video()

summary = loader.get_summary()

people = loader.get_people()

events = loader.get_all_events()


# =========================================================
# HEADER
# =========================================================

render_header(
    project
)


# =========================================================
# VIDEO INFORMATION
# =========================================================

render_video_metrics(
    video,
    len(people)
)


# =========================================================
# OVERALL SUMMARY
# =========================================================

render_summary(
    summary,
    people
)


# =========================================================
# BEHAVIOURAL ANALYSIS
# =========================================================

render_overview_charts(
    people
)


# =========================================================
# PEOPLE ANALYSIS
# =========================================================

render_person_cards(
    people
)


# =========================================================
# PERSON DETAILS
# =========================================================

if st.session_state.get(
    "show_person_details",
    False
):

    selected_person = st.session_state.get(
        "selected_person"
    )

    if selected_person in people:

        st.markdown("---")

        render_person_details(
            selected_person,
            people[selected_person]
        )

        if st.button(
            "← Back to People Analysis"
        ):

            st.session_state[
                "show_person_details"
            ] = False

            st.rerun()


# =========================================================
# BEHAVIOURAL EVENTS
# =========================================================

render_events(
    events
)


# =========================================================
# PROCESSED VIDEO
# =========================================================

render_video(
    VIDEO_PATH
)


# =========================================================
# DISCLAIMER
# =========================================================

render_disclaimer()