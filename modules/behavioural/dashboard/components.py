import streamlit as st

from src.dashboard.charts import (
    activity_over_time,
    movement_analysis,
    person_movement_chart,
)


# =========================================================
# HELPER
# =========================================================

def section_title(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


# =========================================================
# HEADER
# =========================================================

def render_header(project):

    name = project.get(
        "name",
        "NeuroBehaviour-Analysis"
    )

    st.markdown(
        f'<div class="dashboard-header">'
        f'<div class="header-row">'
        f'<div>'
        f'<div class="dashboard-title">{name}</div>'
        f'<div class="dashboard-subtitle">'
        f'Behavioural Analysis Dashboard'
        f'</div>'
        f'</div>'
        f'<div class="analysis-status">'
        f'ANALYSIS COMPLETE'
        f'</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True
    )


# =========================================================
# VIDEO INFORMATION
# =========================================================

def render_video_metrics(
    video,
    people_count
):

    section_title(
        "VIDEO INFORMATION"
    )

    filename = video.get(
        "filename",
        video.get(
            "name",
            "Unknown"
        )
    )

    duration = video.get(
        "duration_seconds",
        video.get(
            "duration",
            0
        )
    )

    frames = video.get(
        "frame_count",
        video.get(
            "frames",
            0
        )
    )

    try:
        duration = float(duration)
    except Exception:
        duration = 0

    minutes = int(
        duration // 60
    )

    seconds = int(
        duration % 60
    )

    duration_text = (
        f"{minutes:02d}:{seconds:02d}"
    )

    cols = st.columns(4)

    values = [
        ("VIDEO", filename),
        ("DURATION", duration_text),
        ("PEOPLE", people_count),
        ("FRAMES", frames),
    ]

    for col, (
        label,
        value
    ) in zip(
        cols,
        values
    ):

        with col:

            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">'
                f'{label}'
                f'</div>'
                f'<div class="metric-value">'
                f'{value}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True
            )


# =========================================================
# FIND SUMMARY VALUES
# =========================================================

def _get_summary_value(
    summary,
    keys,
    default=0
):

    for key in keys:

        if key in summary:

            return summary[key]

    return default


# =========================================================
# OVERALL SUMMARY
# =========================================================

def render_summary(
    summary,
    people
):

    section_title(
        "OVERALL SUMMARY"
    )

    # -----------------------------------------------------
    # ADHD
    # -----------------------------------------------------

    adhd_scores = []

    autism_scores = []

    attention_scores = []

    activities = []

    for person in people.values():

        adhd = person.get(
            "adhd",
            {}
        )

        autism = person.get(
            "autism",
            {}
        )

        attention = person.get(
            "attention",
            {}
        )

        activity = person.get(
            "activity",
            {}
        )

        if isinstance(
            adhd.get("score"),
            (int, float)
        ):
            adhd_scores.append(
                adhd["score"]
            )

        if isinstance(
            autism.get("score"),
            (int, float)
        ):
            autism_scores.append(
                autism["score"]
            )

        attention_value = attention.get(
            "attention_score",
            attention.get(
                "score",
                None
            )
        )

        if isinstance(
            attention_value,
            (int, float)
        ):
            attention_scores.append(
                attention_value
            )

        activity_value = activity.get(
            "activity",
            activity.get(
                "level",
                None
            )
        )

        if activity_value:
            activities.append(
                str(activity_value)
            )

    # -----------------------------------------------------
    # AVERAGES
    # -----------------------------------------------------

    if adhd_scores:

        avg_adhd = (
            sum(adhd_scores)
            / len(adhd_scores)
        )

    else:

        avg_adhd = _get_summary_value(
            summary,
            [
                "average_adhd_score",
                "adhd_score"
            ],
            0
        )

    if autism_scores:

        avg_autism = (
            sum(autism_scores)
            / len(autism_scores)
        )

    else:

        avg_autism = _get_summary_value(
            summary,
            [
                "average_autism_score",
                "autism_score"
            ],
            0
        )

    if attention_scores:

        avg_attention = (
            sum(attention_scores)
            / len(attention_scores)
        )

    else:

        avg_attention = _get_summary_value(
            summary,
            [
                "average_attention_score",
                "attention_score"
            ],
            0
        )

    # -----------------------------------------------------
    # LABELS
    # -----------------------------------------------------

    if avg_adhd >= 8:

        adhd_label = "High"

    elif avg_adhd >= 5:

        adhd_label = "Moderate"

    else:

        adhd_label = "Low"

    if avg_autism >= 8:

        autism_label = "High"

    elif avg_autism >= 5:

        autism_label = "Moderate"

    else:

        autism_label = "Low"

    # -----------------------------------------------------
    # ACTIVITY
    # -----------------------------------------------------

    if activities:

        activity_counts = {}

        for activity in activities:

            activity_upper = activity.upper()

            activity_counts[
                activity_upper
            ] = (
                activity_counts.get(
                    activity_upper,
                    0
                ) + 1
            )

        overall_activity = max(
            activity_counts,
            key=activity_counts.get
        )

    else:

        overall_activity = "UNKNOWN"

    cols = st.columns(4)

    cards = [
        (
            "ADHD",
            adhd_label,
            f"Average score: {avg_adhd:.1f}"
        ),
        (
            "AUTISM",
            autism_label,
            f"Average score: {avg_autism:.1f}"
        ),
        (
            "ATTENTION",
            f"{avg_attention:.0f}%",
            "Average attention"
        ),
        (
            "ACTIVITY",
            overall_activity,
            "Overall activity"
        )
    ]

    for col, (
        label,
        value,
        detail
    ) in zip(
        cols,
        cards
    ):

        with col:

            st.markdown(
                f'<div class="summary-card">'
                f'<div class="summary-label">'
                f'{label}'
                f'</div>'
                f'<div class="summary-value">'
                f'{value}'
                f'</div>'
                f'<div class="summary-detail">'
                f'{detail}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True
            )


# =========================================================
# OVERVIEW CHARTS
# =========================================================

def render_overview_charts(
    people
):

    section_title(
        "BEHAVIOURAL ANALYSIS"
    )

    # Combine timelines from all people

    combined_timeline = []

    for person in people.values():

        timeline = person.get(
            "timeline",
            []
        )

        if isinstance(
            timeline,
            list
        ):

            combined_timeline.extend(
                timeline
            )

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            activity_over_time(
                combined_timeline
            ),
            use_container_width=True
        )

    with right:

        st.plotly_chart(
            movement_analysis(
                combined_timeline
            ),
            use_container_width=True
        )


# =========================================================
# PEOPLE ANALYSIS
# =========================================================

def render_person_cards(
    people
):

    section_title(
        "PEOPLE ANALYSIS"
    )

    if not people:

        st.info(
            "No people detected."
        )

        return

    person_items = list(
        people.items()
    )

    for start in range(
        0,
        len(person_items),
        3
    ):

        row = person_items[
            start:start + 3
        ]

        cols = st.columns(
            len(row)
        )

        for col, (
            person_id,
            person
        ) in zip(
            cols,
            row
        ):

            with col:

                activity = person.get(
                    "activity",
                    {}
                )

                adhd = person.get(
                    "adhd",
                    {}
                )

                autism = person.get(
                    "autism",
                    {}
                )

                attention = person.get(
                    "attention",
                    {}
                )

                activity_value = activity.get(
                    "activity",
                    activity.get(
                        "level",
                        "UNKNOWN"
                    )
                )

                adhd_value = adhd.get(
                    "score",
                    0
                )

                autism_value = autism.get(
                    "score",
                    0
                )

                attention_value = attention.get(
                    "attention_score",
                    attention.get(
                        "score",
                        0
                    )
                )

                try:
                    attention_value = float(
                        attention_value
                    )
                except Exception:
                    attention_value = 0

                st.markdown(
                    f'<div class="person-card">'
                    f'<div class="person-title">'
                    f'PERSON #{person_id}'
                    f'</div>'
                    f'<div class="person-row">'
                    f'<span class="person-label">'
                    f'Activity'
                    f'</span>'
                    f'<span class="person-value">'
                    f'{activity_value}'
                    f'</span>'
                    f'</div>'
                    f'<div class="person-row">'
                    f'<span class="person-label">'
                    f'ADHD'
                    f'</span>'
                    f'<span class="person-value">'
                    f'{adhd_value}'
                    f'</span>'
                    f'</div>'
                    f'<div class="person-row">'
                    f'<span class="person-label">'
                    f'Autism'
                    f'</span>'
                    f'<span class="person-value">'
                    f'{autism_value}'
                    f'</span>'
                    f'</div>'
                    f'<div class="person-row">'
                    f'<span class="person-label">'
                    f'Attention'
                    f'</span>'
                    f'<span class="person-value">'
                    f'{attention_value:.0f}%'
                    f'</span>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                if st.button(
                    "View Details →",
                    key=f"view_{person_id}"
                ):

                    st.session_state[
                        "selected_person"
                    ] = str(person_id)

                    st.session_state[
                        "show_person_details"
                    ] = True


# =========================================================
# PERSON DETAILS
# =========================================================

def render_person_details(
    person_id,
    person
):

    section_title(
        f"PERSON #{person_id} — DETAILED ANALYSIS"
    )

    motion = person.get(
        "motion",
        {}
    )

    activity = person.get(
        "activity",
        {}
    )

    fall = person.get(
        "fall",
        {}
    )

    adhd = person.get(
        "adhd",
        {}
    )

    autism = person.get(
        "autism",
        {}
    )

    attention = person.get(
        "attention",
        {}
    )

    cols = st.columns(5)

    metrics = [
        (
            "DISTANCE",
            motion.get(
                "distance",
                0
            )
        ),
        (
            "AVG SPEED",
            motion.get(
                "average_speed",
                0
            )
        ),
        (
            "CURRENT SPEED",
            motion.get(
                "current_speed",
                0
            )
        ),
        (
            "ACCELERATION",
            motion.get(
                "acceleration",
                0
            )
        ),
        (
            "ATTENTION",
            attention.get(
                "attention_score",
                0
            )
        )
    ]

    for col, (
        label,
        value
    ) in zip(
        cols,
        metrics
    ):

        with col:

            if label == "ATTENTION":

                try:
                    value = f"{float(value):.0f}%"

                except Exception:
                    value = "0%"

            else:

                try:
                    value = f"{float(value):.2f}"

                except Exception:
                    value = str(value)

            st.metric(
                label,
                value
            )

    st.write("")

    left, right = st.columns(2)

    with left:

        st.markdown(
            "### Activity"
        )

        st.write(
            "Activity:",
            activity.get(
                "activity",
                "UNKNOWN"
            )
        )

        st.write(
            "State:",
            activity.get(
                "state",
                "UNKNOWN"
            )
        )

        st.write(
            "Walking frames:",
            activity.get(
                "walking_frames",
                0
            )
        )

        st.write(
            "Running frames:",
            activity.get(
                "running_frames",
                0
            )
        )

        st.write(
            "Standing frames:",
            activity.get(
                "standing_frames",
                0
            )
        )

        st.write(
            "Sitting frames:",
            activity.get(
                "sitting_frames",
                0
            )
        )

    with right:

        st.markdown(
            "### Behaviour Indicators"
        )

        st.write(
            "ADHD score:",
            adhd.get(
                "score",
                0
            )
        )

        st.write(
            "ADHD indicator:",
            adhd.get(
                "label",
                "UNKNOWN"
            )
        )

        st.write(
            "Autism score:",
            autism.get(
                "score",
                0
            )
        )

        st.write(
            "Autism indicator:",
            autism.get(
                "label",
                "UNKNOWN"
            )
        )

        st.write(
            "Fall detected:",
            "Yes"
            if fall.get(
                "detected",
                False
            )
            else "No"
        )

        st.write(
            "Gaze direction:",
            attention.get(
                "gaze_direction",
                "UNKNOWN"
            )
        )

    st.plotly_chart(
        person_movement_chart(person),
        use_container_width=True
    )


# =========================================================
# EVENTS
# =========================================================

def render_events(
    events
):

    section_title(
        "BEHAVIOURAL EVENTS"
    )

    if not events:

        st.info(
            "No behavioural events detected."
        )

        return

    event_types = sorted(
        set(
            str(
                event.get(
                    "type",
                    "UNKNOWN"
                )
            )
            for event in events
        )
    )

    selected = st.multiselect(
        "Filter events",
        event_types,
        default=event_types
    )

    filtered = [
        event
        for event in events
        if str(
            event.get(
                "type",
                "UNKNOWN"
            )
        ) in selected
    ]

    for event in filtered:

        person_id = event.get(
            "person_id",
            "?"
        )

        event_type = event.get(
            "type",
            "UNKNOWN"
        )

        description = event.get(
            "description",
            ""
        )

        time_value = event.get(
            "time_seconds",
            0
        )

        try:
            time_text = (
                f"{float(time_value):.2f}s"
            )
        except Exception:
            time_text = str(
                time_value
            )

        st.markdown(
            f'<div class="event-card">'
            f'<div class="event-top">'
            f'<div class="event-type">'
            f'Person #{person_id} · {event_type}'
            f'</div>'
            f'<div class="event-time">'
            f'{time_text}'
            f'</div>'
            f'</div>'
            f'<div class="event-description">'
            f'{description}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )


# =========================================================
# PROCESSED VIDEO
# =========================================================

def render_video(
    video_path
):

    section_title(
        "PROCESSED VIDEO"
    )

    if video_path.exists():

        st.markdown(
            '<div class="video-container">',
            unsafe_allow_html=True
        )

        st.video(
            str(video_path)
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    else:

        st.warning(
            "Processed video not found."
        )

        st.caption(
            f"Expected location: {video_path}"
        )


# =========================================================
# DISCLAIMER
# =========================================================

def render_disclaimer():

    st.markdown(
        '<div class="disclaimer">'
        '<strong>Research Disclaimer</strong><br><br>'
        'ADHD and autism indicators displayed by this '
        'system are experimental, rule-based behavioural '
        'indicators derived from video analysis. '
        'They are not medical diagnoses and should not '
        'be used as a substitute for professional clinical '
        'assessment.'
        '</div>',
        unsafe_allow_html=True
    )