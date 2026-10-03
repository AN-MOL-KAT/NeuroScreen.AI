import pandas as pd
import plotly.graph_objects as go


def _timeline_to_dataframe(timeline):

    if not timeline:
        return pd.DataFrame()

    rows = []

    if isinstance(timeline, list):

        for item in timeline:

            if isinstance(item, dict):

                row = dict(item)

                if "time_seconds" not in row:

                    if "time" in row:
                        row["time_seconds"] = row["time"]

                    elif "timestamp" in row:
                        row["time_seconds"] = row["timestamp"]

                    else:
                        row["time_seconds"] = len(rows)

                rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# ACTIVITY OVER TIME
# =========================================================

def activity_over_time(timeline):

    df = _timeline_to_dataframe(timeline)

    fig = go.Figure()

    if df.empty:

        fig.add_annotation(
            text="No timeline data available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False
        )

    else:

        x = df["time_seconds"]

        possible_columns = [
            "speed",
            "current_speed",
            "average_speed"
        ]

        speed_column = None

        for column in possible_columns:

            if column in df.columns:
                speed_column = column
                break

        if speed_column:

            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=pd.to_numeric(
                        df[speed_column],
                        errors="coerce"
                    ),
                    mode="lines",
                    name="Speed"
                )
            )

        else:

            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=[0] * len(df),
                    mode="lines",
                    name="Activity"
                )
            )

    fig.update_layout(
        title="Activity Over Time",
        template="plotly_dark",
        height=330,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=30
        ),
        xaxis_title="Time (seconds)",
        yaxis_title="Activity / Speed"
    )

    return fig


# =========================================================
# MOVEMENT ANALYSIS
# =========================================================

def movement_analysis(timeline):

    df = _timeline_to_dataframe(timeline)

    fig = go.Figure()

    if df.empty:

        fig.add_annotation(
            text="No movement data available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False
        )

    else:

        x = df["time_seconds"]

        columns = [
            ("distance", "Distance"),
            ("speed", "Speed"),
            ("current_speed", "Speed"),
            ("acceleration", "Acceleration")
        ]

        added = set()

        for column, label in columns:

            if column in df.columns and label not in added:

                values = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=values,
                        mode="lines",
                        name=label
                    )
                )

                added.add(label)

    fig.update_layout(
        title="Movement Analysis",
        template="plotly_dark",
        height=330,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=30
        ),
        xaxis_title="Time (seconds)",
        yaxis_title="Value"
    )

    return fig


# =========================================================
# PERSON MOVEMENT
# =========================================================

def person_movement_chart(person):

    timeline = person.get(
        "timeline",
        []
    )

    df = _timeline_to_dataframe(timeline)

    fig = go.Figure()

    if df.empty:

        fig.add_annotation(
            text="No movement timeline available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False
        )

    else:

        x = df["time_seconds"]

        for column, label in [
            ("speed", "Speed"),
            ("current_speed", "Current Speed"),
            ("acceleration", "Acceleration")
        ]:

            if column in df.columns:

                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=pd.to_numeric(
                            df[column],
                            errors="coerce"
                        ),
                        mode="lines",
                        name=label
                    )
                )

    fig.update_layout(
        title="Movement Over Time",
        template="plotly_dark",
        height=400,
        xaxis_title="Time (seconds)",
        yaxis_title="Value"
    )

    return fig