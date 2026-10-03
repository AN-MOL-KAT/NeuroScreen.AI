import streamlit as st


def load_styles():

    st.markdown(
        """
        <style>

        /* =====================================================
           GLOBAL
        ===================================================== */

        .stApp {
            background: #0b111b;
        }

        .main .block-container {
            max-width: 1400px;
            padding-top: 2rem;
            padding-left: 2rem;
            padding-right: 2rem;
            padding-bottom: 4rem;
        }

        h1, h2, h3, h4, p {
            font-family: Arial, sans-serif;
        }

        /* =====================================================
           HEADER
        ===================================================== */

        .dashboard-header {
            background: #151d2b;
            border: 1px solid #26364c;
            border-radius: 16px;
            padding: 28px 32px;
            margin-bottom: 25px;
        }

        .header-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 20px;
        }

        .dashboard-title {
            font-size: 30px;
            font-weight: 700;
            color: #f5f7fb;
            margin-bottom: 6px;
        }

        .dashboard-subtitle {
            font-size: 15px;
            color: #8f9bae;
        }

        .analysis-status {
            background: #143b2b;
            color: #6ee7a0;
            border: 1px solid #286447;
            border-radius: 20px;
            padding: 9px 16px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.5px;
            white-space: nowrap;
        }

        /* =====================================================
           SECTION TITLES
           ===================================================== */

        .section-title {
            color: #f1f5f9;
            font-size: 19px;
            font-weight: 700;
            margin-top: 28px;
            margin-bottom: 14px;
            padding-bottom: 10px;
            border-bottom: 1px solid #26364c;
        }

        /* =====================================================
           METRIC CARDS
           ===================================================== */

        .metric-card {
            background: #151d2b;
            border: 1px solid #26364c;
            border-radius: 12px;
            padding: 20px;
            min-height: 100px;
        }

        .metric-label {
            color: #8f9bae;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.8px;
            margin-bottom: 10px;
        }

        .metric-value {
            color: #f5f7fb;
            font-size: 22px;
            font-weight: 600;
            word-break: break-word;
        }

        /* =====================================================
           SUMMARY
           ===================================================== */

        .summary-card {
            background: #151d2b;
            border: 1px solid #26364c;
            border-radius: 12px;
            padding: 22px;
            min-height: 125px;
        }

        .summary-label {
            color: #8f9bae;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.8px;
            margin-bottom: 10px;
        }

        .summary-value {
            color: #f5f7fb;
            font-size: 24px;
            font-weight: 700;
            margin-bottom: 6px;
        }

        .summary-detail {
            color: #718096;
            font-size: 12px;
        }

        /* =====================================================
           PEOPLE CARDS
           ===================================================== */

        .person-card {
            background: #151d2b;
            border: 1px solid #26364c;
            border-radius: 14px;
            padding: 22px;
            margin-bottom: 15px;
        }

        .person-title {
            color: #f5f7fb;
            text-align: center;
            font-size: 16px;
            font-weight: 700;
            padding-bottom: 15px;
            margin-bottom: 12px;
            border-bottom: 1px solid #26364c;
        }

        .person-row {
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid #1e2938;
        }

        .person-label {
            color: #8f9bae;
            font-size: 13px;
        }

        .person-value {
            color: #f5f7fb;
            font-size: 13px;
            font-weight: 600;
        }

        /* =====================================================
           EVENT CARDS
           ===================================================== */

        .event-card {
            background: #151d2b;
            border: 1px solid #26364c;
            border-radius: 10px;
            padding: 15px 18px;
            margin-bottom: 10px;
        }

        .event-top {
            display: flex;
            justify-content: space-between;
            gap: 10px;
        }

        .event-type {
            color: #f5f7fb;
            font-weight: 600;
            font-size: 13px;
        }

        .event-time {
            color: #8f9bae;
            font-size: 12px;
        }

        .event-description {
            color: #8f9bae;
            font-size: 12px;
            margin-top: 7px;
        }

        /* =====================================================
           VIDEO
           ===================================================== */

        .video-container {
            background: #151d2b;
            border: 1px solid #26364c;
            border-radius: 14px;
            padding: 18px;
        }

        /* =====================================================
           DISCLAIMER
           ===================================================== */

        .disclaimer {
            background: #171d28;
            border: 1px solid #354052;
            border-radius: 10px;
            padding: 16px 18px;
            margin-top: 30px;
            color: #9aa5b5;
            font-size: 12px;
            line-height: 1.6;
        }

        /* =====================================================
           STREAMLIT CLEANUP
           ===================================================== */

        [data-testid="stSidebar"] {
            background: #0d141f;
        }

        [data-testid="stMetric"] {
            background: transparent;
        }

        div[data-testid="stHorizontalBlock"] {
            gap: 1rem;
        }

        /* =====================================================
           MOBILE
           ===================================================== */

        @media (max-width: 800px) {

            .header-row {
                flex-direction: column;
                align-items: flex-start;
            }

            .dashboard-title {
                font-size: 24px;
            }

        }

        </style>
        """,
        unsafe_allow_html=True
    )