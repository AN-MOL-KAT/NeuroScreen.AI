"""
========================================================================================
NeuroScreen AI - Streamlit Dashboard UI
========================================================================================
Streamlit-based Multimodal Surveillance & Biomechanical Analysis Dashboard.
Allows:
1. Video upload or selection of pre-loaded clinical sample videos
2. Execution of the complete multimodal pipeline (45 Behavioural + 39 Gait + 49 Audio = 133 Features)
3. Interactive dashboard showing:
   - Consensus Model Prediction / Experimental Screening Result (ADHD / ASD / Normal)
   - Modality tabs (Gait, Behavioural, Audio, 133 Combined Features, Full Report)
   - Visualizations, metrics cards, and download buttons
========================================================================================
"""

import sys
import os
import time
import json
from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.gait.gait_runner import GaitAnalysisRunner
from modules.audio.audio_runner import AudioAnalysisRunner
from modules.behavioural.behaviour_runner import BehaviourAnalysisRunner
from modules.fusion.feature_fusion import FeatureFusionEngine
from modules.reports.report_builder import ReportBuilder

# Streamlit Page Config
st.set_page_config(
    page_title="NeuroScreen AI - Multimodal Screening Suite",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main { background-color: #070b14; }
    .stMetric {
        background-color: #0f172a;
        padding: 12px;
        border-radius: 10px;
        border: 1px solid #1e293b;
    }
    .metric-card {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(51, 65, 85, 0.5);
        border-radius: 12px;
        padding: 16px;
    }
    .status-normal { color: #10b981; font-weight: bold; }
    .status-adhd { color: #f59e0b; font-weight: bold; }
    .status-asd { color: #8b5cf6; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "data" / "sample_videos"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Sidebar
st.sidebar.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
st.sidebar.title("NeuroScreen AI")
st.sidebar.caption("Multimodal Screening • 133 Features")
st.sidebar.markdown("---")

input_mode = st.sidebar.radio("Video Input Source:", ["Clinical Sample Videos", "Upload My Video File"])
selected_video_path = None

if input_mode == "Clinical Sample Videos":
    sample_files = list(SAMPLES_DIR.glob("*.mp4"))
    sample_names = [f.name for f in sample_files]
    choice = st.sidebar.selectbox("Select Sample Video:", sample_names)
    if choice:
        selected_video_path = str(SAMPLES_DIR / choice)
else:
    uploaded = st.sidebar.file_uploader("Upload Video File", type=["mp4", "avi", "mov", "mkv"])
    if uploaded is not None:
        save_path = UPLOADS_DIR / uploaded.name
        with open(save_path, "wb") as f:
            f.write(uploaded.getbuffer())
        selected_video_path = str(save_path)
        st.sidebar.success(f"Uploaded: {uploaded.name}")

subject_height = st.sidebar.number_input("Subject Height (meters):", min_value=0.5, max_value=2.5, value=1.70, step=0.01)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Modalities & Parameters:**
* **Behavioural:** 45 metrics
* **Gait Analysis:** 39 metrics
* **Audio Analysis:** 49 metrics
* **Total Features:** **133**
""")

# Header Banner
st.title("🧠 NeuroScreen AI")
st.caption("Integrated Multimodal Surveillance & Biomechanical Analysis Pipeline (Gait + Behaviour + Audio)")

# Top Video & Control Columns
col_vid, col_ctrl = st.columns([3, 2])

with col_vid:
    st.subheader("Input Video Stream")
    if selected_video_path and os.path.exists(selected_video_path):
        st.video(selected_video_path)
    else:
        st.info("Please select or upload a video file to proceed.")

with col_ctrl:
    st.subheader("Multimodal Execution")
    st.markdown(f"**Target Video:** `{Path(selected_video_path).name if selected_video_path else 'None'}`")
    st.markdown(f"**Calibrated Height:** `{subject_height:.2f} m`")

    run_clicked = st.button("⚡ Run Multimodal AI Screening", type="primary", use_container_width=True)

    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    if run_clicked and selected_video_path:
        progress_bar = progress_placeholder.progress(5)
        status_placeholder.text("Step 1/5: Initializing AI Modules...")

        output_dir = str(OUTPUTS_DIR)
        gait_runner = GaitAnalysisRunner(subject_height_m=subject_height, output_dir=os.path.join(output_dir, "gait"))
        audio_runner = AudioAnalysisRunner(output_dir=os.path.join(output_dir, "audio"))
        behaviour_runner = BehaviourAnalysisRunner(output_dir=os.path.join(output_dir, "behavioural"))
        fusion_engine = FeatureFusionEngine(output_dir=os.path.join(output_dir, "fusion"))
        report_builder = ReportBuilder(output_dir=os.path.join(output_dir, "reports"))

        # Step 1: Gait
        progress_bar.progress(25)
        status_placeholder.text("Step 2/5: Extracting 39 Gait Kinematic Biomarkers...")
        gait_res = gait_runner.run(selected_video_path, annotated_video=False)

        # Step 2: Audio
        progress_bar.progress(50)
        status_placeholder.text("Step 3/5: Demuxing Audio Stream & Extracting 49 Acoustic Features...")
        audio_res = audio_runner.run(selected_video_path)

        # Step 3: Behaviour
        progress_bar.progress(75)
        status_placeholder.text("Step 4/5: Running Behavioural Computer Vision (YOLO, Gaze, Hands)...")
        beh_res = behaviour_runner.run(selected_video_path)

        # Step 4: Fusion
        progress_bar.progress(90)
        status_placeholder.text("Step 5/5: Fusing All 133 Features & Evaluating Consensus...")
        fusion_res = fusion_engine.fuse(beh_res, gait_res, audio_res)

        # Step 5: Reports
        report_builder.generate(selected_video_path, beh_res, gait_res, audio_res, fusion_res)

        progress_bar.progress(100)
        status_placeholder.success("✓ Screening Complete! Dashboard Updated.")
        time.sleep(1)

# Load existing results from reports
report_json_path = OUTPUTS_DIR / "reports" / "analysis_report.json"
if report_json_path.exists():
    with open(report_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    st.markdown("---")

    # Final Evaluation Hero Card
    screening = data.get("final_evaluation", {})
    predicted_class = screening.get("predicted_class", "NORMAL").upper()
    conf = screening.get("confidence_pct", 0.0)
    probs = screening.get("probabilities", {})

    st.subheader("🎯 Model Prediction / Experimental Screening Result")

    col_res1, col_res2, col_res3, col_res4 = st.columns(4)
    with col_res1:
        st.metric("Consensus Classification", predicted_class)
    with col_res2:
        st.metric("Overall Confidence", f"{conf:.1f}%")
    with col_res3:
        st.metric("Normal Probability", f"{probs.get('Normal', 0.0):.1f}%")
    with col_res4:
        st.metric("ADHD / ASD Probability", f"{probs.get('ADHD', 0.0):.1f}% / {probs.get('ASD', 0.0):.1f}%")

    st.warning("⚠️ **Disclaimer:** Model Prediction / Experimental Screening Result. Research screening only; not a clinical medical diagnosis.")

    # Action buttons for download
    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        csv_file = OUTPUTS_DIR / "fusion" / "combined_features.csv"
        if csv_file.exists():
            with open(csv_file, "rb") as f:
                st.download_button("📥 Download Combined 133 Features (CSV)", f, file_name="combined_features_133.csv", mime="text/csv", use_container_width=True)
    with col_d2:
        html_file = OUTPUTS_DIR / "reports" / "analysis_report.html"
        if html_file.exists():
            with open(html_file, "rb") as f:
                st.download_button("📄 Download Full Clinical HTML Report", f, file_name="analysis_report.html", mime="text/html", use_container_width=True)
    with col_d3:
        json_file = OUTPUTS_DIR / "reports" / "analysis_report.json"
        if json_file.exists():
            with open(json_file, "rb") as f:
                st.download_button("💾 Download Full JSON Summary", f, file_name="analysis_report.json", mime="application/json", use_container_width=True)

    st.markdown("---")

    # Tabs
    tab_overview, tab_gait, tab_beh, tab_audio, tab_matrix = st.tabs([
        "📊 Multimodal Overview",
        "🚶 Gait Kinematics (39 Params)",
        "🧠 Behavioural Dynamics (45 Params)",
        "🎙️ Acoustic Analysis (49 Params)",
        "🧬 133 Features Matrix"
    ])

    with tab_overview:
        col_ov1, col_ov2 = st.columns(2)
        with col_ov1:
            st.markdown("#### Consensus Probabilities")
            prob_df = pd.DataFrame({
                "Condition": ["Normal", "ADHD", "ASD"],
                "Probability (%)": [probs.get("Normal", 0.0), probs.get("ADHD", 0.0), probs.get("ASD", 0.0)]
            })
            st.bar_chart(prob_df.set_index("Condition"))
        with col_ov2:
            st.markdown("#### Feature Dimensionality Breakdown")
            counts_df = pd.DataFrame({
                "Modality": ["Gait Kinematics", "Behavioural Surveillance", "Audio Acoustics"],
                "Features Count": [39, 45, 49]
            })
            st.bar_chart(counts_df.set_index("Modality"))

    with tab_gait:
        st.markdown("#### Gait Analysis Biomarkers (39 Parameters)")
        gait_data = data.get("gait_analysis", {})
        c15 = gait_data.get("clinical_15_features", {})
        kin = gait_data.get("kinematic_biomarkers", {})

        col_g1, col_g2, col_g3 = st.columns(3)
        with col_g1:
            p = OUTPUTS_DIR / "gait" / "graphs" / "gait_trajectory_2d.png"
            if p.exists():
                st.image(str(p), caption="2D Gait Trajectory", use_container_width=True)
        with col_g2:
            p = OUTPUTS_DIR / "gait" / "graphs" / "gait_cumulative_distance.png"
            if p.exists():
                st.image(str(p), caption="Cumulative Distance", use_container_width=True)
        with col_g3:
            p = OUTPUTS_DIR / "gait" / "graphs" / "gait_parameters_summary.png"
            if p.exists():
                st.image(str(p), caption="Gait Parameters Summary", use_container_width=True)

        gait_rows = [{"Parameter": k, "Value": v, "Category": "Spatiotemporal"} for k, v in c15.items()]
        gait_rows += [{"Parameter": k, "Value": v, "Category": "Kinematics"} for k, v in kin.items()]
        st.dataframe(pd.DataFrame(gait_rows), use_container_width=True)

    with tab_beh:
        st.markdown("#### Behavioural Surveillance & Dynamics (45 Parameters)")
        beh_data = data.get("behavioural_analysis", {})
        b_params = beh_data.get("parameters", {})

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            p = OUTPUTS_DIR / "behavioural" / "graphs" / "activity_over_time.png"
            if p.exists():
                st.image(str(p), caption="Activity Over Time", use_container_width=True)
            p = OUTPUTS_DIR / "behavioural" / "graphs" / "gaze_attention.png"
            if p.exists():
                st.image(str(p), caption="Gaze Attention", use_container_width=True)
        with col_b2:
            p = OUTPUTS_DIR / "behavioural" / "graphs" / "movement_dynamics.png"
            if p.exists():
                st.image(str(p), caption="Movement Dynamics", use_container_width=True)
            p = OUTPUTS_DIR / "behavioural" / "graphs" / "hand_behavior.png"
            if p.exists():
                st.image(str(p), caption="Hand Behavior", use_container_width=True)

        beh_rows = [{"Parameter": k, "Value": v} for k, v in b_params.items()]
        st.dataframe(pd.DataFrame(beh_rows), use_container_width=True)

    with tab_audio:
        st.markdown("#### Acoustic & Spectral Biomarkers (49 Parameters)")
        audio_data = data.get("audio_analysis", {})
        has_audio = audio_data.get("audio_present", False) and audio_data.get("verification_status") != "Unverified (No Audio)"

        if not has_audio:
            reason = audio_data.get("message", "No audible signal or valid audio track detected.")
            st.warning(f"⚠️ **Audio Status: Unverified** — {reason}\n\nAcoustic parameters were omitted to prevent synthetic artifacts, and audio weighting in multimodal consensus was set to **0.00**.")
        else:
            wav_p = OUTPUTS_DIR / "audio" / "extracted_audio.wav"
            if wav_p.exists():
                st.audio(str(wav_p))

            col_a1, col_a2, col_a3 = st.columns(3)
            with col_a1:
                p = OUTPUTS_DIR / "audio" / "graphs" / "mel_spectrogram.png"
                if p.exists():
                    st.image(str(p), caption="Mel Spectrogram", use_container_width=True)
                p = OUTPUTS_DIR / "audio" / "graphs" / "speech_activity.png"
                if p.exists():
                    st.image(str(p), caption="Speech Activity", use_container_width=True)
            with col_a2:
                p = OUTPUTS_DIR / "audio" / "graphs" / "pitch_contour.png"
                if p.exists():
                    st.image(str(p), caption="Pitch Contour (F0)", use_container_width=True)
                p = OUTPUTS_DIR / "audio" / "graphs" / "spectral_centroid.png"
                if p.exists():
                    st.image(str(p), caption="Spectral Centroid", use_container_width=True)
            with col_a3:
                p = OUTPUTS_DIR / "audio" / "graphs" / "loudness_envelope.png"
                if p.exists():
                    st.image(str(p), caption="Loudness Envelope", use_container_width=True)
                p = OUTPUTS_DIR / "audio" / "graphs" / "zero_crossing_rate.png"
                if p.exists():
                    st.image(str(p), caption="Zero Crossing Rate", use_container_width=True)

            a_params = audio_data.get("acoustic_43_features", {})
            audio_rows = [{"Parameter": k, "Value": v} for k, v in a_params.items()]
            st.dataframe(pd.DataFrame(audio_rows), use_container_width=True)

    with tab_matrix:
        st.markdown("#### Full 133 Combined Features Matrix")
        fusion_data = data.get("fusion", {})
        combined = fusion_data.get("combined_features", {})
        comb_rows = []
        for k, v in combined.items():
            mod = "Gait" if ("gait" in k or "cadence" in k or "step" in k or "stride" in k) else ("Audio" if ("audio" in k or "f0" in k or "mfcc" in k or "shimmer" in k or "jitter" in k) else "Behavioural")
            comb_rows.append({"Parameter": k, "Value": v, "Modality": mod})
        st.dataframe(pd.DataFrame(comb_rows), use_container_width=True)
else:
    st.info("Run an analysis on a video above to populate the screening dashboard.")
