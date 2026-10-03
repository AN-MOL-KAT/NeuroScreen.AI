import json
from pathlib import Path
import streamlit as st
from src.pipeline.inference_engine import GaitInferenceEngine

st.set_page_config(page_title="Clinical Gait Analyzer",layout="wide")
st.title("Clinical Gait Analyzer — Phase 1")
st.caption("Research/decision-support prototype. It is not a diagnostic medical device.")

uploaded=st.file_uploader("Upload a walking video",type=["mp4","avi","mov","mkv"])
model=st.text_input("Clinical model (.joblib), optional",value="")
max_frames=st.number_input("Maximum frames (0 = all)",min_value=0,value=0,step=100)

if uploaded:
    tmp=Path("outputs"); tmp.mkdir(exist_ok=True)
    video=tmp/"uploaded_video.mp4"
    video.write_bytes(uploaded.getbuffer())
    if st.button("Analyze gait",type="primary"):
        with st.spinner("Extracting pose and calculating gait parameters..."):
            try:
                engine=GaitInferenceEngine(
                    clinical_model_path=model.strip() or None
                )
                report=engine.run_on_video(
                    str(video),max_frames=max_frames or None
                )
                pred=report["prediction"]
                if pred["status"]=="NO_CLINICAL_MODEL":
                    st.info("Gait features were calculated. No trained clinical classifier is loaded, so no ASD/ADHD/TD classification is reported.")
                else:
                    st.metric("Model output",pred["label"])
                    if "confidence_pct" in pred:
                        st.metric("Model confidence",f'{pred["confidence_pct"]:.1f}%')
                    st.json(pred.get("probabilities",{}))
                st.subheader("Gait parameters")
                st.dataframe(report["metrics"])
                st.download_button(
                    "Download report JSON",
                    json.dumps({k:v for k,v in report.items() if k!="kpts_seq"},indent=2,default=str),
                    file_name="gait_report.json",
                    mime="application/json"
                )
            except Exception as e:
                st.error(str(e))
