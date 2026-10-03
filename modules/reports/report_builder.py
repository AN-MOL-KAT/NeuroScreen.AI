"""
Comprehensive Report Builder for Integrated Neurodevelopmental Screening Pipeline
Generates standalone HTML, JSON, and TXT reports with embedded visualizations,
complete parameter measurements, clinical units, and model predictions.
"""

import os
import json
import base64
from pathlib import Path
from typing import Dict, Any, Optional


class ReportBuilder:
    """Builds comprehensive multimodal HTML, JSON, and TXT reports."""

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir) if output_dir else Path("outputs") / "reports"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _img_to_base64(img_path: Optional[str]) -> str:
        """Converts an image file to a base64 data URI string."""
        if not img_path or not os.path.exists(img_path):
            return ""
        try:
            with open(img_path, "rb") as f:
                data = base64.b64encode(f.read()).decode("utf-8")
            return f"data:image/png;base64,{data}"
        except Exception:
            return ""

    def generate(
        self,
        video_path: str,
        behavioural_data: Dict[str, Any],
        gait_data: Dict[str, Any],
        audio_data: Dict[str, Any],
        fusion_data: Dict[str, Any]
    ) -> Dict[str, str]:
        """Generates all reports and returns their paths."""
        video_name = os.path.basename(video_path)

        html_path = self.output_dir / "analysis_report.html"
        json_path = self.output_dir / "analysis_report.json"
        txt_path = self.output_dir / "analysis_report.txt"

        screening = fusion_data.get("screening_result", {})
        predicted_class = screening.get("predicted_class", "Normal")
        confidence_pct = screening.get("confidence_pct", 0.0)
        probabilities = screening.get("probabilities", {})

        # Save JSON
        master_json = {
            "title": "Integrated Neurodevelopmental Surveillance & Biomechanical Analysis Report",
            "video_file": video_name,
            "disclaimer": "Model Prediction / Experimental Screening Result. Research only; not a clinical medical diagnosis.",
            "final_evaluation": screening,
            "behavioural_analysis": {
                "parameters": behavioural_data.get("behavioural_parameters", {}),
                "summary": behavioural_data.get("summary", {}),
                "graphs": behavioural_data.get("graphs", {})
            },
            "gait_analysis": {
                "clinical_15_features": gait_data.get("clinical_15_features", {}),
                "kinematic_biomarkers": gait_data.get("kinematic_biomarkers", {}),
                "model_prediction": gait_data.get("model_prediction", {}),
                "graphs": gait_data.get("graphs", {})
            },
            "audio_analysis": {
                "audio_present": audio_data.get("audio_present", False),
                "verification_status": audio_data.get("verification_status", "Unverified (No Audio)"),
                "message": audio_data.get("message", ""),
                "acoustic_43_features": audio_data.get("acoustic_43_features", {}),
                "time_series_metrics": {
                    k: {sub_k: v[sub_k] for sub_k in ["value", "label", "unit"] if sub_k in v}
                    for k, v in audio_data.get("time_series_metrics", {}).items() if isinstance(v, dict)
                },
                "model_prediction": audio_data.get("model_prediction", {}),
                "graphs": audio_data.get("graphs", {})
            },
            "fusion": {
                "feature_counts": fusion_data.get("feature_counts", {}),
                "combined_features": fusion_data.get("combined_features", {})
            }
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(master_json, f, indent=2, default=str)

        # Save TXT
        self._write_txt_report(txt_path, video_name, screening, behavioural_data, gait_data, audio_data, fusion_data)

        # Save HTML
        self._write_html_report(html_path, video_name, screening, behavioural_data, gait_data, audio_data, fusion_data)

        return {
            "html": str(html_path),
            "json": str(json_path),
            "txt": str(txt_path)
        }

    def _write_txt_report(self, path: Path, video_name: str, screening: Dict[str, Any],
                          beh: Dict[str, Any], gait: Dict[str, Any], audio: Dict[str, Any], fusion: Dict[str, Any]):
        with open(path, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("INTEGRATED MULTIMODAL NEURODEVELOPMENTAL SCREENING REPORT\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Source Video  : {video_name}\n")
            f.write("Classification: Model Prediction / Experimental Screening Result\n")
            f.write(f"Predicted Class: {screening.get('predicted_class')}\n")
            f.write(f"Confidence    : {screening.get('confidence_pct'):.2f}%\n")
            f.write(f"Probabilities : ADHD: {screening.get('probabilities', {}).get('ADHD', 0):.1f}% | "
                    f"ASD: {screening.get('probabilities', {}).get('ASD', 0):.1f}% | "
                    f"Normal: {screening.get('probabilities', {}).get('Normal', 0):.1f}%\n\n")
            f.write("-" * 80 + "\n")
            f.write("1. BEHAVIOURAL ANALYSIS PARAMETERS\n")
            f.write("-" * 80 + "\n")
            for k, v in beh.get("behavioural_parameters", {}).items():
                f.write(f"  - {k:<30}: {v}\n")
            f.write("\n" + "-" * 80 + "\n")
            f.write("2. GAIT ANALYSIS PARAMETERS (15 Clinical + Kinematic Biomarkers)\n")
            f.write("-" * 80 + "\n")
            for k, v in gait.get("clinical_15_features", {}).items():
                f.write(f"  - {k:<30}: {v}\n")
            for k, v in gait.get("kinematic_biomarkers", {}).items():
                f.write(f"  - {k:<30}: {v}\n")
            f.write("\n" + "-" * 80 + "\n")
            f.write("3. AUDIO ANALYSIS PARAMETERS (43 Acoustic + Acoustic Profile)\n")
            f.write("-" * 80 + "\n")
            has_audio = audio.get("audio_present", False) and audio.get("verification_status") != "Unverified (No Audio)"
            if has_audio:
                f.write(f"  Status               : VERIFIED\n")
                f.write(f"  AudioCNN Prediction  : {audio.get('model_prediction', {}).get('predicted_class', 'N/A')}\n")
                for k, v in audio.get("acoustic_43_features", {}).items():
                    f.write(f"  - {k:<30}: {v}\n")
            else:
                f.write("  Status               : UNVERIFIED (No audible track or silent stream detected)\n")
                f.write("  Multimodal Weight    : 0.00 (Excluded from final screening consensus)\n")
                f.write("  Acoustic Features    : 0 (Bypassed to prevent synthetic artifacts)\n")
            f.write("\n" + "=" * 80 + "\n")

    def _write_html_report(self, path: Path, video_name: str, screening: Dict[str, Any],
                           beh: Dict[str, Any], gait: Dict[str, Any], audio: Dict[str, Any], fusion: Dict[str, Any]):
        probs = screening.get("probabilities", {})
        pred_class = screening.get("predicted_class", "Normal")
        conf_pct = screening.get("confidence_pct", 0.0)

        # Audio status badge text
        has_audio = audio.get('audio_present', False) and audio.get('verification_status') != "Unverified (No Audio)"
        audio_badge_val = audio.get('model_prediction', {}).get('predicted_class', 'Normal') if has_audio else 'Unverified (No Audio)'
        audio_subtext = 'PyTorch AudioCNN (Mel Spectrogram)' if has_audio else 'Status: Unverified / Silent (0% Weight)'

        # Badge color
        badge_color = "#4caf50" if pred_class == "Normal" else ("#ff5722" if pred_class == "ADHD" else "#9c27b0")

        # Encode Graphs to Base64
        beh_graphs = {k: self._img_to_base64(v) for k, v in beh.get("graphs", {}).items()}
        gait_graphs = {k: self._img_to_base64(v) for k, v in gait.get("graphs", {}).items()}
        audio_graphs = {k: self._img_to_base64(v) for k, v in audio.get("graphs", {}).items()}
        fusion_graphs = {k: self._img_to_base64(v) for k, v in fusion.get("graphs", {}).items()}
        # Build Audio Section HTML
        if has_audio:
            pitch_val = audio.get('time_series_metrics', {}).get('pitch', {}).get('value', 0.0)
            pitch_lbl = audio.get('time_series_metrics', {}).get('pitch', {}).get('label', 'N/A')
            loud_val = audio.get('time_series_metrics', {}).get('loudness', {}).get('value', 0.0)
            voice_lbl = audio.get('time_series_metrics', {}).get('speech_activity', {}).get('label', 'N/A')
            spec_val = audio.get('time_series_metrics', {}).get('spectral_centroid', {}).get('value', 0.0)
            zcr_val = audio.get('time_series_metrics', {}).get('zero_crossing_rate', {}).get('value', 0.0)
            cnn_pred = audio.get('model_prediction', {}).get('predicted_class', 'N/A')

            mel_img = f'<div class="graph-container"><img src="{audio_graphs["mel_spectrogram"]}" alt="Mel Spectrogram"></div>' if "mel_spectrogram" in audio_graphs and audio_graphs["mel_spectrogram"] else ''
            pitch_img = f'<div class="graph-container"><img src="{audio_graphs["pitch_contour"]}" alt="Pitch Contour"></div>' if "pitch_contour" in audio_graphs and audio_graphs["pitch_contour"] else ''
            loud_img = f'<div class="graph-container"><img src="{audio_graphs["loudness_envelope"]}" alt="Loudness Envelope"></div>' if "loudness_envelope" in audio_graphs and audio_graphs["loudness_envelope"] else ''
            speech_img = f'<div class="graph-container"><img src="{audio_graphs["speech_activity"]}" alt="Speech Activity"></div>' if "speech_activity" in audio_graphs and audio_graphs["speech_activity"] else ''

            audio_section_html = f'''
    <div class="section-title">
      <span>3. Audio Analysis</span>
      <span style="font-size: 14px; font-weight: normal; color: var(--accent);">43 Acoustic Parameters + CNN &amp; Time-Series Profiling</span>
    </div>
    
    <div class="grid-3">
      <div class="param-card"><div class="param-name">Pitch (Median)</div><div class="param-value">{pitch_val:.1f}<span class="param-unit">Hz ({pitch_lbl})</span></div></div>
      <div class="param-card"><div class="param-name">Loudness (Median)</div><div class="param-value">{loud_val:.1f}<span class="param-unit">dBFS</span></div></div>
      <div class="param-card"><div class="param-name">Voice Activity</div><div class="param-value">{voice_lbl}</div></div>
      <div class="param-card"><div class="param-name">Spectral Centroid</div><div class="param-value">{spec_val:.1f}<span class="param-unit">Hz</span></div></div>
      <div class="param-card"><div class="param-name">Zero-Crossing Rate</div><div class="param-value">{zcr_val:.3f}</div></div>
      <div class="param-card"><div class="param-name">AudioCNN Output</div><div class="param-value">{cnn_pred}</div></div>
    </div>
    
    <div class="grid-2" style="margin-top: 20px;">
      {mel_img}
      {pitch_img}
      {loud_img}
      {speech_img}
    </div>
'''
        else:
            audio_section_html = '''
    <div class="section-title">
      <span>3. Audio Analysis</span>
      <span style="font-size: 14px; font-weight: normal; color: #f59e0b;">Status: Unverified (No Audible Signal Detected)</span>
    </div>
    <div class="param-card" style="border-color: #f59e0b; background: rgba(245, 158, 11, 0.08); padding: 18px;">
      <h4 style="color: #f59e0b; margin: 0 0 6px 0; font-size: 15px;">⚠️ Audio Track Absent or Silent (Unverified)</h4>
      <p style="color: #cbd5e1; font-size: 13px; margin: 0; line-height: 1.5;">
        The uploaded video file contains no valid audio track or the extracted audio signal is silent / muted. 
        To prevent synthetic artifacts, <strong>acoustic feature extraction was omitted</strong>. 
        Audio weighting in multimodal fusion was set to <strong>0.00</strong>, with the consensus screening evaluation calculated exclusively from 2D Gait Biomechanics (70%) and Behavioural Dynamics (30%).
      </p>
    </div>
'''

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Multimodal Neurodevelopmental Analysis Report</title>
<style>
  :root {{
    --bg-color: #0f172a;
    --card-bg: #1e293b;
    --card-border: #334155;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    --accent: #38bdf8;
    --adhd-color: #f97316;
    --asd-color: #a855f7;
    --normal-color: #22c55e;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: var(--bg-color); color: var(--text-primary); line-height: 1.5; padding: 24px; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  .header {{ background: linear-gradient(135deg, #1e293b, #0f172a); border: 1px solid var(--card-border); border-radius: 12px; padding: 24px; margin-bottom: 24px; }}
  .header h1 {{ font-size: 26px; font-weight: 700; margin-bottom: 8px; color: #fff; }}
  .header p {{ color: var(--text-secondary); font-size: 14px; }}
  
  .screening-card {{ background: var(--card-bg); border: 2px solid {badge_color}; border-radius: 12px; padding: 24px; margin-bottom: 28px; }}
  .screening-badge {{ display: inline-block; background-color: {badge_color}; color: #fff; padding: 6px 14px; border-radius: 20px; font-size: 14px; font-weight: 700; text-transform: uppercase; margin-bottom: 12px; }}
  .result-title {{ font-size: 32px; font-weight: 800; color: #fff; margin-bottom: 6px; }}
  .probabilities-bar {{ display: flex; height: 28px; border-radius: 8px; overflow: hidden; margin: 16px 0; background: #334155; }}
  .prob-fill {{ display: flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 700; color: #fff; }}
  .prob-adhd {{ width: {probs.get('ADHD', 0)}%; background-color: var(--adhd-color); }}
  .prob-asd {{ width: {probs.get('ASD', 0)}%; background-color: var(--asd-color); }}
  .prob-normal {{ width: {probs.get('Normal', 0)}%; background-color: var(--normal-color); }}
  
  .section {{ background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px; padding: 24px; margin-bottom: 28px; }}
  .section-title {{ font-size: 20px; font-weight: 700; margin-bottom: 16px; border-bottom: 1px solid var(--card-border); padding-bottom: 8px; display: flex; align-items: center; justify-content: space-between; }}
  
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; margin-top: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-top: 16px; }}
  .param-card {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 12px 16px; }}
  .param-name {{ font-size: 12px; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.5px; }}
  .param-value {{ font-size: 18px; font-weight: 700; color: #fff; margin-top: 4px; }}
  .param-unit {{ font-size: 12px; font-weight: 400; color: var(--text-secondary); margin-left: 4px; }}
  
  .graph-container {{ background: #0f172a; border: 1px solid var(--card-border); border-radius: 8px; padding: 12px; text-align: center; }}
  .graph-container img {{ max-width: 100%; height: auto; border-radius: 6px; }}
  
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
  th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #334155; font-size: 13px; }}
  th {{ background-color: #0f172a; color: var(--text-secondary); font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }}
  tr:hover {{ background-color: rgba(255, 255, 255, 0.02); }}
  
  .disclaimer {{ font-size: 12px; color: #64748b; font-style: italic; margin-top: 16px; border-top: 1px dashed #334155; padding-top: 12px; }}
</style>
</head>
<body>
<div class="container">

  <!-- Header -->
  <div class="header">
    <h1>Multimodal Neurodevelopmental Screening Report</h1>
    <p>Automated Analysis Pipeline Integrating Surveillance Video Behaviour, 2D Pose Gait Biomechanics, and Acoustic Speech Analysis</p>
    <p style="margin-top: 6px; color: #38bdf8;"><strong>Analyzed Video:</strong> {video_name}</p>
  </div>

  <!-- Multimodal Final Screening Card -->
  <div class="screening-card">
    <div class="screening-badge">Model Prediction / Experimental Screening Result</div>
    <div class="result-title">Predicted Class: {pred_class} ({conf_pct:.1f}% Confidence)</div>
    <p style="color: var(--text-secondary);">Ensemble evaluation combining validated models across visual behaviour, gait kinematics, and vocal acoustic patterns.</p>
    
    <div class="probabilities-bar">
      <div class="prob-fill prob-adhd">{probs.get('ADHD', 0):.1f}% ADHD</div>
      <div class="prob-fill prob-asd">{probs.get('ASD', 0):.1f}% ASD</div>
      <div class="prob-fill prob-normal">{probs.get('Normal', 0):.1f}% Normal</div>
    </div>
    
    <div class="grid-3" style="margin-top: 20px;">
      <div class="param-card">
        <div class="param-name">Gait Model</div>
        <div class="param-value">{gait.get('model_prediction', {}).get('predicted_class', 'N/A')}</div>
        <div style="font-size: 12px; color: var(--text-secondary);">Random Forest (15 Clinical Feats)</div>
      </div>
      <div class="param-card">
        <div class="param-name">Audio Model</div>
        <div class="param-value">{audio_badge_val}</div>
        <div style="font-size: 12px; color: var(--text-secondary);">{audio_subtext}</div>
      </div>
      <div class="param-card">
        <div class="param-name">Behavioural Indicators</div>
        <div class="param-value">{beh.get('behavioural_parameters', {}).get('adhd_label', 'LOW')} / {beh.get('behavioural_parameters', {}).get('autism_label', 'LOW')}</div>
        <div style="font-size: 12px; color: var(--text-secondary);">ADHD / Autism Indicator Scores</div>
      </div>
    </div>
    
    <p class="disclaimer">
      <strong>Clinical Disclaimer:</strong> This evaluation is an experimental screening result generated by computer vision and acoustic ML models. It does NOT constitute a clinical psychiatric diagnosis. Professional evaluation by licensed healthcare providers is required.
    </p>
  </div>

  <!-- Section 1: Behavioural Analysis -->
  <div class="section">
    <div class="section-title">
      <span>1. Behavioural Analysis</span>
      <span style="font-size: 14px; font-weight: normal; color: var(--accent);">Tracking & Multi-Stream Face/Hands/Motion</span>
    </div>
    <div class="grid-3">
      <div class="param-card"><div class="param-name">Activity Level</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('activity_level', 'LOW')}</div></div>
      <div class="param-card"><div class="param-name">Current State</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('current_state', 'UNKNOWN')}</div></div>
      <div class="param-card"><div class="param-name">Attention Score</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('attention_score', 100.0):.1f}<span class="param-unit">%</span></div></div>
      <div class="param-card"><div class="param-name">Total Distance</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('total_distance_px', 0.0):.1f}<span class="param-unit">px</span></div></div>
      <div class="param-card"><div class="param-name">Average Speed</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('average_speed_px_frame', 0.0):.2f}<span class="param-unit">px/f</span></div></div>
      <div class="param-card"><div class="param-name">Direction Changes</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('direction_changes', 0)}</div></div>
      <div class="param-card"><div class="param-name">Face Visibility</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('face_visibility_pct', 0.0):.1f}<span class="param-unit">%</span></div></div>
      <div class="param-card"><div class="param-name">Blink Rate</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('blink_rate_per_min', 0.0):.1f}<span class="param-unit">/min</span></div></div>
      <div class="param-card"><div class="param-name">Hand Motion</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('hand_motion_px', 0.0):.1f}<span class="param-unit">px</span></div></div>
      <div class="param-card"><div class="param-name">Face Touch Count</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('face_touch_count', 0)}</div></div>
      <div class="param-card"><div class="param-name">ADHD Indicator Score</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('adhd_score', 0)}<span class="param-unit">({beh.get('behavioural_parameters', {}).get('adhd_label', 'LOW')})</span></div></div>
      <div class="param-card"><div class="param-name">Autism Indicator Score</div><div class="param-value">{beh.get('behavioural_parameters', {}).get('autism_score', 0)}<span class="param-unit">({beh.get('behavioural_parameters', {}).get('autism_label', 'LOW')})</span></div></div>
    </div>
    
    <div class="grid-2">
      {f'<div class="graph-container"><img src="{beh_graphs["activity_over_time"]}" alt="Activity Over Time"></div>' if "activity_over_time" in beh_graphs and beh_graphs["activity_over_time"] else ''}
      {f'<div class="graph-container"><img src="{beh_graphs["movement_dynamics"]}" alt="Movement Dynamics"></div>' if "movement_dynamics" in beh_graphs and beh_graphs["movement_dynamics"] else ''}
      {f'<div class="graph-container"><img src="{beh_graphs["gaze_attention"]}" alt="Gaze Attention"></div>' if "gaze_attention" in beh_graphs and beh_graphs["gaze_attention"] else ''}
      {f'<div class="graph-container"><img src="{beh_graphs["hand_behavior"]}" alt="Hand Motion"></div>' if "hand_behavior" in beh_graphs and beh_graphs["hand_behavior"] else ''}
    </div>
  </div>

  <!-- Section 2: Gait Analysis -->
  <div class="section">
    <div class="section-title">
      <span>2. Gait Analysis (Streamlit Removed)</span>
      <span style="font-size: 14px; font-weight: normal; color: var(--accent);">15 Standard Clinical Parameters + Kinematic Biomarkers</span>
    </div>
    
    <h3 style="font-size: 15px; margin: 12px 0 6px 0; color: #cbd5e1;">Standard Clinical Spatiotemporal Parameters</h3>
    <table>
      <thead>
        <tr><th>Parameter</th><th>Measured Value</th><th>Clinical Unit</th><th>Biomarker Relevance</th></tr>
      </thead>
      <tbody>
        <tr><td>Walking Speed</td><td>{gait.get('clinical_15_features', {}).get('Walking_Speed_m_s', 0.0):.3f}</td><td>m/s</td><td>General locomotor function</td></tr>
        <tr><td>Cadence</td><td>{gait.get('clinical_15_features', {}).get('Cadence_steps_min', 0.0):.1f}</td><td>steps/min</td><td>Rhythmicity</td></tr>
        <tr><td>Step Length</td><td>{gait.get('clinical_15_features', {}).get('Step_Length_cm', 0.0):.1f}</td><td>cm</td><td>Spatial symmetry</td></tr>
        <tr><td>Stride Length</td><td>{gait.get('clinical_15_features', {}).get('Stride_Length_cm', 0.0):.1f}</td><td>cm</td><td>Full gait cycle span</td></tr>
        <tr><td>Step Time</td><td>{gait.get('clinical_15_features', {}).get('Step_Time_s', 0.0):.3f}</td><td>s</td><td>Temporal pacing</td></tr>
        <tr><td>Gait Cycle Time</td><td>{gait.get('clinical_15_features', {}).get('Gait_Cycle_Time_s', 0.0):.3f}</td><td>s</td><td>Total cycle duration</td></tr>
        <tr><td>Stance Time</td><td>{gait.get('clinical_15_features', {}).get('Stance_Time_s', 0.0):.3f}</td><td>s</td><td>Support phase</td></tr>
        <tr><td>Swing Time</td><td>{gait.get('clinical_15_features', {}).get('Swing_Time_s', 0.0):.3f}</td><td>s</td><td>Non-weightbearing phase</td></tr>
        <tr><td>Double Support Time</td><td>{gait.get('clinical_15_features', {}).get('Double_Support_Time_s', 0.0):.3f}</td><td>s</td><td>Stability marker</td></tr>
        <tr><td>Step Width</td><td>{gait.get('clinical_15_features', {}).get('Step_Width_cm', 0.0):.1f}</td><td>cm</td><td>Base of support width</td></tr>
        <tr><td>Toe Out / Foot Pitch Angle</td><td>{gait.get('clinical_15_features', {}).get('Toe_Out_Angle_deg', 0.0):.1f}</td><td>deg</td><td>Equinus toe-walking (ASD)</td></tr>
        <tr><td>Stride Time CV</td><td>{gait.get('clinical_15_features', {}).get('Stride_Time_CV_percent', 0.0):.1f}</td><td>%</td><td>High variability in ADHD</td></tr>
        <tr><td>Stride Length CV</td><td>{gait.get('clinical_15_features', {}).get('Stride_Length_CV_percent', 0.0):.1f}</td><td>%</td><td>Rhythm stability</td></tr>
        <tr><td>Step Length CV</td><td>{gait.get('clinical_15_features', {}).get('Step_Length_CV_percent', 0.0):.1f}</td><td>%</td><td>Spatial regularity</td></tr>
        <tr><td>Velocity CV</td><td>{gait.get('clinical_15_features', {}).get('Velocity_CV_percent', 0.0):.1f}</td><td>%</td><td>Speed fluctuations</td></tr>
      </tbody>
    </table>

    <div class="grid-2" style="margin-top: 20px;">
      {f'<div class="graph-container"><img src="{gait_graphs["trajectory_2d"]}" alt="2D Walking Trajectory"></div>' if "trajectory_2d" in gait_graphs and gait_graphs["trajectory_2d"] else ''}
      {f'<div class="graph-container"><img src="{gait_graphs["cumulative_distance"]}" alt="Cumulative Distance Progression"></div>' if "cumulative_distance" in gait_graphs and gait_graphs["cumulative_distance"] else ''}
      {f'<div class="graph-container"><img src="{gait_graphs["parameters_summary"]}" alt="Gait Parameters Overview"></div>' if "parameters_summary" in gait_graphs and gait_graphs["parameters_summary"] else ''}
    </div>
  </div>

  <!-- Section 3: Audio Analysis -->
  <div class="section">
    {audio_section_html}
  </div>

  <!-- Section 4: Multimodal Feature Fusion -->
  <div class="section">
    <div class="section-title">
      <span>4. Combined Feature Representation & Evaluation</span>
      <span style="font-size: 14px; font-weight: normal; color: var(--accent);">Feature Concatenation & Multi-Model Fusion</span>
    </div>
    <p style="color: var(--text-secondary); margin-bottom: 12px;">Total Unified Parameters Extracted: <strong>{fusion.get('feature_counts', {}).get('total', 0)}</strong> (Behavioural: {fusion.get('feature_counts', {}).get('behavioural', 0)}, Gait: {fusion.get('feature_counts', {}).get('gait', 0)}, Audio: {fusion.get('feature_counts', {}).get('audio', 0)})</p>
    
    <div class="grid-2">
      {f'<div class="graph-container"><img src="{fusion_graphs["probabilities_bar"]}" alt="Multimodal Probabilities"></div>' if "probabilities_bar" in fusion_graphs and fusion_graphs["probabilities_bar"] else ''}
      {f'<div class="graph-container"><img src="{fusion_graphs["feature_modalities"]}" alt="Feature Modalities Breakdown"></div>' if "feature_modalities" in fusion_graphs and fusion_graphs["feature_modalities"] else ''}
    </div>
  </div>

</div>
</body>
</html>
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
