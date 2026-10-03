"""
========================================================================================
NeuroScreen AI - Multimodal Surveillance & Biomechanical Analysis Dashboard Web Server
========================================================================================
Flask-based Web Application providing:
1. Video upload and clinical sample video selection
2. Real-time background asynchronous multimodal analysis pipeline execution
3. Dynamic progress reporting and console logs
4. Interactive dashboard rendering:
   - Consensus Model Prediction / Experimental Screening Result
   - Probability distributions and sub-model consensus
   - Modality tabs: Gait (39 params), Behavioural (45 params), Audio (49 params)
   - Data-driven visualizations and embedded media playback
   - Searchable 133-feature matrix and report downloads
========================================================================================
"""

import sys
import os
import time
import json
import uuid
import threading
import mimetypes
from pathlib import Path
from typing import Dict, Any, Optional

from flask import (
    Flask, render_template, request, jsonify, send_file,
    send_from_directory, abort
)
from werkzeug.utils import secure_filename

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.gait.gait_runner import GaitAnalysisRunner
from modules.audio.audio_runner import AudioAnalysisRunner
from modules.behavioural.behaviour_runner import BehaviourAnalysisRunner
from modules.fusion.feature_fusion import FeatureFusionEngine
from modules.reports.report_builder import ReportBuilder

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "templates"),
    static_folder=str(PROJECT_ROOT / "static")
)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB max upload
app.config["UPLOAD_FOLDER"] = str(PROJECT_ROOT / "data" / "uploads")
app.config["OUTPUTS_FOLDER"] = str(PROJECT_ROOT / "outputs")
app.config["SAMPLE_VIDEOS_FOLDER"] = str(PROJECT_ROOT / "data" / "sample_videos")

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["OUTPUTS_FOLDER"], exist_ok=True)

# In-memory job tracking
jobs: Dict[str, Dict[str, Any]] = {}


def run_pipeline_worker(job_id: str, video_path: str, height: float):
    """Executes the multimodal pipeline in a background thread."""
    job = jobs[job_id]
    job["status"] = "running"
    job["progress"] = 5
    job["current_step"] = "Initializing multimodal modules..."
    job["logs"].append(f"[INFO] Started analysis for video: {os.path.basename(video_path)}")
    job["logs"].append(f"[INFO] Subject calibration height: {height:.2f} m")

    try:
        output_dir = app.config["OUTPUTS_FOLDER"]
        gait_runner = GaitAnalysisRunner(subject_height_m=height, output_dir=os.path.join(output_dir, "gait"))
        audio_runner = AudioAnalysisRunner(output_dir=os.path.join(output_dir, "audio"))
        behaviour_runner = BehaviourAnalysisRunner(output_dir=os.path.join(output_dir, "behavioural"))
        fusion_engine = FeatureFusionEngine(output_dir=os.path.join(output_dir, "fusion"))
        report_builder = ReportBuilder(output_dir=os.path.join(output_dir, "reports"))

        # Step 1: Gait Analysis (Pose & 39 parameters)
        job["progress"] = 15
        job["current_step"] = "Running Gait Analysis (Pose & 39 Kinematic Parameters)..."
        job["logs"].append("[INFO] Executing Gait Analysis with YOLOv8-pose...")
        try:
            gait_results = gait_runner.run(str(video_path), annotated_video=False)
            gait_pred = gait_results["model_prediction"]
            job["logs"].append(f"[SUCCESS] Gait complete: {len(gait_results['clinical_15_features'])} standard features extracted.")
            job["logs"].append(f"[INFO] Gait Model: {gait_pred['predicted_class']} ({gait_pred.get('confidence_pct', 0.0):.1f}%)")
        except Exception as e:
            job["logs"].append(f"[WARNING] Gait analysis issue: {str(e)}")
            gait_results = {
                "clinical_15_features": {},
                "kinematic_biomarkers": {},
                "model_prediction": {"predicted_class": "Error", "confidence_pct": 0.0, "probabilities": {}},
                "graphs": {}
            }

        # Step 2: Audio Analysis (Demuxing & 49 parameters)
        job["progress"] = 40
        job["current_step"] = "Running Audio Analysis (Demuxing Track & 49 Acoustic Parameters)..."
        job["logs"].append("[INFO] Demuxing audio stream and extracting acoustic features...")
        try:
            audio_results = audio_runner.run(str(video_path))
            if audio_results.get("audio_present", False) and audio_results.get("verification_status") != "Unverified (No Audio)":
                audio_pred = audio_results["model_prediction"]
                job["logs"].append(f"[SUCCESS] Audio complete: {len(audio_results['acoustic_43_features'])} acoustic parameters extracted.")
                job["logs"].append(f"[INFO] AudioCNN: {audio_pred['predicted_class']} ({audio_pred.get('confidence', 0.0)*100:.1f}%)")
            else:
                reason = audio_results.get("message", "No valid audio track detected.")
                job["logs"].append(f"[INFO] Audio: {reason}")
                job["logs"].append("[INFO] Audio Status: Unverified. Audio weight set to 0.00 in Multimodal Consensus.")
        except Exception as e:
            job["logs"].append(f"[WARNING] Audio analysis issue: {str(e)}")
            audio_results = audio_runner._unverified_result(str(e))

        # Step 3: Behavioural Analysis (YOLO tracking, Face, Gaze, Hands)
        job["progress"] = 65
        job["current_step"] = "Running Behavioural Analysis (YOLO Tracking, Face, Gaze, Hands)..."
        job["logs"].append("[INFO] Executing Behavioural Analysis engine...")
        try:
            beh_results = behaviour_runner.run(str(video_path))
            beh_params = beh_results["behavioural_parameters"]
            job["logs"].append(f"[SUCCESS] Behaviour complete: {len(beh_params)} behavioural metrics extracted.")
            job["logs"].append(f"[INFO] Motor: {beh_params.get('activity_level', 'N/A')} | State: {beh_params.get('current_state', 'N/A')}")
        except Exception as e:
            job["logs"].append(f"[WARNING] Behavioural analysis issue: {str(e)}")
            beh_results = {
                "summary": {},
                "behavioural_parameters": {},
                "timeline": {},
                "events": [],
                "graphs": {}
            }

        # Step 4: Multimodal Feature Fusion & Consensus Evaluation
        job["progress"] = 85
        job["current_step"] = "Combining All Features & Running Consensus Screening Evaluation..."
        job["logs"].append("[INFO] Performing feature fusion across all 133 parameters...")
        fusion_results = fusion_engine.fuse(
            behavioural_data=beh_results,
            gait_data=gait_results,
            audio_data=audio_results
        )
        screening = fusion_results["screening_result"]
        job["logs"].append(f"[SUCCESS] Consensus Screening: {screening.get('predicted_class')} ({screening.get('confidence_pct', 0.0):.1f}% confidence)")

        # Step 5: Report Generation
        job["progress"] = 95
        job["current_step"] = "Generating Visualizations & Comprehensive Reports..."
        job["logs"].append("[INFO] Building interactive HTML, JSON, and CSV reports...")
        reports = report_builder.generate(
            video_path=str(video_path),
            behavioural_data=beh_results,
            gait_data=gait_results,
            audio_data=audio_results,
            fusion_data=fusion_results
        )

        job["progress"] = 100
        job["status"] = "completed"
        job["current_step"] = "Analysis Complete!"
        job["logs"].append("[SUCCESS] Pipeline completed successfully!")

        # Load complete JSON report to return directly
        report_json_path = reports.get("json", "")
        if os.path.exists(report_json_path):
            with open(report_json_path, "r", encoding="utf-8") as f:
                job["results"] = json.load(f)
        else:
            job["results"] = {
                "final_evaluation": screening,
                "behavioural_analysis": beh_results,
                "gait_analysis": gait_results,
                "audio_analysis": audio_results,
                "fusion": fusion_results
            }

    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"[FATAL ERROR] {str(e)}")


@app.route("/")
def index():
    """Serves the main application UI."""
    return render_template("index.html")


@app.route("/api/samples", methods=["GET"])
def get_samples():
    """Returns available sample videos."""
    samples = []
    folder = Path(app.config["SAMPLE_VIDEOS_FOLDER"])
    if folder.exists():
        for f in folder.glob("*.mp4"):
            samples.append({
                "filename": f.name,
                "label": f.stem.replace("_", " ").title(),
                "path": str(f.resolve()),
                "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                "url": f"/media/sample/{f.name}"
            })
    return jsonify({"samples": samples})


@app.route("/api/upload", methods=["POST"])
def upload_video():
    """Handles video file upload."""
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    filename = secure_filename(file.filename)
    if not filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        return jsonify({"error": "Unsupported video format. Use MP4, AVI, MOV, or MKV."}), 400

    unique_name = f"{uuid.uuid4().hex[:8]}_{filename}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    file_size_mb = round(os.path.getsize(save_path) / (1024 * 1024), 2)
    return jsonify({
        "status": "success",
        "filename": filename,
        "saved_path": save_path,
        "size_mb": file_size_mb,
        "url": f"/media/upload/{unique_name}"
    })


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Starts the analysis job asynchronously."""
    data = request.get_json() or {}
    video_path = data.get("video_path")
    height = float(data.get("height", 1.70))

    if not video_path or not os.path.exists(video_path):
        return jsonify({"error": f"Video file not found: {video_path}"}), 400

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "job_id": job_id,
        "video_path": video_path,
        "video_name": os.path.basename(video_path),
        "height": height,
        "status": "queued",
        "progress": 0,
        "current_step": "Queueing job...",
        "logs": [],
        "results": None,
        "error": None
    }

    thread = threading.Thread(target=run_pipeline_worker, args=(job_id, video_path, height), daemon=True)
    thread.start()

    return jsonify({"job_id": job_id, "status": "queued"})


@app.route("/api/status/<job_id>", methods=["GET"])
def get_status(job_id: str):
    """Returns the current status of an analysis job."""
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/api/latest_results", methods=["GET"])
def get_latest_results():
    """Returns the most recent analysis results from the outputs folder if available."""
    json_path = Path(app.config["OUTPUTS_FOLDER"]) / "reports" / "analysis_report.json"
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return jsonify({"status": "success", "results": data})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500
    return jsonify({"status": "none", "message": "No previous analysis found"}), 404


@app.route("/media/<source>/<filename>")
def serve_video(source: str, filename: str):
    """Streams video files supporting HTTP 206 partial content."""
    if source == "sample":
        folder = app.config["SAMPLE_VIDEOS_FOLDER"]
    elif source == "upload":
        folder = app.config["UPLOAD_FOLDER"]
    else:
        abort(404)

    file_path = os.path.join(folder, filename)
    if not os.path.exists(file_path):
        abort(404)

    mime, _ = mimetypes.guess_type(file_path)
    return send_file(file_path, mimetype=mime or "video/mp4", conditional=True)


@app.route("/outputs/<path:filepath>")
def serve_output(filepath: str):
    """Serves generated graphs, audio files, and reports."""
    file_path = os.path.join(app.config["OUTPUTS_FOLDER"], filepath)
    if not os.path.exists(file_path):
        abort(404)
    mime, _ = mimetypes.guess_type(file_path)
    return send_file(file_path, mimetype=mime, conditional=True)


@app.route("/download/<file_type>")
def download_file(file_type: str):
    """Allows downloading generated CSVs, HTML reports, or JSON summaries."""
    outputs = Path(app.config["OUTPUTS_FOLDER"])
    if file_type == "csv":
        path = outputs / "fusion" / "combined_features.csv"
        as_name = "multimodal_combined_features_133.csv"
    elif file_type == "html":
        path = outputs / "reports" / "analysis_report.html"
        as_name = "neurodevelopmental_analysis_report.html"
    elif file_type == "json":
        path = outputs / "reports" / "analysis_report.json"
        as_name = "neurodevelopmental_analysis_data.json"
    elif file_type == "audio":
        path = outputs / "audio" / "extracted_audio.wav"
        as_name = "extracted_audio.wav"
    else:
        abort(404)

    if not path.exists():
        abort(404)
    if file_type == "audio" and request.args.get("download") != "1":
        return send_file(path, mimetype="audio/wav", as_attachment=False, conditional=True)
    return send_file(path, as_attachment=True, download_name=as_name)


if __name__ == "__main__":
    import webbrowser
    import socket
    import argparse

    parser = argparse.ArgumentParser(description="NeuroScreen AI Dashboard Server")
    parser.add_argument("--port", type=int, default=None, help="Port to run server on")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    cli_args = parser.parse_args()

    host = "127.0.0.1"

    if cli_args.port:
        port = cli_args.port
    else:
        # Check if 5050 is free, otherwise check 5000 or find next free port
        port = 5050
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((host, port)) == 0:
                # 5050 is busy, try 5051
                port = 5051

    url = f"http://{host}:{port}"
    print("=" * 70)
    print(f"🚀 NeuroScreen AI Web Dashboard running at: {url}")
    print("=" * 70)

    if not cli_args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    app.run(host=host, port=port, debug=False, threaded=True)

