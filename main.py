"""
========================================================================================
Integrated Multimodal Neurodevelopmental Surveillance & Biomechanical Analysis Pipeline
========================================================================================
Combines:
  1. Behavioural Analysis (Surveillance video: Tracking, Motion, Activity, Face, Hands)
  2. Gait Analysis (Clinical Spatiotemporal Kinematics + Biomechanical Biomarkers)
  3. Audio Analysis (43 Acoustic Parameters + Pitch/Loudness Time-Series + AudioCNN)
  4. Multimodal Feature Fusion & Ensemble Screening Evaluation

Single-command execution:
  python main.py --input <video_path>
"""

import sys
import os
import argparse
import time
from pathlib import Path

# Ensure root is in sys.path
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.gait.gait_runner import GaitAnalysisRunner
from modules.audio.audio_runner import AudioAnalysisRunner
from modules.behavioural.behaviour_runner import BehaviourAnalysisRunner
from modules.fusion.feature_fusion import FeatureFusionEngine
from modules.reports.report_builder import ReportBuilder


def main():
    parser = argparse.ArgumentParser(
        description="Unified Multimodal AI Pipeline: Behavioural, Gait, and Audio Analysis"
    )
    parser.add_argument(
        "--input", "--video", dest="input_video", type=str, required=True,
        help="Path to input video file (.mp4, .avi, .mov, etc.)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Root output directory (default: outputs)"
    )
    parser.add_argument(
        "--height", type=float, default=1.70,
        help="Subject height in meters for camera calibration (default: 1.70m)"
    )
    parser.add_argument(
        "--render-video", action="store_true",
        help="Render annotated gait tracking video"
    )
    args = parser.parse_args()

    video_path = Path(args.input_video).resolve()
    if not video_path.exists():
        print(f"[Error] Input video file not found: {video_path}")
        sys.exit(1)

    print("=" * 75)
    print("INTEGRATED MULTIMODAL NEURODEVELOPMENTAL SCREENING SYSTEM")
    print("=" * 75)
    print(f"Input Video   : {video_path}")
    print(f"Subject Height: {args.height} m")
    print(f"Output Root   : {Path(args.output_dir).resolve()}")
    print("-" * 75)

    start_time = time.time()

    # 1. Initialize Runners
    print("\n[Step 1/5] Initializing Analysis Modules...")
    gait_runner = GaitAnalysisRunner(subject_height_m=args.height, output_dir=os.path.join(args.output_dir, "gait"))
    audio_runner = AudioAnalysisRunner(output_dir=os.path.join(args.output_dir, "audio"))
    behaviour_runner = BehaviourAnalysisRunner(output_dir=os.path.join(args.output_dir, "behavioural"))
    fusion_engine = FeatureFusionEngine(output_dir=os.path.join(args.output_dir, "fusion"))
    report_builder = ReportBuilder(output_dir=os.path.join(args.output_dir, "reports"))

    # 2. Run Gait Analysis
    print("\n[Step 2/5] Running Gait Analysis (15 Clinical Parameters + Kinematics)...")
    try:
        gait_results = gait_runner.run(str(video_path), annotated_video=args.render_video)
        gait_pred = gait_results["model_prediction"]
        print(f"  ✓ Gait complete: {len(gait_results['clinical_15_features'])} standard features extracted.")
        print(f"  ✓ Gait Model Output: {gait_pred['predicted_class']} ({gait_pred['confidence_pct']:.1f}% confidence)")
    except Exception as e:
        print(f"  ✗ Gait analysis error: {e}")
        gait_results = {
            "clinical_15_features": {},
            "kinematic_biomarkers": {},
            "model_prediction": {"predicted_class": "Error", "confidence_pct": 0.0, "probabilities": {}},
            "graphs": {}
        }

    # 3. Run Audio Analysis
    print("\n[Step 3/5] Running Audio Analysis (Demuxing Audio Track & Acoustic Analysis)...")
    try:
        audio_results = audio_runner.run(str(video_path))
        if audio_results.get("audio_present", False):
            audio_pred = audio_results["model_prediction"]
            print(f"  ✓ Audio complete: {len(audio_results['acoustic_43_features'])} acoustic parameters extracted.")
            print(f"  ✓ AudioCNN Output: {audio_pred['predicted_class']} ({audio_pred['confidence'] * 100.0:.1f}% confidence)")
        else:
            print("  ℹ Audio stream: No audio track detected (proceeding in visual mode).")
    except Exception as e:
        print(f"  ✗ Audio analysis error: {e}")
        audio_results = {
            "audio_present": False,
            "acoustic_43_features": {},
            "time_series_metrics": {},
            "model_prediction": {"predicted_class": "Error", "confidence": 0.0, "probabilities": {}},
            "graphs": {}
        }

    # 4. Run Behavioural Analysis
    print("\n[Step 4/5] Running Behavioural Analysis (YOLO Tracking, Face, Gaze, Hands)...")
    try:
        beh_results = behaviour_runner.run(str(video_path))
        beh_params = beh_results["behavioural_parameters"]
        print(f"  ✓ Behaviour complete: {len(beh_params)} behavioural metrics extracted.")
        print(f"  ✓ Activity: {beh_params.get('activity_level', 'LOW')} | State: {beh_params.get('current_state', 'UNKNOWN')}")
        print(f"  ✓ ADHD Indicator: {beh_params.get('adhd_label')} (Score: {beh_params.get('adhd_score')})")
        print(f"  ✓ Autism Indicator: {beh_params.get('autism_label')} (Score: {beh_params.get('autism_score')})")
    except Exception as e:
        print(f"  ✗ Behavioural analysis error: {e}")
        beh_results = {
            "summary": {},
            "behavioural_parameters": {},
            "timeline": {},
            "events": [],
            "graphs": {}
        }

    # 5. Feature Fusion & Final Screening Evaluation
    print("\n[Step 5/5] Combining All Features & Running Multimodal Screening Evaluation...")
    fusion_results = fusion_engine.fuse(
        behavioural_data=beh_results,
        gait_data=gait_results,
        audio_data=audio_results
    )

    counts = fusion_results["feature_counts"]
    screening = fusion_results["screening_result"]
    probs = screening["probabilities"]

    print(f"  ✓ Total Combined Parameters: {counts['total']}")
    print(f"    - Behavioural Features: {counts['behavioural']}")
    print(f"    - Gait Features       : {counts['gait']}")
    print(f"    - Audio Features      : {counts['audio']}")

    # 6. Generate Comprehensive Reports
    reports = report_builder.generate(
        video_path=str(video_path),
        behavioural_data=beh_results,
        gait_data=gait_results,
        audio_data=audio_results,
        fusion_data=fusion_results
    )

    elapsed = time.time() - start_time

    # Print Final Summary Banner
    print("\n" + "=" * 75)
    print("FINAL EVALUATION RESULT (Model Prediction / Experimental Screening Result)")
    print("=" * 75)
    print(f"Predicted Class : {screening['predicted_class']}")
    print(f"Confidence      : {screening['confidence_pct']:.2f}%")
    print(f"Probabilities   : ADHD   : {probs.get('ADHD', 0.0):.2f}%")
    print(f"                  ASD    : {probs.get('ASD', 0.0):.2f}%")
    print(f"                  NORMAL : {probs.get('Normal', 0.0):.2f}%")
    print("-" * 75)
    print(f"Execution Time  : {elapsed:.2f} seconds")
    print(f"HTML Report     : {reports['html']}")
    print(f"JSON Report     : {reports['json']}")
    print(f"TXT Report      : {reports['txt']}")
    print(f"Combined Feats  : {fusion_results['combined_csv']}")
    print("=" * 75)
    print("DISCLAIMER: Research only. Not a medical diagnosis.")
    print("=" * 75)


if __name__ == "__main__":
    main()
