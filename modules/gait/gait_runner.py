"""
Gait Analysis Runner for Integrated Diagnostic Pipeline
Executes gait analysis using VideoGaitAnalyzer without Streamlit dependency.
Extracts all 15 clinical dataset parameters + all kinematic biomarker parameters.
Generates data-driven visualizations from the actual extracted trajectory and gait cycles.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Optional

from modules.gait.video_gait_analyzer import VideoGaitAnalyzer


class GaitAnalysisRunner:
    """Reusable Gait Analysis Runner wrapping VideoGaitAnalyzer."""

    def __init__(self, subject_height_m: float = 1.70, output_dir: Optional[str] = None):
        self.subject_height_m = subject_height_m
        self.output_dir = Path(output_dir) if output_dir else Path("outputs") / "gait"
        self.features_dir = self.output_dir / "features"
        self.graphs_dir = self.output_dir / "graphs"
        self.features_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)

        dataset_path = Path(__file__).parent / "clinical_gait_dataset.csv"
        if not dataset_path.exists():
            dataset_path = Path("clinical_gait_dataset.csv")

        self.analyzer = VideoGaitAnalyzer(
            subject_height_m=self.subject_height_m,
            auto_train_dataset=str(dataset_path) if dataset_path.exists() else None
        )

    def run(self, video_path: str, annotated_video: bool = False) -> Dict[str, Any]:
        """Runs gait analysis on the given video and returns all extracted parameters."""
        video_path = str(Path(video_path).resolve())
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Gait input video not found: {video_path}")

        annotated_path = None
        if annotated_video:
            annotated_path = str(self.output_dir / "gait_annotated.mp4")

        # 1. Run actual VideoGaitAnalyzer
        raw_metrics = self.analyzer.analyze_video(
            video_path=video_path,
            output_video_path=annotated_path
        )

        # 2. Extract and organize all existing parameters
        clinical_15 = {
            col: raw_metrics.get(col, 0.0) for col in VideoGaitAnalyzer.FEATURE_COLUMNS
        }

        kinematic_biomarkers = {
            "start_point_px": raw_metrics.get("start_point_px", [0, 0]),
            "end_point_px": raw_metrics.get("end_point_px", [0, 0]),
            "start_frame": raw_metrics.get("start_frame", 0),
            "walking_distance_m": raw_metrics.get("walking_distance_m", 0.0),
            "net_displacement_m": raw_metrics.get("net_displacement_m", 0.0),
            "walking_time_s": raw_metrics.get("walking_time_s", 0.0),
            "number_of_steps": raw_metrics.get("number_of_steps", 0),
            "cadence_spm": raw_metrics.get("cadence_spm", 0.0),
            "walking_speed_mps": raw_metrics.get("walking_speed_mps", 0.0),
            "gait_cycle_time_s": raw_metrics.get("gait_cycle_time_s", 0.0),
            "stride_length_m": raw_metrics.get("stride_length_m", 0.0),
            "step_length_m": raw_metrics.get("step_length_m", 0.0),
            "stance_time_s": raw_metrics.get("stance_time_s", 0.0),
            "swing_time_s": raw_metrics.get("swing_time_s", 0.0),
            "toe_strike_ratio": raw_metrics.get("toe_strike_ratio", 0.0),
            "mean_contact_pitch_deg": raw_metrics.get("mean_contact_pitch_deg", 0.0),
            "knee_rom_mean_deg": raw_metrics.get("knee_rom_mean_deg", 0.0),
            "hip_rom_mean_deg": raw_metrics.get("hip_rom_mean_deg", 0.0),
            "arm_carriage_elevation": raw_metrics.get("arm_carriage_elevation", 0.0),
            "arm_swing_asymmetry_pct": raw_metrics.get("arm_swing_asymmetry_pct", 0.0),
            "stride_time_cv_pct": raw_metrics.get("stride_time_cv_pct", 0.0),
            "step_length_cv_pct": raw_metrics.get("step_length_cv_pct", 0.0),
            "velocity_cv_pct": raw_metrics.get("velocity_cv_pct", 0.0),
            "upper_body_jerk_mean": raw_metrics.get("upper_body_jerk_mean", 0.0),
            "path_tortuosity": raw_metrics.get("path_tortuosity", 1.0),
            "postural_sway_velocity": raw_metrics.get("postural_sway_velocity", 0.0),
        }

        time_series = {
            "trajectory_x_m": raw_metrics.get("trajectory_x_m", []),
            "trajectory_y_m": raw_metrics.get("trajectory_y_m", []),
            "cumulative_distances_m": raw_metrics.get("cumulative_distances_m", []),
            "hip_trajectory_px": raw_metrics.get("hip_trajectory_px", []),
            "step_peak_frames": raw_metrics.get("step_peak_frames", []),
        }

        model_prediction = {
            "predicted_class": raw_metrics.get("label", "Normal"),
            "confidence_pct": raw_metrics.get("label_confidence_pct", 0.0),
            "probabilities": raw_metrics.get("probabilities", {
                "Normal": 0.0, "ASD": 0.0, "ADHD": 0.0
            })
        }

        # 3. Generate data-driven graphs from actual extracted data
        graph_paths = self._generate_graphs(raw_metrics, time_series)

        # 4. Save features to JSON and CSV
        combined_features = {**clinical_15, **kinematic_biomarkers}
        features_json_path = self.features_dir / "gait_features.json"
        features_csv_path = self.features_dir / "gait_features.csv"

        with open(features_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "clinical_15_features": clinical_15,
                "kinematic_biomarkers": kinematic_biomarkers,
                "model_prediction": model_prediction,
                "graph_paths": {k: str(v) for k, v in graph_paths.items()}
            }, f, indent=2)

        pd.DataFrame([combined_features]).to_csv(features_csv_path, index=False)

        return {
            "clinical_15_features": clinical_15,
            "kinematic_biomarkers": kinematic_biomarkers,
            "time_series": time_series,
            "model_prediction": model_prediction,
            "graphs": graph_paths,
            "features_json": str(features_json_path),
            "features_csv": str(features_csv_path),
            "annotated_video": annotated_path
        }

    def _generate_graphs(self, metrics: Dict[str, Any], time_series: Dict[str, Any]) -> Dict[str, str]:
        """Generates real data-driven graphs from the extracted gait trajectory and parameters."""
        graph_paths = {}

        traj_x = time_series.get("trajectory_x_m", [])
        traj_y = time_series.get("trajectory_y_m", [])
        cum_dist = time_series.get("cumulative_distances_m", [])

        # Graph 1: 2D Walking Trajectory Path
        fig, ax = plt.subplots(figsize=(7, 5))
        if traj_x and traj_y and len(traj_x) == len(traj_y):
            ax.plot(traj_x, traj_y, color="#00bcd4", linewidth=2.5, label="Traced Gait Path")
            ax.scatter([traj_x[0]], [traj_y[0]], color="#4caf50", s=100, zorder=5, label=f"Start ({traj_x[0]:.2f}, {traj_y[0]:.2f}m)")
            ax.scatter([traj_x[-1]], [traj_y[-1]], color="#f44336", s=100, zorder=5, label=f"End ({traj_x[-1]:.2f}, {traj_y[-1]:.2f}m)")
            ax.plot([traj_x[0], traj_x[-1]], [traj_y[0], traj_y[-1]], color="#ff9800", linestyle="--", linewidth=1.5, label=f"Net Disp: {metrics.get('net_displacement_m', 0.0):.2f}m")
        ax.set_title("Gait 2D Spatial Trajectory (Body Displacement)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Lateral Displacement X (meters)")
        ax.set_ylabel("Forward Displacement Y (meters)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best")
        plt.tight_layout()
        traj_path = self.graphs_dir / "gait_trajectory_2d.png"
        fig.savefig(traj_path, dpi=150)
        plt.close(fig)
        graph_paths["trajectory_2d"] = str(traj_path)

        # Graph 2: Cumulative Walking Distance Progression
        fig, ax = plt.subplots(figsize=(7, 4))
        if cum_dist:
            frames = list(range(len(cum_dist)))
            ax.plot(frames, cum_dist, color="#2196f3", linewidth=2.0)
            ax.fill_between(frames, cum_dist, color="#2196f3", alpha=0.2)
        ax.set_title("Cumulative Walking Distance Progression", fontsize=12, fontweight="bold")
        ax.set_xlabel("Video Frame")
        ax.set_ylabel("Distance (meters)")
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        cum_dist_path = self.graphs_dir / "gait_cumulative_distance.png"
        fig.savefig(cum_dist_path, dpi=150)
        plt.close(fig)
        graph_paths["cumulative_distance"] = str(cum_dist_path)

        # Graph 3: Clinical Biomechanical Biomarkers
        biomarker_names = [
            "Walking Speed\n(m/s)",
            "Cadence\n(steps/min)",
            "Stride Length\n(m)",
            "Knee ROM\n(deg)",
            "Hip ROM\n(deg)",
            "Jerk Mean\n(scale)"
        ]
        biomarker_values = [
            float(metrics.get("walking_speed_mps", 0.0)),
            float(metrics.get("cadence_spm", 0.0)),
            float(metrics.get("stride_length_m", 0.0)),
            float(metrics.get("knee_rom_mean_deg", 0.0)),
            float(metrics.get("hip_rom_mean_deg", 0.0)),
            float(metrics.get("upper_body_jerk_mean", 0.0))
        ]
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(biomarker_names, biomarker_values, color=["#3f51b5", "#009688", "#4caf50", "#ff9800", "#e91e63", "#9c27b0"], width=0.55)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.2f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title("Extracted Gait Kinematic Parameters Overview", fontsize=12, fontweight="bold")
        ax.set_ylabel("Measured Value")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        summary_path = self.graphs_dir / "gait_parameters_summary.png"
        fig.savefig(summary_path, dpi=150)
        plt.close(fig)
        graph_paths["parameters_summary"] = str(summary_path)

        return graph_paths
