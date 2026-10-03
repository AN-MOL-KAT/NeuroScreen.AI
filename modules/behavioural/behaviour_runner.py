"""
Behavioural Analysis Runner for Integrated Diagnostic Pipeline
Executes behavioural analysis using VideoPipeline from the NeuroBehaviour-Analysis module.
Extracts all tracking, motion, activity, fall, face, eye, gaze, hand, ADHD, and Autism parameters.
Generates data-driven visualizations directly from the actual extracted timeline and event logs.
"""

import os
import sys
import types
import json
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Set up module alias 'src' to point to this directory so original imports work unmodified
beh_dir = Path(__file__).parent.resolve()
if str(beh_dir) not in sys.path:
    sys.path.insert(0, str(beh_dir))

src_mod = types.ModuleType("src")
src_mod.__path__ = [str(beh_dir)]
sys.modules["src"] = src_mod

from src.core.video_pipeline import VideoPipeline
from src.reports.report_generator import make_json_safe


class BehaviourAnalysisRunner:
    """Reusable Behavioural Analysis Runner wrapping VideoPipeline."""

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir) if output_dir else Path("outputs") / "behavioural"
        self.features_dir = self.output_dir / "features"
        self.graphs_dir = self.output_dir / "graphs"
        self.features_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)

        self.pipeline = VideoPipeline()

    def run(self, video_path: str) -> Dict[str, Any]:
        """Runs the behavioural analysis pipeline on the given video."""
        video_path = str(Path(video_path).resolve())
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Input video not found: {video_path}")

        # Run pipeline
        pipeline_result = self.pipeline.run(video_path)

        # Load generated report JSON from report generator
        json_report_path = Path(pipeline_result["report"]["json"])
        if json_report_path.exists():
            with open(json_report_path, "r", encoding="utf-8") as f:
                report_data = json.load(f)
        else:
            report_data = {"analysis": {"summary": {}, "people": {}, "events": []}}

        analysis_data = report_data.get("analysis", {})
        summary = analysis_data.get("summary", {})
        people = analysis_data.get("people", {})
        events = analysis_data.get("events", [])
        timeline = pipeline_result.get("timeline", {})

        # Primary person analysis (track_id 1 or first tracked person)
        primary_person = None
        if people:
            first_key = list(people.keys())[0]
            primary_person = people[first_key]

        # Extract primary metrics
        behavioural_parameters = self._extract_parameters(summary, primary_person)

        # Generate data-driven graphs from actual extracted timeline
        graph_paths = self._generate_graphs(timeline, primary_person)

        # Save to features dir
        features_json_path = self.features_dir / "behavioural_features.json"
        features_csv_path = self.features_dir / "behavioural_features.csv"

        with open(features_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "summary": summary,
                "primary_person": primary_person,
                "all_people": people,
                "behavioural_parameters": behavioural_parameters,
                "events_count": len(events),
                "graph_paths": {k: str(v) for k, v in graph_paths.items()}
            }, f, indent=2)

        # Flatten scalar parameters for CSV
        pd.DataFrame([behavioural_parameters]).to_csv(features_csv_path, index=False)

        return {
            "summary": summary,
            "primary_person": primary_person,
            "all_people": people,
            "behavioural_parameters": behavioural_parameters,
            "timeline": timeline,
            "events": events,
            "graphs": graph_paths,
            "features_json": str(features_json_path),
            "features_csv": str(features_csv_path),
            "report_paths": pipeline_result.get("report", {})
        }

    def _extract_parameters(self, summary: Dict[str, Any], person: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Collects every single behavioural parameter from the person report and summary."""
        params = {
            "people_detected": summary.get("people_detected", 1),
            "high_activity_count": summary.get("activity", {}).get("high", 0),
            "medium_activity_count": summary.get("activity", {}).get("medium", 0),
            "low_activity_count": summary.get("activity", {}).get("low", 0),
            "falls_detected": summary.get("falls_detected", 0),
            "average_adhd_score": round(summary.get("average_adhd_score", 0.0), 2),
            "average_autism_score": round(summary.get("average_autism_score", 0.0), 2),
            "average_attention_score": round(summary.get("average_attention_score", 100.0), 2),
        }

        if person:
            m = person.get("motion", {})
            act = person.get("activity", {})
            fall = person.get("fall", {})
            adhd = person.get("adhd", {})
            autism = person.get("autism", {})
            face = person.get("face", {})
            eyes = person.get("eyes", {})
            hands = person.get("hands", {})
            attn = person.get("attention", {})

            params.update({
                "person_id": person.get("person_id", 1),
                # Motion
                "total_distance_px": round(float(m.get("distance", 0.0)), 2),
                "average_speed_px_frame": round(float(m.get("average_speed", 0.0)), 2),
                "current_speed_px_frame": round(float(m.get("current_speed", 0.0)), 2),
                "acceleration_px_frame2": round(float(m.get("acceleration", 0.0)), 2),
                "direction_changes": int(m.get("direction_changes", 0)),
                "idle_duration_s": round(float(m.get("idle_duration", 0.0)), 2),
                # Activity
                "activity_level": act.get("activity", "LOW"),
                "current_state": act.get("state", "UNKNOWN"),
                "is_wandering": bool(act.get("wandering", False)),
                "walking_frames": int(act.get("walking_frames", 0)),
                "running_frames": int(act.get("running_frames", 0)),
                "standing_frames": int(act.get("standing_frames", 0)),
                "sitting_frames": int(act.get("sitting_frames", 0)),
                # Fall
                "fall_detected": bool(fall.get("detected", False)),
                "fall_recovered": bool(fall.get("recovered", False)),
                "lying_duration_s": round(float(fall.get("lying_duration", 0.0)), 2),
                # ADHD & Autism Models
                "adhd_score": round(float(adhd.get("score", 0.0)), 2),
                "adhd_label": adhd.get("label", "LOW"),
                "autism_score": round(float(autism.get("score", 0.0)), 2),
                "autism_label": autism.get("label", "LOW"),
                # Face & Head
                "face_detected": bool(face.get("detected", False)),
                "face_visibility_pct": round(float(face.get("visibility", 0.0)), 2),
                "head_orientation": face.get("orientation", "FORWARD"),
                "looking_away_duration_s": round(float(face.get("looking_away_duration", 0.0)), 2),
                # Eyes
                "eye_aspect_ratio": round(float(eyes.get("ear", 0.0)), 4),
                "blink_count": int(eyes.get("blink_count", 0)),
                "blink_rate_per_min": round(float(eyes.get("blink_rate", 0.0)), 2),
                "eyes_closed_duration_s": round(float(eyes.get("closed_duration", 0.0)), 2),
                # Hands
                "hand_visibility_pct": round(float(hands.get("visible_percent", 0.0)), 2),
                "hand_count": int(hands.get("hand_count", 0)),
                "hand_motion_px": round(float(hands.get("motion", 0.0)), 2),
                "face_touch_count": int(hands.get("face_touch", 0)),
                "hand_flapping_frames": int(hands.get("hand_flapping", 0)),
                "repetitive_hand_movements": int(hands.get("repetitive_movements", 0)),
                # Attention
                "attention_score": round(float(attn.get("attention_score", 100.0)), 2),
                "gaze_direction": attn.get("gaze_direction", "FORWARD"),
            })

        return params

    def _generate_graphs(self, timeline: Dict[str, Any], person: Optional[Dict[str, Any]]) -> Dict[str, str]:
        """Generates real data-driven graphs from actual extracted timeline."""
        graph_paths = {}

        # Extract timeline list for primary person
        person_tl = []
        if timeline:
            first_key = list(timeline.keys())[0]
            person_tl = timeline[first_key]

        df_tl = pd.DataFrame(person_tl)

        # Graph 1: Activity & Speed Over Time
        fig, ax = plt.subplots(figsize=(8, 3.8))
        if not df_tl.empty and "time_seconds" in df_tl.columns and "speed" in df_tl.columns:
            t = df_tl["time_seconds"]
            s = df_tl["speed"]
            ax.plot(t, s, color="#3f51b5", linewidth=2.0, label="Movement Speed (px/frame)")
            if "average_speed" in df_tl.columns:
                ax.plot(t, df_tl["average_speed"], color="#ff9800", linestyle="--", label="Average Speed")
            ax.fill_between(t, s, color="#3f51b5", alpha=0.15)
        ax.set_title("Behavioural Activity & Speed Over Time", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Speed (pixels/frame)")
        ax.grid(True, linestyle="--", alpha=0.5)
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(loc="upper right")
        plt.tight_layout()
        speed_path = self.graphs_dir / "activity_over_time.png"
        fig.savefig(speed_path, dpi=150)
        plt.close(fig)
        graph_paths["activity_over_time"] = str(speed_path)

        # Graph 2: Movement Dynamics (Distance, Speed, Acceleration)
        fig, ax = plt.subplots(figsize=(8, 3.8))
        if not df_tl.empty and "time_seconds" in df_tl.columns:
            t = df_tl["time_seconds"]
            if "distance" in df_tl.columns:
                ax.plot(t, df_tl["distance"], color="#4caf50", linewidth=1.8, label="Cumulative Distance (px)")
            if "acceleration" in df_tl.columns:
                ax.plot(t, df_tl["acceleration"], color="#e91e63", linewidth=1.5, linestyle=":", label="Acceleration (px/frame²)")
        ax.set_title("Kinematic Movement Dynamics", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Kinematic Measurement")
        ax.grid(True, linestyle="--", alpha=0.5)
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(loc="upper left")
        plt.tight_layout()
        movement_path = self.graphs_dir / "movement_dynamics.png"
        fig.savefig(movement_path, dpi=150)
        plt.close(fig)
        graph_paths["movement_dynamics"] = str(movement_path)

        # Graph 3: Attention & Gaze Dynamics
        fig, ax = plt.subplots(figsize=(8, 3.8))
        if not df_tl.empty and "time_seconds" in df_tl.columns and "attention" in df_tl.columns:
            t = df_tl["time_seconds"]
            attn = df_tl["attention"]
            ax.plot(t, attn, color="#00bcd4", linewidth=2.0, label="Attention Score (%)")
            ax.axhline(70.0, color="#f44336", linestyle="--", alpha=0.7, label="Attention Threshold (70%)")
            ax.set_ylim(-5, 105)
        ax.set_title("Visual Attention & Gaze Engagement", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Attention Score (%)")
        ax.grid(True, linestyle="--", alpha=0.5)
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(loc="lower right")
        plt.tight_layout()
        attn_path = self.graphs_dir / "gaze_attention.png"
        fig.savefig(attn_path, dpi=150)
        plt.close(fig)
        graph_paths["gaze_attention"] = str(attn_path)

        # Graph 4: Hand Behavior & Motion
        fig, ax = plt.subplots(figsize=(8, 3.8))
        if not df_tl.empty and "time_seconds" in df_tl.columns and "hand_motion" in df_tl.columns:
            t = df_tl["time_seconds"]
            hm = df_tl["hand_motion"]
            ax.plot(t, hm, color="#ff5722", linewidth=1.8, label="Hand Motion (px)")
            ax.axhline(25.0, color="#ff9800", linestyle="--", alpha=0.7, label="Restless Hand (25px)")
            ax.axhline(40.0, color="#f44336", linestyle="--", alpha=0.7, label="Repetitive Motion (40px)")
        ax.set_title("Hand Motion & Restlessness Trajectory", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Hand Displacement (px)")
        ax.grid(True, linestyle="--", alpha=0.5)
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(loc="upper right")
        plt.tight_layout()
        hand_path = self.graphs_dir / "hand_behavior.png"
        fig.savefig(hand_path, dpi=150)
        plt.close(fig)
        graph_paths["hand_behavior"] = str(hand_path)

        return graph_paths
