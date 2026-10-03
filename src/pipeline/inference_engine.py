"""End-to-End Gait Diagnostic Inference Pipeline."""
import os
from dataclasses import asdict
from typing import Dict, Any, Optional, Union
import numpy as np
import torch
from ..config import DEFAULT_FPS, THRESHOLDS, CLASSES
from ..pose.pose_tracker import VideoPoseTracker
from ..biomechanics.gait_engine import GaitBiomechanicsEngine, BiomechanicalMetrics
from ..models.fusion_classifier import MultimodalFusionClassifier, RuleBasedBiomechanicalPrior


class GaitInferenceEngine:
    """Orchestrates Video Ingestion -> Pose Extraction -> Kinematics -> DL Fusion -> Diagnostic Report."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        pose_backend: str = "yolov8",
        device: str = "cpu"
    ):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.pose_tracker = VideoPoseTracker(backend=pose_backend, device=device)
        self.biomechanics_engine = GaitBiomechanicsEngine()
        self.model = MultimodalFusionClassifier().to(self.device)
        self.model.eval()
        if weights_path is not None and (torch.cuda.is_available() or os.path.exists(weights_path)):
            try:
                self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
                print(f"[InferenceEngine] Loaded model checkpoint from: {weights_path}")
            except Exception as e:
                print(f"[InferenceEngine Warning] Checkpoint load failed: {e}. Using initialized model + Prior.")

    def run_on_skeleton_sequence(
        self,
        kpts_seq: np.ndarray,
        fps: float = DEFAULT_FPS
    ) -> Dict[str, Any]:
        """Runs inference directly on a pre-extracted (T, 17, 3) skeleton sequence."""
        T = kpts_seq.shape[0]
        if T < 10:
            raise ValueError(f"Skeleton sequence too short (T={T}). Need at least 15 frames.")
        # 1. Extract Clinical Biomechanical Features
        self.biomechanics_engine.fps = fps
        metrics, feat_30d = self.biomechanics_engine.extract_features(kpts_seq)
        metrics_dict = asdict(metrics)
        # 2. Compute Rule-Based Prior Risk Distribution
        prior_probs = RuleBasedBiomechanicalPrior.evaluate(metrics_dict)
        # 3. Prepare Tensors for Deep ST-GCN Network
        # Shape expected by STGCN: (Batch=1, Channels=3, Frames=T, Joints=17)
        norm_seq = VideoPoseTracker.normalize_skeleton_sequence(kpts_seq)
        # Pad or interpolate if needed, or process full sequence
        skeleton_tensor = torch.from_numpy(norm_seq).float()
        # Permute (T, 17, 3) -> (3, T, 17) -> (1, 3, T, 17)
        skeleton_tensor = skeleton_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        kinematic_tensor = torch.from_numpy(feat_30d).float().unsqueeze(0).to(self.device)
        # 4. Forward Pass through Multimodal Fusion Classifier
        prediction_result = self.model.predict_probabilities(
            skeleton_seq=skeleton_tensor,
            kinematic_vec=kinematic_tensor,
            prior_probs=prior_probs,
            fusion_weight=0.65
        )
        # 5. Generate Clinical Biomarker Interpretation Summary
        biomarker_status = self._assess_biomarker_flags(metrics_dict)
        report = {
            "diagnosis": prediction_result["predicted_class_name"],
            "diagnosis_id": prediction_result["predicted_class_id"],
            "confidence_pct": round(prediction_result["confidence"] * 100.0, 2),
            "probabilities": {
                k: round(v * 100.0, 2) for k, v in prediction_result["probabilities"].items()
            },
            "metrics": metrics_dict,
            "biomarker_flags": biomarker_status,
            "motion_embedding": prediction_result["motion_embedding"],
            "total_frames_analyzed": T,
            "fps": fps,
            "kpts_seq": kpts_seq,
        }
        return report
    def run_on_video(self, video_path: str, max_frames: Optional[int] = None) -> Dict[str, Any]:
        """Processes video file end-to-end and outputs diagnostic report."""
        kpts_seq, metadata = self.pose_tracker.process_video(video_path, max_frames=max_frames)
        if len(kpts_seq) < 15:
            raise ValueError(f"Insufficient human pose tracking in video ({len(kpts_seq)} frames detected).")
        report = self.run_on_skeleton_sequence(kpts_seq, fps=metadata["fps"])
        report["video_metadata"] = metadata
        return report
    def _assess_biomarker_flags(metrics: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
        """Evaluates each clinical biomarker against reference thresholds."""
        flags = {}
        # Toe-walking
        toe_val = metrics.get("toe_strike_ratio", 0.0)
        flags["toe_walking"] = {
            "name": "Toe-Walking (Equinus Gait)",
            "value": f"{toe_val * 100:.1f}%",
            "threshold": f"< {THRESHOLDS['toe_strike_ratio_high'] * 100:.0f}%",
            "status": "Abnormal (ASD Risk)" if toe_val > THRESHOLDS["toe_strike_ratio_high"] else "Normal",
            "condition": "ASD"
        }
        # Stride Time CV
        stride_cv = metrics.get("stride_time_cv_pct", 3.0)
        flags["stride_variability"] = {
            "name": "Stride Time Variability (CV)",
            "value": f"{stride_cv:.1f}%",
            "threshold": f"< {THRESHOLDS['stride_time_cv_pct']:.1f}%",
            "status": "High Variability (ADHD Risk)" if stride_cv > THRESHOLDS["stride_time_cv_pct"] else "Normal",
            "condition": "ADHD"
        }
        # Motor Overflow / Jerk
        jerk_val = metrics.get("upper_body_jerk_mean", 2.0)
        flags["motor_overflow"] = {
            "name": "Upper-Body Motor Overflow (Jerk)",
            "value": f"{jerk_val:.2f}",
            "threshold": f"< {THRESHOLDS['upper_body_jerk_high']:.1f}",
            "status": "Excessive Involuntary Jitter" if jerk_val > THRESHOLDS["upper_body_jerk_high"] else "Normal",
            "condition": "ADHD"
        }
        # Knee Range of Motion
        knee_rom = metrics.get("knee_rom_mean_deg", 55.0)
        flags["knee_stiffness"] = {
            "name": "Knee Range of Motion",
            "value": f"{knee_rom:.1f}°",
            "threshold": f"> {THRESHOLDS['knee_rom_stiffness_deg']:.1f}°",
            "status": "Joint Stiffness (ASD Risk)" if knee_rom < THRESHOLDS["knee_rom_stiffness_deg"] else "Normal",
            "condition": "ASD"
        }
        # Arm Swing Asymmetry
        arm_asym = metrics.get("arm_swing_asymmetry_pct", 5.0)
        flags["arm_asymmetry"] = {
            "name": "Arm Swing Asymmetry",
            "value": f"{arm_asym:.1f}%",
            "threshold": f"< {THRESHOLDS['arm_swing_asymmetry_pct']:.0f}%",
            "status": "Asymmetrical Posture" if arm_asym > THRESHOLDS["arm_swing_asymmetry_pct"] else "Normal",
            "condition": "ASD"
        }
        # Path Tortuosity
        tort_val = metrics.get("path_tortuosity", 1.0)
        flags["path_tortuosity"] = {
            "name": "Path Tortuosity / Weaving",
            "value": f"{tort_val:.2f}",
            "threshold": f"< {THRESHOLDS['path_tortuosity_high']:.2f}",
            "status": "Erratic Path" if tort_val > THRESHOLDS["path_tortuosity_high"] else "Normal",
            "condition": "ADHD"
        }
        return flags