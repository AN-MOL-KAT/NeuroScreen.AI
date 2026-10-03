"""Synthetic Gait Generator for simulating biomechanical kinematic patterns of ASD, ADHD, and TD."""
from typing import Tuple, Optional
import os
import numpy as np
import cv2
from ..config import DEFAULT_FPS, SKELETON_CONNECTIONS, DATA_DIR


class SyntheticGaitGenerator:
    """Generates synthetic 17-joint skeleton trajectories and video clips.

    Accurately models:
    - Typically Developing (TD): Symmetrical gait, heel-strikes, low stride CV, smooth arm swing.
    - Autism Spectrum Disorder (ASD): Equinus toe-walking, stiff knee ROM, elevated arm posturing.
    - ADHD: High stride-time variability, motor overflow jerk in wrists/head, path weaving.
    """

    def __init__(self, fps: float = DEFAULT_FPS):
        self.fps = fps

    def generate_sequence(
        self,
        gait_type: str = "TD",  # 'TD', 'ASD', 'ADHD'
        num_frames: int = 120,
        noise_std: float = 0.01
    ) -> np.ndarray:
        """Generates (num_frames, 17, 3) skeleton coordinate trajectory."""
        gait_type = gait_type.upper()
        t = np.linspace(0, num_frames / self.fps, num_frames)
        torso_height = 0.5
        leg_length = 0.6
        arm_length = 0.45
        freq = 1.0
        if gait_type == "ASD":
            freq = 0.85
        elif gait_type == "ADHD":
            freq_mod = 1.1 + 0.3 * np.sin(2 * np.pi * 0.2 * t)
            phase = 2 * np.pi * np.cumsum(freq_mod) / self.fps
        else:
            phase = 2 * np.pi * freq * t
        if gait_type != "ADHD":
            phase = 2 * np.pi * freq * t

        kpts = np.zeros((num_frames, 17, 3), dtype=np.float32)
        for i in range(num_frames):
            p = phase[i]
            forward_x = 0.4 * t[i]
            if gait_type == "ADHD":
                forward_x += 0.05 * np.sin(3.5 * p)
                forward_y_sway = 0.08 * np.sin(1.2 * p)
            elif gait_type == "ASD":
                forward_y_sway = 0.02 * np.sin(p)
            else:
                forward_y_sway = 0.01 * np.sin(p)

            hip_y = 0.6 + 0.02 * np.sin(2 * p) + forward_y_sway
            hip_width = 0.12
            kpts[i, 11] = [forward_x - hip_width / 2, hip_y, 1.0]
            kpts[i, 12] = [forward_x + hip_width / 2, hip_y, 1.0]

            shoulder_y = hip_y - torso_height
            shoulder_width = 0.16
            kpts[i, 5] = [forward_x - shoulder_width / 2, shoulder_y, 1.0]
            kpts[i, 6] = [forward_x + shoulder_width / 2, shoulder_y, 1.0]

            head_y = shoulder_y - 0.15
            head_jitter = (np.random.randn() * 0.03) if gait_type == "ADHD" else 0.0
            kpts[i, 0] = [forward_x + head_jitter, head_y, 1.0]
            kpts[i, 1] = [forward_x - 0.03, head_y - 0.02, 1.0]
            kpts[i, 2] = [forward_x + 0.03, head_y - 0.02, 1.0]
            kpts[i, 3] = [forward_x - 0.06, head_y, 1.0]
            kpts[i, 4] = [forward_x + 0.06, head_y, 1.0]

            left_leg_phase = p
            right_leg_phase = p + np.pi

            if gait_type == "ASD":
                knee_flex_l = 0.25 * np.sin(left_leg_phase)
                knee_flex_r = 0.25 * np.sin(right_leg_phase)
                ankle_offset_l = 0.08 * np.sin(left_leg_phase) - 0.05
                ankle_offset_r = 0.08 * np.sin(right_leg_phase) - 0.05
            elif gait_type == "ADHD":
                jitter_step = np.random.randn() * 0.04
                knee_flex_l = (0.5 + jitter_step) * np.sin(left_leg_phase)
                knee_flex_r = (0.5 - jitter_step) * np.sin(right_leg_phase)
                ankle_offset_l = 0.15 * np.sin(left_leg_phase)
                ankle_offset_r = 0.15 * np.sin(right_leg_phase)
            else:
                knee_flex_l = 0.45 * np.sin(left_leg_phase)
                knee_flex_r = 0.45 * np.sin(right_leg_phase)
                ankle_offset_l = 0.12 * np.sin(left_leg_phase)
                ankle_offset_r = 0.12 * np.sin(right_leg_phase)

            kpts[i, 13] = [kpts[i, 11, 0] + 0.1 * knee_flex_l, hip_y + leg_length / 2, 1.0]
            kpts[i, 15] = [kpts[i, 13, 0] + 0.15 * np.sin(left_leg_phase), hip_y + leg_length + ankle_offset_l, 1.0]
            kpts[i, 14] = [kpts[i, 12, 0] + 0.1 * knee_flex_r, hip_y + leg_length / 2, 1.0]
            kpts[i, 16] = [kpts[i, 14, 0] + 0.15 * np.sin(right_leg_phase), hip_y + leg_length + ankle_offset_r, 1.0]

            if gait_type == "ASD":
                kpts[i, 7] = [kpts[i, 5, 0] - 0.08, shoulder_y + 0.15, 1.0]
                kpts[i, 8] = [kpts[i, 6, 0] + 0.08, shoulder_y + 0.15, 1.0]
                kpts[i, 9] = [kpts[i, 7, 0] - 0.05 + 0.03 * np.sin(4 * p), shoulder_y + 0.10, 1.0]
                kpts[i, 10] = [kpts[i, 8, 0] + 0.05 + 0.03 * np.sin(4 * p), shoulder_y + 0.10, 1.0]
            elif gait_type == "ADHD":
                jerk_l = np.random.randn() * 0.06
                jerk_r = np.random.randn() * 0.06
                arm_l_phase = p + np.pi
                arm_r_phase = p
                kpts[i, 7] = [kpts[i, 5, 0] + 0.12 * np.sin(arm_l_phase), shoulder_y + arm_length / 2, 1.0]
                kpts[i, 8] = [kpts[i, 6, 0] + 0.12 * np.sin(arm_r_phase), shoulder_y + arm_length / 2, 1.0]
                kpts[i, 9] = [kpts[i, 7, 0] + 0.15 * np.sin(arm_l_phase) + jerk_l, shoulder_y + arm_length + jerk_l, 1.0]
                kpts[i, 10] = [kpts[i, 8, 0] + 0.15 * np.sin(arm_r_phase) + jerk_r, shoulder_y + arm_length + jerk_r, 1.0]
            else:
                arm_l_phase = p + np.pi
                arm_r_phase = p
                kpts[i, 7] = [kpts[i, 5, 0] + 0.08 * np.sin(arm_l_phase), shoulder_y + arm_length / 2, 1.0]
                kpts[i, 8] = [kpts[i, 6, 0] + 0.08 * np.sin(arm_r_phase), shoulder_y + arm_length / 2, 1.0]
                kpts[i, 9] = [kpts[i, 7, 0] + 0.12 * np.sin(arm_l_phase), shoulder_y + arm_length, 1.0]
                kpts[i, 10] = [kpts[i, 8, 0] + 0.12 * np.sin(arm_r_phase), shoulder_y + arm_length, 1.0]

        noise = np.random.normal(0, noise_std, (num_frames, 17, 2))
        kpts[:, :, :2] += noise
        return kpts

    def render_to_video(
        self,
        kpts_seq: np.ndarray,
        output_path: str,
        width: int = 640,
        height: int = 480
    ) -> str:
        """Renders synthetic skeleton sequence as an MP4 video."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, self.fps, (width, height))
        T = kpts_seq.shape[0]
        min_x, max_x = np.min(kpts_seq[:, :, 0]), np.max(kpts_seq[:, :, 0])
        min_y, max_y = np.min(kpts_seq[:, :, 1]), np.max(kpts_seq[:, :, 1])
        span_x = max(max_x - min_x, 1e-3)
        span_y = max(max_y - min_y, 1e-3)
        for t in range(T):
            frame = np.full((height, width, 3), 24, dtype=np.uint8)
            cv2.line(frame, (0, int(height * 0.85)), (width, int(height * 0.85)), (60, 60, 60), 2)
            pixel_kpts = []
            for j in range(17):
                norm_x = (kpts_seq[t, j, 0] - min_x) / span_x
                norm_y = (kpts_seq[t, j, 1] - min_y) / span_y
                px = int(width * 0.15 + norm_x * (width * 0.70))
                py = int(height * 0.15 + norm_y * (height * 0.65))
                pixel_kpts.append((px, py))
            for u, v in SKELETON_CONNECTIONS:
                pt1, pt2 = pixel_kpts[u], pixel_kpts[v]
                cv2.line(frame, pt1, pt2, (200, 200, 200), 3, cv2.LINE_AA)
            for idx, pt in enumerate(pixel_kpts):
                color = (0, 220, 255) if idx in [15, 16] else (50, 180, 255)
                cv2.circle(frame, pt, 5, color, -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"Synthetic Gait Simulator | Frame: {t+1}/{T}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            writer.write(frame)
        writer.release()
        return output_path
