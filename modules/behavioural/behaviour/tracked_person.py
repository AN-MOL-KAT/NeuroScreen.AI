from dataclasses import dataclass, field
from typing import List, Tuple
import math


@dataclass
class TrackedPerson:

    # ===================================================
    # IDENTITY
    # ===================================================

    track_id: int

    # ===================================================
    # POSITION HISTORY
    # ===================================================

    positions: List[Tuple[int, int]] = field(default_factory=list)

    center: Tuple[int, int] | None = None

    trail_length: int = 30

    # ===================================================
    # BOUNDING BOX
    # ===================================================

    bbox: Tuple[int, int, int, int] | None = None

    width: int = 0
    height: int = 0

    aspect_ratio: float = 0.0

    # ===================================================
    # MOTION ANALYSIS
    # ===================================================

    total_distance: float = 0.0

    average_speed: float = 0.0

    current_speed: float = 0.0

    previous_speed: float = 0.0

    acceleration: float = 0.0

    last_frame_distance: float = 0.0

    # ===================================================
    # DIRECTION ANALYSIS
    # ===================================================

    previous_direction: float | None = None

    current_direction: float | None = None

    direction_changes: int = 0

    # ===================================================
    # IDLE ANALYSIS
    # ===================================================

    stationary_frames: int = 0

    idle_frames: int = 0

    idle_duration: float = 0.0

    # ===================================================
    # ACTIVITY
    # ===================================================

    activity: str = "LOW"

    current_state: str = "UNKNOWN"

    standing_frames: int = 0

    walking_frames: int = 0

    running_frames: int = 0

    sitting_frames: int = 0

    # ===================================================
    # WANDERING
    # ===================================================

    is_wandering: bool = False

    wandering_frames: int = 0

    # ===================================================
    # FALL DETECTION
    # ===================================================

    is_fallen: bool = False

    recovered: bool = False

    fall_frame: int | None = None

    recovery_frame: int | None = None

    lying_frames: int = 0

    lying_duration: float = 0.0

    # ===================================================
    # ADHD
    # ===================================================

    adhd_score: float = 0.0

    adhd_label: str = "LOW"

    # ===================================================
    # AUTISM
    # ===================================================

    autism_score: float = 0.0

    autism_label: str = "LOW"

    # ===================================================
    # FACE ANALYSIS
    # ===================================================

    face_detected: bool = False

    face_visible_frames: int = 0

    face_visibility: float = 0.0

    # ===================================================
    # EYE ANALYSIS
    # ===================================================

    eye_aspect_ratio: float = 0.0

    blink_count: int = 0

    blink_rate: float = 0.0

    eyes_closed: bool = False

    closed_eye_frames: int = 0

    eyes_closed_duration: float = 0.0

    # ===================================================
    # HEAD POSE
    # ===================================================

    head_orientation: str = "FORWARD"

    looking_left_frames: int = 0

    looking_right_frames: int = 0

    looking_up_frames: int = 0

    looking_down_frames: int = 0

    looking_forward_frames: int = 0

    looking_away_frames: int = 0

    looking_away_duration: float = 0.0

    # ===================================================
    # GAZE
    # ===================================================

    gaze_direction: str = "FORWARD"

    attention_score: float = 100.0

    # ===================================================
    # FACE STABILITY
    # ===================================================

    face_lost_frames: int = 0

    face_reacquired_frames: int = 0

    # ===================================================
    # STATISTICS
    # ===================================================

    total_frames: int = 0

    # ===================================================
    # HAND BEHAVIOUR
    # ===================================================

    hand_visible: bool = False

    hand_visible_frames: int = 0

    hand_visibility_percent: float = 0.0

    hand_count: int = 0

    hand_motion: float = 0.0

    restless_hand_frames: int = 0

    repetitive_hand_movements: int = 0

    hand_flapping_frames: int = 0

    face_touch_count: int = 0

    face_center: tuple | None = None

    previous_hand_positions: list = field(default_factory=list)

    # ===================================================
    # UTILITY
    # ===================================================

    def calculate_direction(
        self,
        previous,
        current,
    ):

        dx = current[0] - previous[0]

        dy = current[1] - previous[1]

        return math.degrees(
            math.atan2(dy, dx)
        )