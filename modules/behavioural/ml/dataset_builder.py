import csv
from pathlib import Path


class DatasetBuilder:

    def __init__(self, output_file):

        self.output_file = Path(output_file)

        self.header = [

            # ------------------------
            # Identity
            # ------------------------

            "track_id",

            # ------------------------
            # Motion
            # ------------------------

            "distance",
            "average_speed",
            "current_speed",
            "acceleration",
            "direction_changes",
            "idle_duration",

            # ------------------------
            # Activity
            # ------------------------

            "standing_frames",
            "walking_frames",
            "running_frames",
            "sitting_frames",
            "activity",
            "current_state",

            # ------------------------
            # Wandering
            # ------------------------

            "wandering",

            # ------------------------
            # Fall
            # ------------------------

            "fall",
            "recovered",
            "lying_duration",

            # ------------------------
            # ADHD
            # ------------------------

            "adhd_score",
            "adhd_label",

            # ------------------------
            # Autism
            # ------------------------

            "autism_score",
            "autism_label",

            # ------------------------
            # Face Behaviour
            # ------------------------

            "face_detected",
            "face_visibility",

            # ------------------------
            # Head Behaviour
            # ------------------------

            "head_orientation",

            "looking_left_frames",
            "looking_right_frames",
            "looking_up_frames",
            "looking_down_frames",
            "looking_forward_frames",

            "looking_away_frames",
            "looking_away_duration",

            # ------------------------
            # Eye Behaviour
            # ------------------------

            "eye_aspect_ratio",

            "blink_count",

            "blink_rate",

            "eyes_closed",

            "eyes_closed_duration",

            # ------------------------
            # Hand Behaviour
            # ------------------------

            "hand_visible",

            "hand_visibility_percent",

            "hand_count",

            "hand_motion",

            "restless_hand_frames",

            "repetitive_hand_movements",

            "hand_flapping_frames",

            "face_touch_count",

            # ------------------------
            # Future
            # ------------------------

            "attention_score",

            "gaze_direction",
        ]

        if not self.output_file.exists():

            with open(

                self.output_file,

                "w",

                newline="",

            ) as f:

                writer = csv.writer(f)

                writer.writerow(self.header)

    def save(self, person):

        row = [

            # ------------------------
            # Identity
            # ------------------------

            person.track_id,

            # ------------------------
            # Motion
            # ------------------------

            round(person.total_distance, 2),

            round(person.average_speed, 2),

            round(person.current_speed, 2),

            round(person.acceleration, 2),

            person.direction_changes,

            round(person.idle_duration, 2),

            # ------------------------
            # Activity
            # ------------------------

            person.standing_frames,

            person.walking_frames,

            person.running_frames,

            person.sitting_frames,

            person.activity,

            person.current_state,

            # ------------------------
            # Wandering
            # ------------------------

            int(person.is_wandering),

            # ------------------------
            # Fall
            # ------------------------

            int(person.is_fallen),

            int(person.recovered),

            round(person.lying_duration, 2),

            # ------------------------
            # ADHD
            # ------------------------

            round(person.adhd_score, 2),

            person.adhd_label,

            # ------------------------
            # Autism
            # ------------------------

            round(person.autism_score, 2),

            person.autism_label,

            # ------------------------
            # Face Behaviour
            # ------------------------

            int(person.face_detected),

            round(person.face_visibility, 2),

            # ------------------------
            # Head Behaviour
            # ------------------------

            person.head_orientation,

            person.looking_left_frames,

            person.looking_right_frames,

            person.looking_up_frames,

            person.looking_down_frames,

            person.looking_forward_frames,

            person.looking_away_frames,

            round(person.looking_away_duration, 2),

            # ------------------------
            # Eye Behaviour
            # ------------------------

            round(person.eye_aspect_ratio, 4),

            person.blink_count,

            round(person.blink_rate, 2),

            int(person.eyes_closed),

            round(person.eyes_closed_duration, 2),


            # ------------------------
            # Hand Behaviour
            # ------------------------

            int(person.hand_visible),

            round(person.hand_visibility_percent, 2),

            person.hand_count,

            round(person.hand_motion, 2),

            person.restless_hand_frames,

            person.repetitive_hand_movements,

            person.hand_flapping_frames,

            person.face_touch_count,

            # ------------------------
            # Future
            # ------------------------

            round(person.attention_score, 2),

            person.gaze_direction,

        ]

        with open(

            self.output_file,

            "a",

            newline="",

        ) as f:

            writer = csv.writer(f)

            writer.writerow(row)