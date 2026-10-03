import json
from pathlib import Path

import numpy as np


# ============================================================
# JSON SAFE CONVERSION
# ============================================================

def make_json_safe(obj):

    if isinstance(obj, dict):

        return {
            str(k): make_json_safe(v)
            for k, v in obj.items()
        }

    elif isinstance(obj, list):

        return [
            make_json_safe(v)
            for v in obj
        ]

    elif isinstance(obj, tuple):

        return list(obj)

    elif isinstance(obj, np.integer):

        return int(obj)

    elif isinstance(obj, np.floating):

        return float(obj)

    elif isinstance(obj, np.bool_):

        return bool(obj)

    elif isinstance(obj, Path):

        return str(obj)

    return obj


# ============================================================
# REPORT GENERATOR
# ============================================================

class ReportGenerator:

    def __init__(self, output_dir):

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ========================================================
    # MAIN REPORT GENERATION
    # ========================================================

    def generate(
        self,
        people,
        metadata=None,
        timeline=None,
        events=None,
    ):

        txt_path = (
            self.output_dir /
            "behaviour_report.txt"
        )

        json_path = (
            self.output_dir /
            "behaviour_report.json"
        )

        # ----------------------------------------------------
        # Prepare values
        # ----------------------------------------------------

        if timeline is None:
            timeline = {}

        if events is None:
            events = []

        # ====================================================
        # VIDEO INFORMATION
        # ====================================================

        video_info = {

            "filename": self._get_metadata(
                metadata,
                "filename",
                "unknown",
            ),

            "fps": self._get_metadata(
                metadata,
                "fps",
                0,
            ),

            "frame_count": self._get_metadata(
                metadata,
                "frame_count",
                self._get_metadata(
                    metadata,
                    "frames",
                    0,
                ),
            ),

            "width": self._get_metadata(
                metadata,
                "width",
                0,
            ),

            "height": self._get_metadata(
                metadata,
                "height",
                0,
            ),

            "duration_seconds": self._get_metadata(
                metadata,
                "duration",
                0,
            ),
        }

        # ----------------------------------------------------
        # If duration is not available, calculate it
        # ----------------------------------------------------

        if (
            not video_info["duration_seconds"]
            and video_info["fps"]
            and video_info["frame_count"]
        ):

            video_info["duration_seconds"] = (
                video_info["frame_count"]
                / video_info["fps"]
            )

        # ====================================================
        # OVERALL SUMMARY
        # ====================================================

        summary = self._build_summary(people)

        # ====================================================
        # PEOPLE REPORT
        # ====================================================

        people_report = {}

        for track_id, person in people.items():

            people_report[int(track_id)] = {

                # --------------------------------------------
                # Basic information
                # --------------------------------------------

                "person_id": int(track_id),

                "tracking": {

                    "total_frames":
                        getattr(
                            person,
                            "total_frames",
                            0,
                        ),

                    "positions_count":
                        len(
                            getattr(
                                person,
                                "positions",
                                [],
                            )
                        ),

                    "face_detected":
                        getattr(
                            person,
                            "face_detected",
                            False,
                        ),

                },

                # --------------------------------------------
                # Motion
                # --------------------------------------------

                "motion": {

                    "distance":
                        getattr(
                            person,
                            "total_distance",
                            0,
                        ),

                    "average_speed":
                        getattr(
                            person,
                            "average_speed",
                            0,
                        ),

                    "current_speed":
                        getattr(
                            person,
                            "current_speed",
                            0,
                        ),

                    "acceleration":
                        getattr(
                            person,
                            "acceleration",
                            0,
                        ),

                    "direction_changes":
                        getattr(
                            person,
                            "direction_changes",
                            0,
                        ),

                    "idle_duration":
                        getattr(
                            person,
                            "idle_duration",
                            0,
                        ),

                },

                # --------------------------------------------
                # Activity
                # --------------------------------------------

                "activity": {

                    "activity":
                        getattr(
                            person,
                            "activity",
                            "UNKNOWN",
                        ),

                    "state":
                        getattr(
                            person,
                            "current_state",
                            "UNKNOWN",
                        ),

                    "wandering":
                        getattr(
                            person,
                            "is_wandering",
                            False,
                        ),

                    "walking_frames":
                        getattr(
                            person,
                            "walking_frames",
                            0,
                        ),

                    "running_frames":
                        getattr(
                            person,
                            "running_frames",
                            0,
                        ),

                    "standing_frames":
                        getattr(
                            person,
                            "standing_frames",
                            0,
                        ),

                    "sitting_frames":
                        getattr(
                            person,
                            "sitting_frames",
                            0,
                        ),

                },

                # --------------------------------------------
                # Fall
                # --------------------------------------------

                "fall": {

                    "detected":
                        getattr(
                            person,
                            "is_fallen",
                            False,
                        ),

                    "recovered":
                        getattr(
                            person,
                            "recovered",
                            False,
                        ),

                    "lying_duration":
                        getattr(
                            person,
                            "lying_duration",
                            0,
                        ),

                    "fall_frame":
                        getattr(
                            person,
                            "fall_frame",
                            None,
                        ),

                },

                # --------------------------------------------
                # ADHD
                # --------------------------------------------

                "adhd": {

                    "score":
                        getattr(
                            person,
                            "adhd_score",
                            0,
                        ),

                    "label":
                        getattr(
                            person,
                            "adhd_label",
                            "UNKNOWN",
                        ),

                },

                # --------------------------------------------
                # Autism
                # --------------------------------------------

                "autism": {

                    "score":
                        getattr(
                            person,
                            "autism_score",
                            0,
                        ),

                    "label":
                        getattr(
                            person,
                            "autism_label",
                            "UNKNOWN",
                        ),

                },

                # --------------------------------------------
                # Face
                # --------------------------------------------

                "face": {

                    "detected":
                        getattr(
                            person,
                            "face_detected",
                            False,
                        ),

                    "visibility":
                        getattr(
                            person,
                            "face_visibility",
                            0,
                        ),

                    "visible_frames":
                        getattr(
                            person,
                            "face_visible_frames",
                            0,
                        ),

                    "orientation":
                        getattr(
                            person,
                            "head_orientation",
                            "UNKNOWN",
                        ),

                    "looking_away_duration":
                        getattr(
                            person,
                            "looking_away_duration",
                            0,
                        ),

                },

                # --------------------------------------------
                # Eyes
                # --------------------------------------------

                "eyes": {

                    "ear":
                        getattr(
                            person,
                            "eye_aspect_ratio",
                            0,
                        ),

                    "blink_count":
                        getattr(
                            person,
                            "blink_count",
                            0,
                        ),

                    "blink_rate":
                        getattr(
                            person,
                            "blink_rate",
                            0,
                        ),

                    "closed_duration":
                        getattr(
                            person,
                            "eyes_closed_duration",
                            0,
                        ),

                },

                # --------------------------------------------
                # Hands
                # --------------------------------------------

                "hands": {

                    "visible_percent":
                        getattr(
                            person,
                            "hand_visibility_percent",
                            0,
                        ),

                    "hand_count":
                        getattr(
                            person,
                            "hand_count",
                            0,
                        ),

                    "motion":
                        getattr(
                            person,
                            "hand_motion",
                            0,
                        ),

                    "face_touch":
                        getattr(
                            person,
                            "face_touch_count",
                            0,
                        ),

                    "hand_flapping":
                        getattr(
                            person,
                            "hand_flapping_frames",
                            0,
                        ),

                    "repetitive_movements":
                        getattr(
                            person,
                            "repetitive_hand_movements",
                            0,
                        ),

                },

                # --------------------------------------------
                # Attention
                # --------------------------------------------

                "attention": {

                    "attention_score":
                        getattr(
                            person,
                            "attention_score",
                            0,
                        ),

                    "gaze_direction":
                        getattr(
                            person,
                            "gaze_direction",
                            "UNKNOWN",
                        ),

                },

                # --------------------------------------------
                # Timeline
                # --------------------------------------------

                "timeline":
                    timeline.get(
                        int(track_id),
                        [],
                    ),

                # --------------------------------------------
                # Person Events
                # --------------------------------------------

                "events": [

                    event
                    for event in events
                    if event.get("person_id") == int(track_id)

                ],
            }

        # ====================================================
        # FINAL JSON STRUCTURE
        # ====================================================

        report = {

            "project": {

                "name":
                    "NeuroBehaviour-Analysis",

                "description":
                    "Behavioural Analysis using Surveillance Videos",

                "version":
                    "1.0",

            },

            "analysis": {

                "video":
                    video_info,

                "summary":
                    summary,

                "people":
                    people_report,

                "events":
                    events,

            },

        }

        # ====================================================
        # MAKE JSON SAFE
        # ====================================================

        safe_report = make_json_safe(report)

        # ====================================================
        # SAVE JSON
        # ====================================================

        with open(
            json_path,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                safe_report,
                f,
                indent=4,
            )

        # ====================================================
        # SAVE TEXT REPORT
        # ====================================================

        self._generate_text_report(
            txt_path,
            video_info,
            summary,
            people_report,
        )

        return txt_path, json_path

    # ========================================================
    # BUILD SUMMARY
    # ========================================================

    def _build_summary(self, people):

        total_people = len(people)

        high_activity = 0
        medium_activity = 0
        low_activity = 0

        falls_detected = 0

        total_adhd_score = 0
        total_autism_score = 0
        total_attention = 0

        for person in people.values():

            # -----------------------------------------------
            # Activity
            # -----------------------------------------------

            activity = getattr(
                person,
                "activity",
                "LOW",
            )

            if activity == "HIGH":

                high_activity += 1

            elif activity == "MEDIUM":

                medium_activity += 1

            else:

                low_activity += 1

            # -----------------------------------------------
            # Falls
            # -----------------------------------------------

            if getattr(
                person,
                "is_fallen",
                False,
            ):

                falls_detected += 1

            # -----------------------------------------------
            # Scores
            # -----------------------------------------------

            total_adhd_score += getattr(
                person,
                "adhd_score",
                0,
            )

            total_autism_score += getattr(
                person,
                "autism_score",
                0,
            )

            total_attention += getattr(
                person,
                "attention_score",
                0,
            )

        # ====================================================
        # AVERAGES
        # ====================================================

        if total_people > 0:

            average_adhd = (
                total_adhd_score
                / total_people
            )

            average_autism = (
                total_autism_score
                / total_people
            )

            average_attention = (
                total_attention
                / total_people
            )

        else:

            average_adhd = 0
            average_autism = 0
            average_attention = 0

        # ====================================================
        # RETURN SUMMARY
        # ====================================================

        return {

            "people_detected":
                total_people,

            "activity": {

                "high":
                    high_activity,

                "medium":
                    medium_activity,

                "low":
                    low_activity,

            },

            "falls_detected":
                falls_detected,

            "average_adhd_score":
                average_adhd,

            "average_autism_score":
                average_autism,

            "average_attention_score":
                average_attention,

        }

    # ========================================================
    # TEXT REPORT
    # ========================================================

    def _generate_text_report(
        self,
        txt_path,
        video_info,
        summary,
        people_report,
    ):

        with open(
            txt_path,
            "w",
            encoding="utf-8",
        ) as txt:

            txt.write("=" * 80 + "\n")
            txt.write(
                "NeuroBehaviour Analysis Report\n"
            )
            txt.write("=" * 80 + "\n\n")

            # =================================================
            # VIDEO
            # =================================================

            txt.write("VIDEO INFORMATION\n")
            txt.write("-" * 60 + "\n")

            txt.write(
                f"Filename          : "
                f"{video_info['filename']}\n"
            )

            txt.write(
                f"FPS               : "
                f"{video_info['fps']}\n"
            )

            txt.write(
                f"Frames            : "
                f"{video_info['frame_count']}\n"
            )

            txt.write(
                f"Width             : "
                f"{video_info['width']}\n"
            )

            txt.write(
                f"Height            : "
                f"{video_info['height']}\n"
            )

            txt.write(
                f"Duration          : "
                f"{video_info['duration_seconds']:.2f} sec\n\n"
            )

            # =================================================
            # SUMMARY
            # =================================================

            txt.write("OVERALL SUMMARY\n")
            txt.write("-" * 60 + "\n")

            txt.write(
                f"People Detected       : "
                f"{summary['people_detected']}\n"
            )

            txt.write(
                f"High Activity         : "
                f"{summary['activity']['high']}\n"
            )

            txt.write(
                f"Medium Activity       : "
                f"{summary['activity']['medium']}\n"
            )

            txt.write(
                f"Low Activity          : "
                f"{summary['activity']['low']}\n"
            )

            txt.write(
                f"Falls Detected        : "
                f"{summary['falls_detected']}\n"
            )

            txt.write(
                f"Average ADHD Score    : "
                f"{summary['average_adhd_score']:.2f}\n"
            )

            txt.write(
                f"Average Autism Score  : "
                f"{summary['average_autism_score']:.2f}\n"
            )

            txt.write(
                f"Average Attention     : "
                f"{summary['average_attention_score']:.2f}\n\n"
            )

            # =================================================
            # PEOPLE
            # =================================================

            for person_id, person in people_report.items():

                txt.write("=" * 80 + "\n")
                txt.write(
                    f"PERSON ID : {person_id}\n"
                )
                txt.write("=" * 80 + "\n\n")

                # ---------------------------------------------
                # Motion
                # ---------------------------------------------

                txt.write("MOTION ANALYSIS\n")
                txt.write("-" * 60 + "\n")

                motion = person["motion"]

                txt.write(
                    f"Distance Travelled : "
                    f"{motion['distance']:.2f}\n"
                )

                txt.write(
                    f"Average Speed      : "
                    f"{motion['average_speed']:.2f}\n"
                )

                txt.write(
                    f"Current Speed      : "
                    f"{motion['current_speed']:.2f}\n"
                )

                txt.write(
                    f"Acceleration       : "
                    f"{motion['acceleration']:.2f}\n"
                )

                txt.write(
                    f"Direction Changes  : "
                    f"{motion['direction_changes']}\n"
                )

                txt.write(
                    f"Idle Duration      : "
                    f"{motion['idle_duration']:.2f} sec\n\n"
                )

                # ---------------------------------------------
                # Activity
                # ---------------------------------------------

                txt.write("ACTIVITY\n")
                txt.write("-" * 60 + "\n")

                activity = person["activity"]

                txt.write(
                    f"Activity Level : "
                    f"{activity['activity']}\n"
                )

                txt.write(
                    f"Current State  : "
                    f"{activity['state']}\n"
                )

                txt.write(
                    f"Wandering      : "
                    f"{activity['wandering']}\n"
                )

                txt.write(
                    f"Walking Frames : "
                    f"{activity['walking_frames']}\n"
                )

                txt.write(
                    f"Running Frames : "
                    f"{activity['running_frames']}\n"
                )

                txt.write(
                    f"Standing Frames: "
                    f"{activity['standing_frames']}\n"
                )

                txt.write(
                    f"Sitting Frames : "
                    f"{activity['sitting_frames']}\n\n"
                )

                # ---------------------------------------------
                # Fall
                # ---------------------------------------------

                txt.write("FALL ANALYSIS\n")
                txt.write("-" * 60 + "\n")

                fall = person["fall"]

                txt.write(
                    f"Fall Detected : "
                    f"{fall['detected']}\n"
                )

                txt.write(
                    f"Recovered     : "
                    f"{fall['recovered']}\n"
                )

                txt.write(
                    f"Lying Time    : "
                    f"{fall['lying_duration']:.2f} sec\n\n"
                )

                # ---------------------------------------------
                # ADHD
                # ---------------------------------------------

                txt.write("ADHD ANALYSIS\n")
                txt.write("-" * 60 + "\n")

                txt.write(
                    f"Score : "
                    f"{person['adhd']['score']:.2f}\n"
                )

                txt.write(
                    f"Risk  : "
                    f"{person['adhd']['label']}\n\n"
                )

                # ---------------------------------------------
                # Autism
                # ---------------------------------------------

                txt.write("AUTISM ANALYSIS\n")
                txt.write("-" * 60 + "\n")

                txt.write(
                    f"Score : "
                    f"{person['autism']['score']:.2f}\n"
                )

                txt.write(
                    f"Risk  : "
                    f"{person['autism']['label']}\n\n"
                )

                # ---------------------------------------------
                # Face
                # ---------------------------------------------

                txt.write("FACE BEHAVIOUR\n")
                txt.write("-" * 60 + "\n")

                face = person["face"]

                txt.write(
                    f"Face Visible (%) : "
                    f"{face['visibility']:.2f}\n"
                )

                txt.write(
                    f"Head Orientation : "
                    f"{face['orientation']}\n"
                )

                txt.write(
                    f"Looking Away     : "
                    f"{face['looking_away_duration']:.2f} sec\n\n"
                )

                # ---------------------------------------------
                # Eyes
                # ---------------------------------------------

                txt.write("EYE BEHAVIOUR\n")
                txt.write("-" * 60 + "\n")

                eyes = person["eyes"]

                txt.write(
                    f"EAR                  : "
                    f"{eyes['ear']:.3f}\n"
                )

                txt.write(
                    f"Blink Count          : "
                    f"{eyes['blink_count']}\n"
                )

                txt.write(
                    f"Blink Rate           : "
                    f"{eyes['blink_rate']:.2f}/min\n"
                )

                txt.write(
                    f"Eyes Closed Duration : "
                    f"{eyes['closed_duration']:.2f} sec\n\n"
                )

                # ---------------------------------------------
                # Hands
                # ---------------------------------------------

                txt.write("HAND BEHAVIOUR\n")
                txt.write("-" * 60 + "\n")

                hands = person["hands"]

                txt.write(
                    f"Hands Visible (%)     : "
                    f"{hands['visible_percent']:.2f}\n"
                )

                txt.write(
                    f"Hand Count            : "
                    f"{hands['hand_count']}\n"
                )

                txt.write(
                    f"Hand Motion           : "
                    f"{hands['motion']:.2f}\n"
                )

                txt.write(
                    f"Face Touch Count      : "
                    f"{hands['face_touch']}\n"
                )

                txt.write(
                    f"Hand Flapping Frames  : "
                    f"{hands['hand_flapping']}\n"
                )

                txt.write(
                    f"Repetitive Movements  : "
                    f"{hands['repetitive_movements']}\n\n"
                )

                # ---------------------------------------------
                # Attention
                # ---------------------------------------------

                txt.write("ATTENTION\n")
                txt.write("-" * 60 + "\n")

                attention = person["attention"]

                txt.write(
                    f"Attention Score : "
                    f"{attention['attention_score']:.2f}\n"
                )

                txt.write(
                    f"Gaze Direction  : "
                    f"{attention['gaze_direction']}\n\n"
                )

        return txt_path

    # ========================================================
    # METADATA HELPER
    # ========================================================

    @staticmethod
    def _get_metadata(
        metadata,
        attribute,
        default,
    ):

        if metadata is None:
            return default

        if isinstance(metadata, dict):

            return metadata.get(
                attribute,
                default,
            )

        return getattr(
            metadata,
            attribute,
            default,
        )