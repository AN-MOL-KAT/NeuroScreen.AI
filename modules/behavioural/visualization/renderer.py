import cv2

from src.visualization.colors import Colors


class Renderer:

    def draw_person_panel(
        self,
        frame,
        person,
        x1,
        y1,
        y2,
    ):

        # --------------------------------------------------
        # Activity Color
        # --------------------------------------------------

        activity_color = Colors.LOW

        if person.activity == "MEDIUM":
            activity_color = Colors.MEDIUM

        elif person.activity == "HIGH":
            activity_color = Colors.HIGH

        # --------------------------------------------------
        # Panel Size
        # --------------------------------------------------

        panel_width = 280
        panel_height = 470

        py = max(y1 - panel_height - 10, 5)

        cv2.rectangle(
            frame,
            (x1, py),
            (x1 + panel_width, py + panel_height),
            Colors.PANEL,
            -1,
        )

        cv2.rectangle(
            frame,
            (x1, py),
            (x1 + panel_width, py + panel_height),
            activity_color,
            2,
        )

        line = 20

        # --------------------------------------------------
        # ID
        # --------------------------------------------------

        cv2.putText(
            frame,
            f"ID : {person.track_id}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            Colors.WHITE,
            2,
        )

        line += 22

        # --------------------------------------------------
        # Motion
        # --------------------------------------------------

        cv2.putText(
            frame,
            f"Speed : {person.current_speed:.2f}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            Colors.YELLOW,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Accel : {person.acceleration:.2f}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            Colors.CYAN,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Turns : {person.direction_changes}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Idle : {person.idle_duration:.1f}s",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            Colors.WHITE,
            2,
        )

        line += 22

        # --------------------------------------------------
        # Activity
        # --------------------------------------------------

        cv2.putText(
            frame,
            f"Activity : {person.activity}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            activity_color,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"State : {person.current_state}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            Colors.WHITE,
            2,
        )

        line += 18

        if person.is_wandering:

            cv2.putText(
                frame,
                "WANDERING",
                (x1 + 10, py + line),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                Colors.YELLOW,
                2,
            )

        else:

            cv2.putText(
                frame,
                "NORMAL PATH",
                (x1 + 10, py + line),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                Colors.GREEN,
                2,
            )

        line += 24

        # ==================================================
        # FACE ANALYSIS
        # ==================================================

        cv2.putText(
            frame,
            "Face Analysis",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            Colors.CYAN,
            2,
        )

        line += 20

        cv2.putText(
            frame,
            f"Visible : {person.face_visibility:.1f}%",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Head : {person.head_orientation}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Gaze : {person.gaze_direction}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Attention : {person.attention_score:.1f}%",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.GREEN,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Away : {person.looking_away_duration:.1f}s",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 24

        # ==================================================
        # EYE ANALYSIS
        # ==================================================

        cv2.putText(
            frame,
            "Eye Analysis",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            Colors.CYAN,
            2,
        )

        line += 20

        cv2.putText(
            frame,
            f"EAR : {person.eye_aspect_ratio:.2f}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Blinks : {person.blink_count}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Rate : {person.blink_rate:.1f}/min",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Closed : {person.eyes_closed_duration:.1f}s",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 24

        # ==================================================
        # HAND BEHAVIOUR
        # ==================================================

        cv2.putText(
            frame,
            "Hand Behaviour",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            Colors.CYAN,
            2,
        )

        line += 20

        cv2.putText(
            frame,
            f"Hands : {person.hand_count}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Visible : {person.hand_visibility_percent:.1f}%",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Motion : {person.hand_motion:.1f}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Face Touch : {person.face_touch_count}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Flapping : {person.hand_flapping_frames}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        # --------------------------------------------------
        # ADHD
        # --------------------------------------------------

        line += 24

        cv2.putText(
            frame,
            "Neuro Analysis",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            Colors.CYAN,
            2,
        )

        line += 20

        cv2.putText(
            frame,
            f"ADHD : {person.adhd_label} ({person.adhd_score:.1f})",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.YELLOW,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Autism : {person.autism_label} ({person.autism_score:.1f})",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.CYAN,
            2,
        )   

        line += 18

        cv2.putText(
            frame,
            f"Attention : {person.attention_score:.1f}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.GREEN,
            2,
        )

        line += 18

        cv2.putText(
            frame,
            f"Gaze : {person.gaze_direction}",
            (x1 + 10, py + line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            Colors.WHITE,
            2,
        )

        # --------------------------------------------------
        # FALL
        # --------------------------------------------------

        if person.is_fallen:

            cv2.putText(
            frame,
            "FALL DETECTED",
            (x1, max(y1 - 420, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            Colors.RED,
            3,
        )   
        return frame