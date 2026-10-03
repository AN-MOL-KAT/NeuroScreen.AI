import cv2

from src.visualization.colors import Colors


class Dashboard:

    def draw(
        self,
        frame,
        frame_number,
        total_people,
        high,
        medium,
        low,
        fps,
    ):

        frame_height, frame_width = frame.shape[:2]

        # ---------------------------------
        # Dashboard Size (Smaller)
        # ---------------------------------

        w = 270
        h = 150

        margin = 12

        x = margin
        y = frame_height - h - margin

        # ---------------------------------
        # Background
        # ---------------------------------

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            Colors.PANEL,
            -1,
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            Colors.GREEN,
            2,
        )

        # ---------------------------------
        # Title
        # ---------------------------------

        cv2.putText(
            frame,
            "NeuroBehaviour Analysis",
            (x + 12, y + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            Colors.WHITE,
            2,
        )

        # ---------------------------------
        # Information
        # ---------------------------------

        info = [
            f"Frame : {frame_number}",
            f"Persons : {total_people}",
            f"High Activity : {high}",
            f"Medium Activity : {medium}",
            f"Low Activity : {low}",
            f"FPS : {fps:.2f}",
        ]

        yy = y + 50

        for text in info:

            cv2.putText(
                frame,
                text,
                (x + 12, yy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                Colors.WHITE,
                2,
            )

            yy += 21

        return frame