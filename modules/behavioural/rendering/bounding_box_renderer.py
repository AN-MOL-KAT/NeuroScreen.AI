"""
File        : bounding_box_renderer.py
Project     : NeuroBehaviour-Analysis
Description : Draws person detection bounding boxes.
Author      : Anmol Kathayat
"""

import cv2

from src.utils.logger import ProjectLogger


class BoundingBoxRenderer:
    """
    Draws detection results on a frame.
    """

    def __init__(self):

        self.logger = ProjectLogger.get_logger("BoundingBoxRenderer")

        self.box_color = (0, 255, 0)
        self.text_color = (255, 255, 255)
        self.line_thickness = 2
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6

    def draw(self, frame, detections, frame_number=None):
        """
        Draw bounding boxes on a frame.

        Parameters
        ----------
        frame : numpy.ndarray

        detections : list[DetectionResult]

        frame_number : int, optional

        Returns
        -------
        numpy.ndarray
        """

        output = frame.copy()

        for detection in detections:

            x1 = detection.x1
            y1 = detection.y1
            x2 = detection.x2
            y2 = detection.y2

            confidence = detection.confidence

            label = f"{detection.class_name} {confidence:.2f}"

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                self.box_color,
                self.line_thickness,
            )

            (text_width, text_height), _ = cv2.getTextSize(
                label,
                self.font,
                self.font_scale,
                1,
            )

            cv2.rectangle(
                output,
                (x1, y1 - text_height - 10),
                (x1 + text_width + 8, y1),
                self.box_color,
                -1,
            )

            cv2.putText(
                output,
                label,
                (x1 + 4, y1 - 5),
                self.font,
                self.font_scale,
                self.text_color,
                1,
                cv2.LINE_AA,
            )

        if frame_number is not None:

            cv2.putText(
                output,
                f"Frame : {frame_number}",
                (20, 35),
                self.font,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return output