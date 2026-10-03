"""
File        : frame_reader.py
Project     : NeuroBehaviour-Analysis
Description : Reads video frames sequentially.
Author      : Anmol Kathayat
"""

import cv2

from src.utils.logger import ProjectLogger


class FrameReader:
    """
    Reads frames sequentially from an OpenCV VideoCapture.
    """

    def __init__(self):
        self.logger = ProjectLogger.get_logger("FrameReader")

    def read_frames(self, capture):
        """
        Generator that yields frames one by one.

        Parameters
        ----------
        capture : cv2.VideoCapture

        Yields
        ------
        tuple
            (frame_number, frame)
        """

        if capture is None:
            raise ValueError("VideoCapture object is None.")

        frame_number = 0

        while True:

            success, frame = capture.read()

            if not success:
                break

            frame_number += 1

            yield frame_number, frame

        self.logger.info(f"Finished reading {frame_number} frame(s).")