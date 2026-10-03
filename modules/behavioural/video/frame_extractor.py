"""
File        : frame_extractor.py
Project     : NeuroBehaviour-Analysis
Description : Extracts frames from a video and optionally preprocesses them.
Author      : Anmol Kathayat
"""

from pathlib import Path
import cv2

from src.config.paths import FRAMES_DIR
from src.utils.logger import ProjectLogger


class FrameExtractor:
    """
    Extracts frames from a video and optionally preprocesses
    each frame before saving.
    """

    def __init__(self, preprocessor=None):
        """
        Initialize the FrameExtractor.

        Parameters
        ----------
        preprocessor : object, optional
            Preprocessor instance used to preprocess frames.
        """
        self.logger = ProjectLogger.get_logger("FrameExtractor")
        self.preprocessor = preprocessor

    def _clear_frames_directory(self):
        """
        Delete previously extracted frames.
        """

        FRAMES_DIR.mkdir(parents=True, exist_ok=True)

        deleted = 0

        for file in FRAMES_DIR.iterdir():
            if file.is_file():
                file.unlink()
                deleted += 1

        self.logger.info(f"Deleted {deleted} old frame(s).")

    def extract_frames(self, capture):
        """
        Extract all frames from an opened VideoCapture object.

        Parameters
        ----------
        capture : cv2.VideoCapture
            OpenCV VideoCapture object.

        Returns
        -------
        int
            Total number of extracted frames.
        """

        if capture is None:
            raise ValueError("VideoCapture object is None.")

        # Ensure output directory exists
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)

        # Remove old frames before extraction
        self._clear_frames_directory()

        frame_count = 0

        while True:
            success, frame = capture.read()

            if not success:
                break

            # Apply preprocessing if available
            if self.preprocessor is not None:
                frame = self.preprocessor.preprocess(frame)

            frame_count += 1

            frame_path = FRAMES_DIR / f"frame_{frame_count:06d}.jpg"

            cv2.imwrite(str(frame_path), frame)

        self.logger.info(
            f"{frame_count} frame(s) extracted successfully."
        )

        return frame_count