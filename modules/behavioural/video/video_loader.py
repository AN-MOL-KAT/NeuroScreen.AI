"""
File        : video_loader.py
Project     : NeuroBehaviour-Analysis
Description : Video loading and metadata extraction.
Author      : Anmol Kathayat
"""

from pathlib import Path
import cv2

from src.utils.logger import ProjectLogger
from src.video.video_metadata import VideoMetadata


class VideoLoader:
    """
    Loads a video, validates it, and extracts metadata.
    """

    def __init__(self):
        """
        Initialize the VideoLoader.
        """
        self.logger = ProjectLogger.get_logger("VideoLoader")
        self.capture = None
        self.video_name = None
        self.video_path = None

    def load_video(self, video_path):
        """
        Load a video from disk.

        Parameters
        ----------
        video_path : str or Path
            Path to the input video.

        Returns
        -------
        cv2.VideoCapture
            OpenCV VideoCapture object.

        Raises
        ------
        FileNotFoundError
            If the video file does not exist.

        RuntimeError
            If OpenCV fails to open the video.
        """

        path = Path(video_path)

        if not path.exists():
            raise FileNotFoundError(f"Video not found: {path}")

        self.video_name = path.name
        self.video_path = path

        self.logger.info(f"Loading video: {self.video_name}")

        self.capture = cv2.VideoCapture(str(path))

        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open video: {self.video_name}")

        self.logger.info("Video loaded successfully.")

        return self.capture

    def get_metadata(self) -> VideoMetadata:
        """
        Extract metadata from the loaded video.

        Returns
        -------
        VideoMetadata
            Dataclass containing video information.
        """

        if self.capture is None:
            raise RuntimeError("No video has been loaded.")

        fps = self.capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        duration = frame_count / fps if fps > 0 else 0

        fourcc = int(self.capture.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))

        metadata = VideoMetadata(
            filename=self.video_name,
            fps=round(fps, 2),
            frame_count=frame_count,
            duration=round(duration, 2),
            width=width,
            height=height,
            resolution=f"{width}x{height}",
            aspect_ratio=round(width / height, 2) if height else 0,
            codec=codec,
        )

        self.logger.info(
            f"{frame_count} frames | "
            f"{metadata.fps} FPS | "
            f"{width}x{height}"
        )

        return metadata

    def release(self):
        """
        Release video resources.
        """

        if self.capture is not None:
            self.capture.release()
            self.capture = None
            self.logger.info("Video released.")