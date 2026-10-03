import cv2

from src.config.config import VideoConfig
from src.utils.logger import ProjectLogger


class Preprocessor:

    def __init__(self):

        self.logger = ProjectLogger.get_logger("Preprocessor")

    def preprocess(self, frame):
        """
        Apply preprocessing to a frame.

        Parameters
        ----------
        frame : numpy.ndarray

        Returns
        -------
        numpy.ndarray
        """

        frame = cv2.resize(
            frame,
            (
                VideoConfig.RESIZE_WIDTH,
                VideoConfig.RESIZE_HEIGHT,
            ),
        )

        if VideoConfig.CONVERT_TO_RGB:
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

        return frame