import cv2
from pathlib import Path

from src.utils.logger import ProjectLogger


class ImageWriter:

    def __init__(self):

        self.logger = ProjectLogger.get_logger("ImageWriter")

    def save(self, image, output_path):
        """
        Save an image.

        Parameters
        ----------
        image : numpy.ndarray

        output_path : pathlib.Path
        """

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        success = cv2.imwrite(
            str(output_path),
            image,
        )

        if success:
            self.logger.info(
                f"Saved: {output_path.name}"
            )
        else:
            self.logger.error(
                f"Failed to save: {output_path.name}"
            )