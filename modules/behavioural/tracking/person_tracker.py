from ultralytics import YOLO

from src.config.config import DetectionConfig
from src.utils.logger import ProjectLogger


class PersonTracker:

    def __init__(self):

        self.logger = ProjectLogger.get_logger("PersonTracker")

        self.model = YOLO(DetectionConfig.MODEL_NAME)

        self.logger.info("ByteTrack initialized successfully.")

    def track(self, frame):

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[DetectionConfig.PERSON_CLASS_ID],
            conf=DetectionConfig.CONFIDENCE_THRESHOLD,
            verbose=False,
        )

        result = results[0]

        if result.boxes is None:
            self.logger.warning("No boxes detected.")
        else:
            ids = (
                result.boxes.id.cpu().tolist()
                if result.boxes.id is not None
                else []
            )

            self.logger.info(
                f"Detected {len(result.boxes)} person(s). Track IDs: {ids}"
            )

        return result