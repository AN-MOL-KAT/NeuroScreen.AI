from ultralytics import YOLO

from src.config.config import DetectionConfig
from src.models.detection import DetectionResult
from src.utils.logger import ProjectLogger

class PersonDetector:

    def __init__(self):
        self.logger = ProjectLogger.get_logger("PersonDetector")

        self.model = None

        self.load_model()

    def load_model(self):

        self.logger.info(
            f"Loading YOLO model ({DetectionConfig.MODEL_NAME})..."
        )

        self.model = YOLO(DetectionConfig.MODEL_NAME)

        self.logger.info("YOLO model loaded successfully.")

    def detect(self, frame):

        results = self.model.predict(
            source=frame,
            conf=DetectionConfig.CONFIDENCE_THRESHOLD,
            device=DetectionConfig.DEVICE,
            max_det=DetectionConfig.MAX_DETECTIONS,
            verbose=False,
        )

        return self._parse_results(results)

    def _parse_results(self, results):
        """
        Convert YOLO output into DetectionResult objects.
        """

        detections = []

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])

                if class_id != DetectionConfig.PERSON_CLASS_ID:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                detections.append(
                    DetectionResult(
                        class_id=class_id,
                        class_name="person",
                        confidence=float(box.conf[0]),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )

        self.logger.info(
            f"Detected {len(detections)} person(s)."
        )

        return detections