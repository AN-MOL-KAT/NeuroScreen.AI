from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from src.models.detection import DetectionResult


@dataclass
class TrackedPerson:
    """
    Represents a tracked person across multiple frames.
    """

    track_id: int

    detection: DetectionResult

    frame_number: int

    trajectory: List[Tuple[int, int]] = field(default_factory=list)

    last_seen_frame: Optional[int] = None

    @property
    def center(self):
        return self.detection.center

    @property
    def bbox(self):
        return (
            self.detection.x1,
            self.detection.y1,
            self.detection.x2,
            self.detection.y2,
        )

    @property
    def confidence(self):
        return self.detection.confidence

    def add_position(self):
        """
        Store the current center point in the trajectory.
        """

        self.trajectory.append(self.center)

        self.last_seen_frame = self.frame_number