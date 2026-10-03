from src.behaviour.tracked_person import TrackedPerson
from src.behaviour.motion_analyzer import MotionAnalyzer
from src.behaviour.activity_analyzer import ActivityAnalyzer
from src.behaviour.fall_detector import FallDetector


class BehaviourAnalyzer:

    def __init__(self):

        self.people = {}

        self.motion = MotionAnalyzer()
        self.activity = ActivityAnalyzer()
        self.fall = FallDetector()

    def update(self, track_id, center, bbox, fps=30):

        # -----------------------------------------
        # Create New Person
        # -----------------------------------------

        if track_id not in self.people:

            person = TrackedPerson(track_id)

            person.positions.append(center)

            person.center = center

            person.bbox = bbox

            x1, y1, x2, y2 = bbox

            person.width = x2 - x1
            person.height = y2 - y1

            if person.height > 0:

                person.aspect_ratio = (
                    person.width /
                    person.height
                )

            person.total_frames = 1

            self.people[track_id] = person

            return person

        # -----------------------------------------
        # Existing Person
        # -----------------------------------------

        person = self.people[track_id]

        # Motion Analysis

        person = self.motion.update(
            person,
            center,
            bbox,
            fps,
        )

        # Activity Analysis

        person = self.activity.update(
            person,
            fps,
        )

        # Fall Detection

        person = self.fall.update(
            person,
            fps,
        )

        return person

    def get_summary(self):

        return self.people