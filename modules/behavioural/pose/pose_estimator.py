import cv2
import mediapipe as mp


class PoseEstimator:

    def __init__(self):
        self.pose = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            try:
                self.mp_pose = mp.solutions.pose
                self.pose = self.mp_pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    enable_segmentation=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            except Exception:
                self.pose = None

    def estimate(self, frame):
        if self.pose is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)
        return results