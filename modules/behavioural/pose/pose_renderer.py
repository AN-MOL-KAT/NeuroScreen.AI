import cv2
import mediapipe as mp


class PoseRenderer:

    def __init__(self):
        self.drawer = None
        self.pose = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "drawing_utils") and hasattr(mp.solutions, "pose"):
            try:
                self.drawer = mp.solutions.drawing_utils
                self.pose = mp.solutions.pose
            except Exception:
                pass

    def draw(self, frame, results):
        if self.drawer is not None and self.pose is not None and results and getattr(results, "pose_landmarks", None):
            self.drawer.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.pose.POSE_CONNECTIONS,
                self.drawer.DrawingSpec(
                    color=(0, 255, 0),
                    thickness=2,
                    circle_radius=2,
                ),
                self.drawer.DrawingSpec(
                    color=(255, 255, 0),
                    thickness=2,
                    circle_radius=2,
                ),
            )
        return frame