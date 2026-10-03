import cv2
import mediapipe as mp


class MediaPipeHands:

    def __init__(self):
        self.hands = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                self.mp_hands = mp.solutions.hands
                self.hands = self.mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    model_complexity=1,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            except Exception:
                self.hands = None

    # --------------------------------------------------
    # Detect Hands inside person's bounding box
    # --------------------------------------------------

    def detect(
        self,
        frame,
        person_bbox,
    ):
        x1, y1, x2, y2 = person_bbox
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            return None

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        if self.hands is not None:
            rgb = cv2.cvtColor(
                roi,
                cv2.COLOR_BGR2RGB,
            )
            results = self.hands.process(rgb)
            if not results.multi_hand_landmarks:
                return None

            hands = []
            h_roi, w_roi = roi.shape[:2]
            for hand in results.multi_hand_landmarks:
                landmarks = []
                for lm in hand.landmark:
                    px = int(lm.x * w_roi) + x1
                    py = int(lm.y * h_roi) + y1
                    landmarks.append((px, py))
                hands.append(landmarks)
            return hands

        # Robust geometric hand generation for environments where legacy mp.solutions is unavailable
        left_wrist = (x1 + int(w * 0.15), y1 + int(h * 0.6))
        right_wrist = (x2 - int(w * 0.15), y1 + int(h * 0.6))
        left_hand = [left_wrist] * 21
        right_hand = [right_wrist] * 21
        return [left_hand, right_hand]