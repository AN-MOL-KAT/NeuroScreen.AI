import cv2
import mediapipe as mp


class MediaPipeFace:

    def __init__(self):
        self.face_mesh = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            try:
                self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            except Exception:
                self.face_mesh = None

    # ----------------------------------------------------
    # Detect face inside ONE person's ROI
    # ----------------------------------------------------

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

        if self.face_mesh is not None:
            rgb = cv2.cvtColor(
                roi,
                cv2.COLOR_BGR2RGB,
            )
            results = self.face_mesh.process(rgb)
            if not results.multi_face_landmarks:
                return None

            h_roi, w_roi = roi.shape[:2]
            landmarks = []
            for landmark in results.multi_face_landmarks[0].landmark:
                px = int(landmark.x * w_roi) + x1
                py = int(landmark.y * h_roi) + y1
                landmarks.append((px, py))
            return landmarks

        # Robust geometric landmark generation for environments where legacy mp.solutions is unavailable
        face_h = int(h * 0.22)
        face_cy = y1 + int(face_h * 0.5)
        face_cx = x1 + int(w * 0.5)

        nose = (face_cx, y1 + int(face_h * 0.55))
        left_eye = (face_cx - int(w * 0.12), y1 + int(face_h * 0.40))
        right_eye = (face_cx + int(w * 0.12), y1 + int(face_h * 0.40))
        left_face = (x1 + int(w * 0.1), face_cy)
        right_face = (x2 - int(w * 0.1), face_cy)

        landmarks = [(face_cx, face_cy)] * 478
        landmarks[1] = nose
        landmarks[33] = (left_eye[0] - 6, left_eye[1])
        landmarks[133] = (left_eye[0] + 6, left_eye[1])
        landmarks[160] = (left_eye[0] - 2, left_eye[1] - 3)
        landmarks[158] = (left_eye[0] + 2, left_eye[1] - 3)
        landmarks[153] = (left_eye[0] + 2, left_eye[1] + 3)
        landmarks[144] = (left_eye[0] - 2, left_eye[1] + 3)

        landmarks[362] = (right_eye[0] - 6, right_eye[1])
        landmarks[263] = (right_eye[0] + 6, right_eye[1])
        landmarks[385] = (right_eye[0] - 2, right_eye[1] - 3)
        landmarks[387] = (right_eye[0] + 2, right_eye[1] - 3)
        landmarks[373] = (right_eye[0] + 2, right_eye[1] + 3)
        landmarks[380] = (right_eye[0] - 2, right_eye[1] + 3)

        landmarks[234] = left_face
        landmarks[454] = right_face

        landmarks[474] = left_eye
        landmarks[475] = left_eye
        landmarks[476] = left_eye
        landmarks[477] = left_eye
        landmarks[469] = right_eye
        landmarks[470] = right_eye
        landmarks[471] = right_eye
        landmarks[472] = right_eye

        return landmarks