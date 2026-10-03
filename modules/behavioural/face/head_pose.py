import math


class HeadPoseEstimator:

    def __init__(self):

        # MediaPipe FaceMesh Landmark Indices

        self.NOSE = 1

        self.LEFT_EYE = 33
        self.RIGHT_EYE = 263

        self.LEFT_FACE = 234
        self.RIGHT_FACE = 454

        self.UP_THRESHOLD = 15
        self.DOWN_THRESHOLD = -15

        self.LEFT_THRESHOLD = -18
        self.RIGHT_THRESHOLD = 18

    # --------------------------------------------------

    def estimate(

        self,

        person,

        landmarks,

        fps,

    ):

        if landmarks is None:

            return

        nose = landmarks[self.NOSE]

        left_eye = landmarks[self.LEFT_EYE]
        right_eye = landmarks[self.RIGHT_EYE]

        left_face = landmarks[self.LEFT_FACE]
        right_face = landmarks[self.RIGHT_FACE]

        # --------------------------------------------------
        # Horizontal Rotation (Yaw)
        # --------------------------------------------------

        face_width = right_face[0] - left_face[0]

        if face_width == 0:

            return

        face_center_x = (

            left_face[0] +

            right_face[0]

        ) / 2

        yaw = (

            (nose[0] - face_center_x)

            /

            face_width

        ) * 100

        # --------------------------------------------------
        # Vertical Rotation (Pitch)
        # --------------------------------------------------

        eye_center_y = (

            left_eye[1] +

            right_eye[1]

        ) / 2

        pitch = nose[1] - eye_center_y

        # --------------------------------------------------
        # Reset
        # --------------------------------------------------

        person.head_orientation = "FORWARD"

        # --------------------------------------------------
        # LEFT / RIGHT
        # --------------------------------------------------

        if yaw < self.LEFT_THRESHOLD:

            person.head_orientation = "LEFT"

            person.looking_left_frames += 1

        elif yaw > self.RIGHT_THRESHOLD:

            person.head_orientation = "RIGHT"

            person.looking_right_frames += 1

        # --------------------------------------------------
        # UP / DOWN
        # --------------------------------------------------

        elif pitch < self.DOWN_THRESHOLD:

            person.head_orientation = "UP"

            person.looking_up_frames += 1

        elif pitch > self.UP_THRESHOLD:

            person.head_orientation = "DOWN"

            person.looking_down_frames += 1

        else:

            person.head_orientation = "FORWARD"

            person.looking_forward_frames += 1

        # --------------------------------------------------
        # Looking Away
        # --------------------------------------------------

        if person.head_orientation != "FORWARD":

            person.looking_away_frames += 1

        person.looking_away_duration = (

            person.looking_away_frames

            /

            fps

        )