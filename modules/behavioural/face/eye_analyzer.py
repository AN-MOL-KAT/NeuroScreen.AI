import math


class EyeAnalyzer:

    def __init__(self):

        # MediaPipe FaceMesh Eye Landmark Indices

        self.LEFT_EYE = [
            33, 160, 158, 133, 153, 144
        ]

        self.RIGHT_EYE = [
            362, 385, 387, 263, 373, 380
        ]

        self.EAR_THRESHOLD = 0.23

    # --------------------------------------------------
    # Distance
    # --------------------------------------------------

    def distance(self, p1, p2):

        return math.sqrt(

            (p1[0] - p2[0]) ** 2 +

            (p1[1] - p2[1]) ** 2

        )

    # --------------------------------------------------
    # EAR
    # --------------------------------------------------

    def calculate_ear(self, eye):

        A = self.distance(eye[1], eye[5])

        B = self.distance(eye[2], eye[4])

        C = self.distance(eye[0], eye[3])

        if C == 0:

            return 0

        return (A + B) / (2 * C)

    # --------------------------------------------------
    # Update
    # --------------------------------------------------

    def update(

        self,

        person,

        landmarks,

        fps,

    ):

        if landmarks is None:

            return

        left_eye = [

            landmarks[i]

            for i in self.LEFT_EYE

        ]

        right_eye = [

            landmarks[i]

            for i in self.RIGHT_EYE

        ]

        left_ear = self.calculate_ear(left_eye)

        right_ear = self.calculate_ear(right_eye)

        ear = (left_ear + right_ear) / 2

        person.eye_aspect_ratio = ear

        # ------------------------------------------
        # Blink Detection
        # ------------------------------------------

        if ear < self.EAR_THRESHOLD:

            person.closed_eye_frames += 1

            person.eyes_closed = True

        else:

            if person.eyes_closed:

                person.blink_count += 1

            person.eyes_closed = False

        # ------------------------------------------
        # Blink Rate
        # ------------------------------------------

        seconds = max(

            person.total_frames / fps,

            1

        )

        person.blink_rate = (

            person.blink_count /

            seconds

        ) * 60

        # ------------------------------------------
        # Eyes Closed Duration
        # ------------------------------------------

        person.eyes_closed_duration = (

            person.closed_eye_frames /

            fps

        )