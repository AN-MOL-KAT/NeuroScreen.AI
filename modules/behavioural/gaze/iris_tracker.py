import math


class IrisTracker:

    # --------------------------------------------------
    # Left / Right Iris Landmark IDs
    # --------------------------------------------------

    LEFT_IRIS = [474, 475, 476, 477]

    RIGHT_IRIS = [469, 470, 471, 472]

    # --------------------------------------------------
    # Eye Corner IDs
    # --------------------------------------------------

    LEFT_EYE_LEFT = 33
    LEFT_EYE_RIGHT = 133

    RIGHT_EYE_LEFT = 362
    RIGHT_EYE_RIGHT = 263

    # --------------------------------------------------

    def iris_center(

        self,

        landmarks,

        iris_indices,

    ):

        xs = []

        ys = []

        for idx in iris_indices:

            x, y = landmarks[idx]

            xs.append(x)

            ys.append(y)

        return (

            sum(xs) / len(xs),

            sum(ys) / len(ys),

        )

    # --------------------------------------------------

    def eye_width(

        self,

        landmarks,

        left,

        right,

    ):

        x1, y1 = landmarks[left]

        x2, y2 = landmarks[right]

        return math.hypot(

            x2 - x1,

            y2 - y1,

        )

    # --------------------------------------------------

    def iris_ratio(

        self,

        landmarks,

        iris_center,

        left_corner,

        right_corner,

    ):

        lx, ly = landmarks[left_corner]

        rx, ry = landmarks[right_corner]

        ix, iy = iris_center

        width = math.hypot(

            rx - lx,

            ry - ly,

        )

        if width == 0:

            return 0.5

        return math.hypot(

            ix - lx,

            iy - ly,

        ) / width

    # --------------------------------------------------

    def estimate(

        self,

        landmarks,

    ):

        left_center = self.iris_center(

            landmarks,

            self.LEFT_IRIS,

        )

        right_center = self.iris_center(

            landmarks,

            self.RIGHT_IRIS,

        )

        left_ratio = self.iris_ratio(

            landmarks,

            left_center,

            self.LEFT_EYE_LEFT,

            self.LEFT_EYE_RIGHT,

        )

        right_ratio = self.iris_ratio(

            landmarks,

            right_center,

            self.RIGHT_EYE_LEFT,

            self.RIGHT_EYE_RIGHT,

        )

        return (

            left_ratio + right_ratio

        ) / 2