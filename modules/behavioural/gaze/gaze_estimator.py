class GazeEstimator:

    def __init__(self):

        pass

    # --------------------------------------------------
    # Estimate gaze direction
    # --------------------------------------------------

    def update(

        self,

        person,

        iris_ratio,

        fps,

    ):

        # ------------------------------------------
        # Determine direction
        # ------------------------------------------

        if iris_ratio < 0.40:

            person.gaze_direction = "LEFT"

            person.looking_left_frames += 1

        elif iris_ratio > 0.60:

            person.gaze_direction = "RIGHT"

            person.looking_right_frames += 1

        else:

            person.gaze_direction = "FORWARD"

            person.looking_forward_frames += 1

        # ------------------------------------------
        # Looking Away
        # ------------------------------------------

        if person.gaze_direction != "FORWARD":

            person.looking_away_frames += 1

            person.looking_away_duration = (

                person.looking_away_frames / fps

            )

        # ------------------------------------------
        # Attention Score
        # ------------------------------------------

        if person.total_frames > 0:

            attention = (

                person.looking_forward_frames /

                person.total_frames

            ) * 100

        else:

            attention = 100

        person.attention_score = attention