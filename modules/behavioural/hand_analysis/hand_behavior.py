import math


class HandBehavior:

    def __init__(self):

        pass

    # ---------------------------------------------------------
    # Update hand behaviour
    # ---------------------------------------------------------

    def update(

        self,

        person,

        hands,

        fps,

    ):

        person.hand_visible = len(hands) > 0

        if person.hand_visible:
            person.hand_visible_frames += 1

        person.hand_visibility_percent = (
            person.hand_visible_frames /
            max(person.total_frames, 1)
        ) * 100

        person.hand_count = len(hands)

        # -----------------------------------------------------
        # Estimate overall hand motion
        # -----------------------------------------------------

        movement = 0

        for hand in hands:

            wrist = hand[0]

            cx, cy = wrist

            if not hasattr(person, "previous_hand_positions"):
                person.previous_hand_positions = []

            if len(person.previous_hand_positions) < len(hands):
                person.previous_hand_positions.append((cx, cy))
                continue

            px, py = person.previous_hand_positions[len(person.previous_hand_positions) - 1]

            dist = math.hypot(cx - px, cy - py)

            movement += dist

            person.previous_hand_positions[len(person.previous_hand_positions) - 1] = (
                cx,
                cy,
            )

        person.hand_motion = movement

        # -----------------------------------------------------
        # Restlessness
        # -----------------------------------------------------

        if movement > 25:
            person.restless_hand_frames += 1

        # -----------------------------------------------------
        # Repetitive movement
        # -----------------------------------------------------

        if movement > 40:
            person.repetitive_hand_movements += 1

        # -----------------------------------------------------
        # Face touching
        # -----------------------------------------------------

        if person.face_detected:

            nose = person.face_center

            for hand in hands:

                wrist = hand[0]

                d = math.hypot(

                    wrist[0] - nose[0],

                    wrist[1] - nose[1],

                )

                if d < 60:

                    person.face_touch_count += 1

                    break

        # -----------------------------------------------------
        # Hand flapping (initial heuristic)
        # -----------------------------------------------------

        if movement > 60:

            person.hand_flapping_frames += 1