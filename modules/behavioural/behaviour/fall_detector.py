from src.config.config import BehaviourConfig


class FallDetector:

    def update(self, person, fps):

        # ---------------------------------------------------
        # Fall Detection
        # ---------------------------------------------------

        if (
            person.aspect_ratio >
            BehaviourConfig.FALL_ASPECT_RATIO
            and person.current_speed >
            BehaviourConfig.FALL_SPEED_THRESHOLD
        ):

            if not person.is_fallen:

                person.is_fallen = True

                person.recovered = False

                person.fall_frame = person.total_frames

                person.lying_frames = 0

        # ---------------------------------------------------
        # Lying Duration
        # ---------------------------------------------------

        if person.is_fallen:

            if (
                person.aspect_ratio >
                BehaviourConfig.FALL_ASPECT_RATIO
            ):

                person.lying_frames += 1

            person.lying_duration = (
                person.lying_frames / fps
            )

        # ---------------------------------------------------
        # Recovery Detection
        # ---------------------------------------------------

        if person.is_fallen:

            if (
                person.aspect_ratio <
                BehaviourConfig.RECOVERY_ASPECT_RATIO
                and person.current_speed >
                BehaviourConfig.RECOVERY_SPEED_THRESHOLD
            ):

                person.recovered = True

                person.is_fallen = False

                person.recovery_frame = person.total_frames

        return person