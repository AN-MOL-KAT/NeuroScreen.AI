from src.config.config import BehaviourConfig


class ActivityAnalyzer:

    def update(self, person, fps):

        # ---------------------------------------------------
        # Activity Level
        # ---------------------------------------------------

        if person.average_speed < BehaviourConfig.LOW_ACTIVITY_SPEED:

            person.activity = "LOW"

        elif person.average_speed < BehaviourConfig.MEDIUM_ACTIVITY_SPEED:

            person.activity = "MEDIUM"

        else:

            person.activity = "HIGH"

        # ---------------------------------------------------
        # Activity Classification
        # ---------------------------------------------------

        if (
            person.idle_duration >=
            BehaviourConfig.SITTING_IDLE_SECONDS
        ):

            person.current_state = "SITTING"

            person.sitting_frames += 1

        elif (
            person.current_speed <
            BehaviourConfig.STANDING_SPEED_THRESHOLD
        ):

            person.current_state = "STANDING"

            person.standing_frames += 1

        elif (
            person.current_speed <
            BehaviourConfig.WALKING_SPEED_THRESHOLD
        ):

            person.current_state = "WALKING"

            person.walking_frames += 1

        else:

            person.current_state = "RUNNING"

            person.running_frames += 1

        # ---------------------------------------------------
        # Wandering Detection
        # ---------------------------------------------------

        person.is_wandering = False

        if (
            person.total_frames >=
            fps * BehaviourConfig.WANDERING_MIN_SECONDS
            and person.direction_changes >=
            BehaviourConfig.WANDERING_DIRECTION_CHANGES
            and person.current_state in (
                "WALKING",
                "RUNNING",
            )
        ):

            person.is_wandering = True

            person.wandering_frames += 1

        return person