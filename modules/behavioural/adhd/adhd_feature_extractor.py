import statistics


class ADHDFeatureExtractor:

    def extract(self, person):

        speeds = [
            person.current_speed,
            person.average_speed,
        ]

        accelerations = [
            person.acceleration,
        ]

        features = {

            # Motion

            "average_speed":
                person.average_speed,

            "current_speed":
                person.current_speed,

            "speed_variation":
                statistics.pstdev(speeds)
                if len(speeds) > 1 else 0,

            "acceleration":
                person.acceleration,

            "distance":
                person.total_distance,

            # Behaviour

            "direction_changes":
                person.direction_changes,

            "idle_duration":
                person.idle_duration,

            "wandering":
                int(person.is_wandering),

            # Activities

            "walking_frames":
                person.walking_frames,

            "running_frames":
                person.running_frames,

            "standing_frames":
                person.standing_frames,

            "sitting_frames":
                person.sitting_frames,

            # Falls

            "falls":

                int(person.fall_frame is not None),

            "lying_duration":

                person.lying_duration,
        }

        return features