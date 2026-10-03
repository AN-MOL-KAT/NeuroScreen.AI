class AutismFeatureExtractor:

    def extract(self, person):

        features = {

            # Motion

            "average_speed":
                person.average_speed,

            "distance":
                person.total_distance,

            "idle_duration":
                person.idle_duration,

            "direction_changes":
                person.direction_changes,

            # Activities

            "standing_frames":
                person.standing_frames,

            "walking_frames":
                person.walking_frames,

            "running_frames":
                person.running_frames,

            "sitting_frames":
                person.sitting_frames,

            "wandering":
                int(person.is_wandering),

        }

        return features