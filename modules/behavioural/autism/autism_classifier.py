class AutismClassifier:

    def classify(self, features):

        score = 0

        # --------------------------
        # Low movement
        # --------------------------

        if features["average_speed"] < 2:
            score += 2

        if features["distance"] < 600:
            score += 2

        # --------------------------
        # Long idle behaviour
        # --------------------------

        if features["idle_duration"] > 3:
            score += 2

        # --------------------------
        # Sitting / Standing
        # --------------------------

        if features["sitting_frames"] > features["walking_frames"]:
            score += 1

        if features["standing_frames"] > features["walking_frames"]:
            score += 1

        # --------------------------
        # Limited exploration
        # --------------------------

        if features["direction_changes"] < 5:
            score += 2

        # --------------------------
        # Wandering
        # --------------------------

        if features["wandering"]:
            score += 1

        # --------------------------
        # Final Classification
        # --------------------------

        if score >= 8:

            label = "HIGH AUTISM INDICATORS"

        elif score >= 5:

            label = "MODERATE AUTISM INDICATORS"

        else:

            label = "LOW AUTISM INDICATORS"

        return {

            "score": score,

            "label": label,
        }