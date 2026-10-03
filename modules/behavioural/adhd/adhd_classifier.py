class ADHDClassifier:

    def classify(self, features):

        score = 0

        # ---------------------------------------
        # Hyperactivity
        # ---------------------------------------

        if features["average_speed"] > 4:
            score += 2

        if features["running_frames"] > features["walking_frames"]:
            score += 2

        # ---------------------------------------
        # Restlessness
        # ---------------------------------------

        if features["direction_changes"] > 15:
            score += 2

        if features["wandering"]:
            score += 2

        # ---------------------------------------
        # Low Attention
        # ---------------------------------------

        if features["idle_duration"] < 1:
            score += 1

        # ---------------------------------------
        # Movement
        # ---------------------------------------

        if features["distance"] > 1200:
            score += 2

        # ---------------------------------------
        # Final Result
        # ---------------------------------------

        if score >= 8:

            label = "HIGH ADHD INDICATORS"

        elif score >= 5:

            label = "MODERATE ADHD INDICATORS"

        else:

            label = "LOW ADHD INDICATORS"

        return {
            "score": score,
            "label": label,
        }