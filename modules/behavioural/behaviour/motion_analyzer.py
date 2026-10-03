import math

from src.config.config import BehaviourConfig


class MotionAnalyzer:

    def update(self, person, center, bbox, fps):

        previous = person.positions[-1]

        # ---------------------------------------
        # Distance
        # ---------------------------------------

        distance = math.dist(previous, center)

        person.last_frame_distance = distance
        person.total_distance += distance

        # ---------------------------------------
        # Speed
        # ---------------------------------------

        person.previous_speed = person.current_speed
        person.current_speed = distance

        person.average_speed = (
            person.total_distance /
            max(person.total_frames, 1)
        )

        # ---------------------------------------
        # Acceleration
        # ---------------------------------------

        person.acceleration = (
            person.current_speed -
            person.previous_speed
        )

        # ---------------------------------------
        # Direction
        # ---------------------------------------

        direction = person.calculate_direction(
            previous,
            center,
        )

        person.previous_direction = person.current_direction
        person.current_direction = direction

        if person.previous_direction is not None:

            angle = abs(
                person.current_direction -
                person.previous_direction
            )

            angle = min(angle, 360 - angle)

            if angle > BehaviourConfig.DIRECTION_CHANGE_THRESHOLD:

                person.direction_changes += 1

        # ---------------------------------------
        # Idle
        # ---------------------------------------

        if distance < BehaviourConfig.IDLE_DISTANCE_THRESHOLD:

            person.idle_frames += 1
            person.stationary_frames += 1

        else:

            person.idle_frames = 0

        person.idle_duration = (
            person.idle_frames / fps
        )

        # ---------------------------------------
        # Update Position
        # ---------------------------------------

        person.positions.append(center)

        if len(person.positions) > person.trail_length:
            person.positions.pop(0)

        person.center = center
        person.bbox = bbox

        x1, y1, x2, y2 = bbox

        person.width = x2 - x1
        person.height = y2 - y1

        if person.height > 0:

            person.aspect_ratio = (
                person.width /
                person.height
            )

        person.total_frames += 1

        return person