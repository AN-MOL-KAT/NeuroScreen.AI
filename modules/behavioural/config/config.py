class VideoConfig:
    # Resize frame before processing
    RESIZE_WIDTH = 640
    RESIZE_HEIGHT = 640

    # Convert BGR → RGB
    CONVERT_TO_RGB = True


class DetectionConfig:
    # Detection Model
    MODEL_NAME = "yolov8n.pt"

    # Detection Settings
    PERSON_CLASS_ID = 0
    CONFIDENCE_THRESHOLD = 0.40
    MAX_DETECTIONS = 50

    # Performance
    DEVICE = "cpu"

    # Debug
    SAVE_DEBUG_IMAGES = True
    SAVE_EVERY_NTH_FRAME = 1


class RenderingConfig:
    BOX_COLOR = (0, 255, 0)
    TEXT_COLOR = (255, 255, 255)
    FRAME_TEXT_COLOR = (0, 255, 255)

    BOX_THICKNESS = 2
    FONT_SCALE = 0.6


class BehaviourConfig:

    # -------------------------------------------------
    # Motion
    # -------------------------------------------------

    IDLE_DISTANCE_THRESHOLD = 2

    STANDING_SPEED_THRESHOLD = 1.5

    WALKING_SPEED_THRESHOLD = 6

    RUNNING_SPEED_THRESHOLD = 6

    DIRECTION_CHANGE_THRESHOLD = 30

    # -------------------------------------------------
    # Activity
    # -------------------------------------------------

    LOW_ACTIVITY_SPEED = 2

    MEDIUM_ACTIVITY_SPEED = 5

    SITTING_IDLE_SECONDS = 3

    # -------------------------------------------------
    # Wandering
    # -------------------------------------------------

    WANDERING_MIN_SECONDS = 5

    WANDERING_DIRECTION_CHANGES = 8

    # -------------------------------------------------
    # Fall Detection
    # -------------------------------------------------

    FALL_ASPECT_RATIO = 1.2

    RECOVERY_ASPECT_RATIO = 0.8

    FALL_SPEED_THRESHOLD = 8

    RECOVERY_SPEED_THRESHOLD = 1