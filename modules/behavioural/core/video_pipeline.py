import cv2

from src.adhd.adhd_classifier import ADHDClassifier
from src.adhd.adhd_feature_extractor import ADHDFeatureExtractor

from src.autism.autism_classifier import AutismClassifier
from src.autism.autism_feature_extractor import AutismFeatureExtractor

from src.face.mediapipe_face import MediaPipeFace
from src.face.eye_analyzer import EyeAnalyzer
from src.face.head_pose import HeadPoseEstimator

from src.gaze.iris_tracker import IrisTracker
from src.gaze.gaze_estimator import GazeEstimator

from src.hand_analysis.mediapipe_hands import MediaPipeHands
from src.hand_analysis.hand_behavior import HandBehavior

from src.behaviour.behaviour_analyzer import BehaviourAnalyzer

from src.config.paths import (
    OUTPUT_DEBUG_DIR,
    OUTPUT_REPORTS_DIR,
    OUTPUT_VIDEOS_DIR,
)

from src.output.image_writer import ImageWriter
from src.output.video_writer import VideoWriter

from src.reports.report_generator import ReportGenerator

from src.tracking.person_tracker import PersonTracker

from src.utils.logger import ProjectLogger

from src.video.frame_reader import FrameReader
from src.video.preprocessor import Preprocessor
from src.video.video_loader import VideoLoader

from src.visualization.dashboard import Dashboard
from src.visualization.renderer import Renderer

from src.ml.dataset_builder import DatasetBuilder


class VideoPipeline:

    def __init__(self):

        self.logger = ProjectLogger.get_logger(
            "VideoPipeline"
        )

        # ====================================================
        # VIDEO
        # ====================================================

        self.video_loader = VideoLoader()

        self.frame_reader = FrameReader()

        self.preprocessor = Preprocessor()

        # ====================================================
        # TRACKING
        # ====================================================

        self.tracker = PersonTracker()

        # ====================================================
        # BEHAVIOUR
        # ====================================================

        self.behaviour = BehaviourAnalyzer()

        # ====================================================
        # ADHD
        # ====================================================

        self.adhd_feature_extractor = (
            ADHDFeatureExtractor()
        )

        self.adhd_classifier = ADHDClassifier()

        # ====================================================
        # AUTISM
        # ====================================================

        self.autism_feature_extractor = (
            AutismFeatureExtractor()
        )

        self.autism_classifier = AutismClassifier()

        # ====================================================
        # FACE
        # ====================================================

        self.face_detector = MediaPipeFace()

        self.eye_analyzer = EyeAnalyzer()

        self.head_pose = HeadPoseEstimator()

        # ====================================================
        # HANDS
        # ====================================================

        self.hand_detector = MediaPipeHands()

        self.hand_behavior = HandBehavior()

        # ====================================================
        # GAZE
        # ====================================================

        self.iris_tracker = IrisTracker()

        self.gaze_estimator = GazeEstimator()

        # ====================================================
        # DATASET
        # ====================================================

        self.dataset_builder = DatasetBuilder(
            OUTPUT_REPORTS_DIR /
            "behaviour_dataset.csv"
        )

        # ====================================================
        # VISUALIZATION
        # ====================================================

        self.renderer = Renderer()

        self.dashboard = Dashboard()

        # ====================================================
        # OUTPUT
        # ====================================================

        self.image_writer = ImageWriter()

        self.video_writer = VideoWriter()

        self.report_generator = ReportGenerator(
            OUTPUT_REPORTS_DIR
        )

        # ====================================================
        # DASHBOARD DATA
        # ====================================================

        self.timeline = {}

        self.events = []

        self.previous_states = {}

    # ========================================================
    # MAIN PIPELINE
    # ========================================================

    def run(self, video_path):

        self.logger.info("=" * 70)

        self.logger.info(
            "Starting Behavioural Analysis Pipeline"
        )

        self.logger.info("=" * 70)

        # ====================================================
        # LOAD VIDEO
        # ====================================================

        capture = self.video_loader.load_video(
            video_path
        )

        metadata = self.video_loader.get_metadata()

        # ====================================================
        # INITIALIZE VIDEO WRITER
        # ====================================================

        self.video_writer.initialize(

            OUTPUT_VIDEOS_DIR /
            "behaviour_analysis.mp4",

            metadata.fps,

            640,

            640,

        )

        # ====================================================
        # PROCESS FRAMES
        # ====================================================

        for frame_number, frame in (
            self.frame_reader.read_frames(capture)
        ):

            # ------------------------------------------------
            # PREPROCESS
            # ------------------------------------------------

            processed_frame = (
                self.preprocessor.preprocess(frame)
            )

            # ------------------------------------------------
            # TRACK PEOPLE
            # ------------------------------------------------

            result = self.tracker.track(
                processed_frame
            )

            annotated_frame = result.plot()

            # ------------------------------------------------
            # ACTIVITY COUNTERS
            # ------------------------------------------------

            high = 0

            medium = 0

            low = 0

            total_people = 0

            # =================================================
            # PROCESS DETECTED PEOPLE
            # =================================================

            if (
                result.boxes is not None
                and result.boxes.id is not None
            ):

                boxes = (
                    result.boxes.xyxy
                    .cpu()
                    .numpy()
                )

                ids = (
                    result.boxes.id
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                total_people = len(ids)

                # =============================================
                # EACH PERSON
                # =============================================

                for box, track_id in zip(
                    boxes,
                    ids,
                ):

                    x1, y1, x2, y2 = map(
                        int,
                        box,
                    )

                    # -----------------------------------------
                    # Keep coordinates inside frame
                    # -----------------------------------------

                    x1 = max(
                        0,
                        x1,
                    )

                    y1 = max(
                        0,
                        y1,
                    )

                    x2 = min(
                        annotated_frame.shape[1],
                        x2,
                    )

                    y2 = min(
                        annotated_frame.shape[0],
                        y2,
                    )

                    # -----------------------------------------
                    # Person center
                    # -----------------------------------------

                    center = (

                        (x1 + x2) // 2,

                        (y1 + y2) // 2,

                    )

                    # =================================================
                    # BEHAVIOUR ANALYSIS
                    # =================================================

                    person = self.behaviour.update(

                        track_id,

                        center,

                        (
                            x1,
                            y1,
                            x2,
                            y2,
                        ),

                        metadata.fps,

                    )

                    # =================================================
                    # FACE DETECTION
                    # =================================================

                    landmarks = (
                        self.face_detector.detect(

                            processed_frame,

                            (
                                x1,
                                y1,
                                x2,
                                y2,
                            ),

                        )
                    )

                    if landmarks is not None:

                        person.face_detected = True

                        person.face_visible_frames += 1

                        self.eye_analyzer.update(

                            person,

                            landmarks,

                            metadata.fps,

                        )

                        self.head_pose.estimate(

                            person,

                            landmarks,

                            metadata.fps,

                        )

                        # =============================================
                        # GAZE
                        # =============================================

                        iris_ratio = (
                            self.iris_tracker.estimate(
                                landmarks
                            )
                        )

                        self.gaze_estimator.update(

                            person,

                            iris_ratio,

                            metadata.fps,

                        )

                        # =============================================
                        # FACE CENTER
                        # =============================================

                        xs = [
                            point[0]
                            for point in landmarks
                        ]

                        ys = [
                            point[1]
                            for point in landmarks
                        ]

                        person.face_center = (

                            int(
                                sum(xs) /
                                len(xs)
                            ),

                            int(
                                sum(ys) /
                                len(ys)
                            ),

                        )

                        # =============================================
                        # DRAW FACE LANDMARKS
                        # =============================================

                        for point in landmarks:

                            cv2.circle(

                                annotated_frame,

                                point,

                                1,

                                (0, 255, 0),

                                -1,

                            )

                    else:

                        person.face_detected = False

                    # =================================================
                    # FACE VISIBILITY
                    # =================================================

                    person.face_visibility = (

                        person.face_visible_frames /

                        max(
                            person.total_frames,
                            1,
                        )

                    ) * 100

                    # =================================================
                    # HAND DETECTION
                    # =================================================

                    hands = (
                        self.hand_detector.detect(

                            annotated_frame,

                            (
                                x1,
                                y1,
                                x2,
                                y2,
                            ),

                        )
                    )

                    if hands is not None:

                        self.hand_behavior.update(

                            person,

                            hands,

                            metadata.fps,

                        )

                        # =============================================
                        # DRAW HAND LANDMARKS
                        # =============================================

                        for hand in hands:

                            for point in hand:

                                cv2.circle(

                                    annotated_frame,

                                    point,

                                    2,

                                    (255, 0, 0),

                                    -1,

                                )

                    # =================================================
                    # ADHD ANALYSIS
                    # =================================================

                    adhd_features = (
                        self.adhd_feature_extractor.extract(
                            person
                        )
                    )

                    adhd_result = (
                        self.adhd_classifier.classify(
                            adhd_features
                        )
                    )

                    person.adhd_score = (
                        adhd_result["score"]
                    )

                    person.adhd_label = (
                        adhd_result["label"]
                    )

                    # =================================================
                    # AUTISM ANALYSIS
                    # =================================================

                    autism_features = (
                        self.autism_feature_extractor.extract(
                            person
                        )
                    )

                    autism_result = (
                        self.autism_classifier.classify(
                            autism_features
                        )
                    )

                    person.autism_score = (
                        autism_result["score"]
                    )

                    person.autism_label = (
                        autism_result["label"]
                    )

                    # =================================================
                    # ATTENTION SCORE
                    # =================================================

                    person.attention_score = max(

                        0.0,

                        100.0 -
                        (
                            person.looking_away_duration
                            * 5
                        ),

                    )

                    # =================================================
                    # GAZE DIRECTION
                    # =================================================

                    if (
                        person.head_orientation
                        == "LEFT"
                    ):

                        person.gaze_direction = "LEFT"

                    elif (
                        person.head_orientation
                        == "RIGHT"
                    ):

                        person.gaze_direction = "RIGHT"

                    elif (
                        person.head_orientation
                        == "UP"
                    ):

                        person.gaze_direction = "UP"

                    elif (
                        person.head_orientation
                        == "DOWN"
                    ):

                        person.gaze_direction = "DOWN"

                    else:

                        person.gaze_direction = "CENTER"

                    # =================================================
                    # DATASET
                    # =================================================

                    if frame_number % 10 == 0:

                        self.dataset_builder.save(
                            person
                        )

                    # =================================================
                    # DRAW MOVEMENT TRAIL
                    # =================================================

                    for i in range(
                        1,
                        len(person.positions),
                    ):

                        cv2.line(

                            annotated_frame,

                            person.positions[i - 1],

                            person.positions[i],

                            (255, 0, 255),

                            2,

                        )

                        cv2.circle(

                            annotated_frame,

                            person.positions[i],

                            3,

                            (0, 255, 255),

                            -1,

                        )

                    # =================================================
                    # DRAW PERSON PANEL
                    # =================================================

                    self.renderer.draw_person_panel(

                        annotated_frame,

                        person,

                        x1,

                        y1,

                        y2,

                    )

                    # =================================================
                    # ACTIVITY COUNTERS
                    # =================================================

                    if person.activity == "HIGH":

                        high += 1

                    elif person.activity == "MEDIUM":

                        medium += 1

                    else:

                        low += 1

                    # =================================================
                    # RECORD TIMELINE
                    # =================================================

                    self._record_timeline(

                        frame_number,

                        metadata.fps,

                        person,

                    )

                    # =================================================
                    # DETECT EVENTS
                    # =================================================

                    self._detect_events(

                        frame_number,

                        metadata.fps,

                        person,

                    )

            # ====================================================
            # DRAW VIDEO DASHBOARD
            # ====================================================

            self.dashboard.draw(

                annotated_frame,

                frame_number,

                total_people,

                high,

                medium,

                low,

                metadata.fps,

            )

            # ====================================================
            # SAVE VIDEO
            # ====================================================

            self.video_writer.write(
                annotated_frame
            )

            # ====================================================
            # SAVE DEBUG IMAGE
            # ====================================================

            self.image_writer.save(

                annotated_frame,

                OUTPUT_DEBUG_DIR /
                f"frame_{frame_number:06d}.jpg",

            )

            self.logger.info(
                f"Processed Frame {frame_number}"
            )

        # ====================================================
        # RELEASE RESOURCES
        # ====================================================

        self.video_writer.release()

        self.video_loader.release()

        # ====================================================
        # GENERATE REPORT
        # ====================================================

        self.logger.info("=" * 70)

        self.logger.info(
            "Generating Behaviour Report..."
        )

        self.logger.info("=" * 70)

        txt_path, json_path = (
            self.report_generator.generate(

                self.behaviour.get_summary(),

                metadata=metadata,

                timeline=self.timeline,

                events=self.events,

            )
        )

        # ====================================================
        # LOG REPORT PATHS
        # ====================================================

        self.logger.info(
            f"TXT Report  : {txt_path}"
        )

        self.logger.info(
            f"JSON Report : {json_path}"
        )

        self.logger.info("=" * 70)

        self.logger.info(
            "Pipeline completed successfully."
        )

        self.logger.info("=" * 70)

        # ====================================================
        # RETURN RESULTS
        # ====================================================

        return {

            "metadata":
                metadata,

            "report": {

                "txt":
                    txt_path,

                "json":
                    json_path,

            },

            "timeline":
                self.timeline,

            "events":
                self.events,

        }

    # ========================================================
    # RECORD TIMELINE
    # ========================================================

    def _record_timeline(
        self,
        frame_number,
        fps,
        person,
    ):

        track_id = int(
            person.track_id
        )

        # ----------------------------------------------------
        # Create timeline for person
        # ----------------------------------------------------

        if track_id not in self.timeline:

            self.timeline[track_id] = []

        # ----------------------------------------------------
        # Store every 10th frame
        #
        # This keeps the JSON reasonably small while
        # preserving enough information for dashboard graphs.
        # ----------------------------------------------------

        if frame_number % 10 != 0:

            return

        time_seconds = (

            frame_number /

            max(
                fps,
                1,
            )

        )

        snapshot = {

            "frame":

                frame_number,

            "time_seconds":

                time_seconds,

            "speed":

                getattr(
                    person,
                    "current_speed",
                    0,
                ),

            "average_speed":

                getattr(
                    person,
                    "average_speed",
                    0,
                ),

            "acceleration":

                getattr(
                    person,
                    "acceleration",
                    0,
                ),

            "distance":

                getattr(
                    person,
                    "total_distance",
                    0,
                ),

            "activity":

                getattr(
                    person,
                    "activity",
                    "UNKNOWN",
                ),

            "state":

                getattr(
                    person,
                    "current_state",
                    "UNKNOWN",
                ),

            "attention":

                getattr(
                    person,
                    "attention_score",
                    0,
                ),

            "gaze":

                getattr(
                    person,
                    "gaze_direction",
                    "UNKNOWN",
                ),

            "head_orientation":

                getattr(
                    person,
                    "head_orientation",
                    "UNKNOWN",
                ),

            "face_visibility":

                getattr(
                    person,
                    "face_visibility",
                    0,
                ),

            "hand_motion":

                getattr(
                    person,
                    "hand_motion",
                    0,
                ),

            "blink_rate":

                getattr(
                    person,
                    "blink_rate",
                    0,
                ),

            "looking_away_duration":

                getattr(
                    person,
                    "looking_away_duration",
                    0,
                ),

        }

        self.timeline[track_id].append(
            snapshot
        )

    # ========================================================
    # EVENT DETECTION
    # ========================================================

    def _detect_events(
        self,
        frame_number,
        fps,
        person,
    ):

        track_id = int(
            person.track_id
        )

        current_time = (

            frame_number /

            max(
                fps,
                1,
            )

        )

        # ----------------------------------------------------
        # Initialize previous state
        # ----------------------------------------------------

        if track_id not in self.previous_states:

            self.previous_states[track_id] = {

                "activity":
                    getattr(
                        person,
                        "activity",
                        "UNKNOWN",
                    ),

                "state":
                    getattr(
                        person,
                        "current_state",
                        "UNKNOWN",
                    ),

                "gaze":
                    getattr(
                        person,
                        "gaze_direction",
                        "UNKNOWN",
                    ),

                "fall":
                    getattr(
                        person,
                        "is_fallen",
                        False,
                    ),

                "wandering":
                    getattr(
                        person,
                        "is_wandering",
                        False,
                    ),

                "repetitive":
                    getattr(
                        person,
                        "repetitive_hand_movements",
                        0,
                    ),

            }

            return

        previous = self.previous_states[
            track_id
        ]

        current_activity = getattr(
            person,
            "activity",
            "UNKNOWN",
        )

        current_state = getattr(
            person,
            "current_state",
            "UNKNOWN",
        )

        current_gaze = getattr(
            person,
            "gaze_direction",
            "UNKNOWN",
        )

        current_fall = getattr(
            person,
            "is_fallen",
            False,
        )

        current_wandering = getattr(
            person,
            "is_wandering",
            False,
        )

        current_repetitive = getattr(
            person,
            "repetitive_hand_movements",
            0,
        )

        # ====================================================
        # ACTIVITY CHANGE
        # ====================================================

        if (
            current_activity !=
            previous["activity"]
        ):

            self.events.append({

                "person_id":
                    track_id,

                "frame":
                    frame_number,

                "time_seconds":
                    current_time,

                "type":
                    "ACTIVITY_CHANGE",

                "description":
                    (
                        f"Activity changed from "
                        f"{previous['activity']} "
                        f"to "
                        f"{current_activity}"
                    ),

                "value":
                    current_activity,

            })

        # ====================================================
        # STATE CHANGE
        # ====================================================

        if (
            current_state !=
            previous["state"]
        ):

            self.events.append({

                "person_id":
                    track_id,

                "frame":
                    frame_number,

                "time_seconds":
                    current_time,

                "type":
                    "STATE_CHANGE",

                "description":
                    (
                        f"State changed from "
                        f"{previous['state']} "
                        f"to "
                        f"{current_state}"
                    ),

                "value":
                    current_state,

            })

        # ====================================================
        # GAZE CHANGE
        # ====================================================

        if (
            current_gaze !=
            previous["gaze"]
        ):

            self.events.append({

                "person_id":
                    track_id,

                "frame":
                    frame_number,

                "time_seconds":
                    current_time,

                "type":
                    "GAZE_CHANGE",

                "description":
                    (
                        f"Gaze changed from "
                        f"{previous['gaze']} "
                        f"to "
                        f"{current_gaze}"
                    ),

                "value":
                    current_gaze,

            })

        # ====================================================
        # FALL DETECTED
        # ====================================================

        if (
            current_fall
            and not previous["fall"]
        ):

            self.events.append({

                "person_id":
                    track_id,

                "frame":
                    frame_number,

                "time_seconds":
                    current_time,

                "type":
                    "FALL",

                "description":
                    "Fall detected",

                "value":
                    True,

            })

        # ====================================================
        # WANDERING STARTED
        # ====================================================

        if (
            current_wandering
            and not previous["wandering"]
        ):

            self.events.append({

                "person_id":
                    track_id,

                "frame":
                    frame_number,

                "time_seconds":
                    current_time,

                "type":
                    "WANDERING",

                "description":
                    "Wandering behaviour detected",

                "value":
                    True,

            })

        # ====================================================
        # REPETITIVE HAND MOVEMENT
        # ====================================================

        if (
            current_repetitive > 0
            and current_repetitive
            > previous["repetitive"]
        ):

            self.events.append({

                "person_id":
                    track_id,

                "frame":
                    frame_number,

                "time_seconds":
                    current_time,

                "type":
                    "REPETITIVE_HAND_MOVEMENT",

                "description":
                    "Repetitive hand movement detected",

                "value":
                    current_repetitive,

            })

        # ====================================================
        # UPDATE PREVIOUS STATE
        # ====================================================

        self.previous_states[track_id] = {

            "activity":
                current_activity,

            "state":
                current_state,

            "gaze":
                current_gaze,

            "fall":
                current_fall,

            "wandering":
                current_wandering,

            "repetitive":
                current_repetitive,

        }