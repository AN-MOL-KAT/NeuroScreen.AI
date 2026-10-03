import cv2


class VideoWriter:

    def __init__(self):
        self.writer = None

    def initialize(self, output_path, fps, width, height):

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height),
        )

    def write(self, frame):

        if self.writer is not None:
            self.writer.write(frame)

    def release(self):

        if self.writer is not None:
            self.writer.release()
            self.writer = None