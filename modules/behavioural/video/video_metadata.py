"""
File        : video_metadata.py
Project     : NeuroBehaviour-Analysis
Description : Data model for video metadata.
Author      : Anmol Kathayat
"""

from dataclasses import dataclass


@dataclass
class VideoMetadata:
    filename: str
    fps: float
    frame_count: int
    duration: float
    width: int
    height: int
    resolution: str
    aspect_ratio: float
    codec: str