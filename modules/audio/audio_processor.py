from __future__ import annotations

import os
from typing import Any

import librosa
import numpy as np
import soundfile as sf

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None


class AudioProcessor:
    """Extract acoustic features from audio files for downstream analysis."""

    def __init__(self, sample_rate: int = 22050) -> None:
        self.sample_rate = sample_rate

    def load_audio(self, file_path: str) -> tuple[np.ndarray, int]:
        signal, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)
        return signal, sr

    def extract_features(self, file_path: str) -> dict[str, Any]:
        signal, sr = self.load_audio(file_path)
        if len(signal) == 0:
            raise ValueError(f"Audio file {file_path} is empty")

        rms = librosa.feature.rms(y=signal, frame_length=2048, hop_length=512)[0]
        zcr = librosa.feature.zero_crossing_rate(signal)[0]
        spectral_centroid = librosa.feature.spectral_centroid(y=signal, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=signal, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=signal, sr=sr)[0]
        mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
        contrast = librosa.feature.spectral_contrast(y=signal, sr=sr)

        features: dict[str, Any] = {
            "file_name": os.path.basename(file_path),
            "duration_seconds": round(float(librosa.get_duration(y=signal, sr=sr)), 3),
            "rms_mean": float(np.mean(rms)),
            "rms_std": float(np.std(rms)),
            "zcr_mean": float(np.mean(zcr)),
            "zcr_std": float(np.std(zcr)),
            "spectral_centroid_mean": float(np.mean(spectral_centroid)),
            "spectral_centroid_std": float(np.std(spectral_centroid)),
            "spectral_bandwidth_mean": float(np.mean(spectral_bandwidth)),
            "spectral_bandwidth_std": float(np.std(spectral_bandwidth)),
            "spectral_rolloff_mean": float(np.mean(spectral_rolloff)),
            "spectral_rolloff_std": float(np.std(spectral_rolloff)),
        }

        for index in range(mfcc.shape[0]):
            features[f"mfcc_{index+1}_mean"] = float(np.mean(mfcc[index]))
            features[f"mfcc_{index+1}_std"] = float(np.std(mfcc[index]))

        for index in range(contrast.shape[0]):
            features[f"contrast_{index+1}_mean"] = float(np.mean(contrast[index]))

        return features
