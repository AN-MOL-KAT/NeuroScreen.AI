"""
Audio Analysis Runner for Integrated Diagnostic Pipeline
Extracts audio stream from video, executes 43 acoustic parameter extraction,
frame-level pitch/loudness/activity time-series analysis, Mel-spectrogram generation,
and runs the trained AudioCNN (audio_cnn.pth) + KMeans (audio_kmeans_model.joblib) models.
"""

import os
import json
import subprocess
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import imageio_ffmpeg

from modules.audio.audio_processor import AudioProcessor
from modules.audio.audio_classifier import AudioClassifier
from modules.audio.train_cnn import AudioCNN, CLASS_NAMES, load_mel_spectrogram


def extract_acoustic_analysis(path: Path) -> dict[str, Any]:
    """Frame-level acoustic feature extractor from original dashboard.py."""
    signal, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    signal = signal.mean(axis=1)
    if signal.size == 0:
        raise ValueError("Audio file is empty")
    if sample_rate <= 0:
        raise ValueError("Audio sample rate is invalid")

    frame_length = max(256, int(sample_rate * 0.04))
    hop_length = max(128, int(sample_rate * 0.02))
    frame_count = max(1, 1 + max(0, len(signal) - frame_length) // hop_length)
    pitch_values: list[float] = []
    loudness_values: list[float] = []
    activity_values: list[float] = []
    spectral_centroid_values: list[float] = []
    zero_crossing_values: list[float] = []
    min_lag = max(1, int(sample_rate / 400))
    max_lag = max(min_lag + 1, int(sample_rate / 80))

    for index in range(frame_count):
        start = index * hop_length
        frame = signal[start : start + frame_length]
        if len(frame) < frame_length:
            frame = torch.nn.functional.pad(
                torch.from_numpy(frame),
                (0, frame_length - len(frame)),
            ).numpy()
        frame = frame - float(frame.mean())
        rms = float((np.mean(frame**2) + 1e-10) ** 0.5)
        loudness_values.append(20.0 * float(np.log10(rms + 1e-8)))
        windowed = frame * np.hanning(len(frame))
        spectrum = np.abs(np.fft.rfft(windowed))
        frequencies = np.fft.rfftfreq(len(frame), 1.0 / sample_rate)
        spectrum_total = float(np.sum(spectrum))
        spectral_centroid_values.append(
            float(np.sum(frequencies * spectrum) / spectrum_total)
            if spectrum_total > 0 else 0.0
        )
        zero_crossing_values.append(
            float(np.mean(np.abs(np.diff(np.signbit(frame)))))
        )
        active = rms >= max(0.008, float(np.percentile(np.abs(signal), 65)) * 0.18)
        activity_values.append(1.0 if active else 0.0)
        if not active:
            pitch_values.append(0.0)
            continue
        autocorrelation = np.correlate(frame, frame, mode="full")[frame_length - 1 :]
        search = autocorrelation[min_lag:max_lag]
        if len(search) == 0 or float(np.max(search)) <= 0:
            pitch_values.append(0.0)
            continue
        peak_index = int(np.argmax(search)) + min_lag
        pitch_values.append(float(sample_rate / peak_index))

    active_pitches = [value for value in pitch_values if value > 0]
    pause_ratio = 1.0 - float(np.mean(activity_values))
    pitch_median = float(np.median(active_pitches)) if active_pitches else 0.0
    loudness_median = float(np.median(loudness_values))
    spectral_centroid_median = float(np.median(spectral_centroid_values))
    zero_crossing_median = float(np.median(zero_crossing_values))

    def level(value: float, low: float, high: float) -> str:
        if value < low:
            return "Low"
        if value > high:
            return "High"
        return "Typical"

    return {
        "pitch": {
            "label": level(pitch_median, 130.0, 250.0) if pitch_median else "Not detected",
            "value": pitch_median,
            "unit": "Hz",
            "series": pitch_values,
        },
        "loudness": {
            "label": level(loudness_median, -35.0, -15.0),
            "value": loudness_median,
            "unit": "dBFS",
            "series": loudness_values,
        },
        "speech_activity": {
            "label": f"{(1.0 - pause_ratio) * 100.0:.0f}% active",
            "value": 1.0 - pause_ratio,
            "unit": "voice activity",
            "series": activity_values,
        },
        "spectral_centroid": {
            "label": level(spectral_centroid_median, 1200.0, 2800.0),
            "value": spectral_centroid_median,
            "unit": "Hz",
            "series": spectral_centroid_values,
        },
        "zero_crossing_rate": {
            "label": level(zero_crossing_median, 0.04, 0.14),
            "value": zero_crossing_median,
            "unit": "rate",
            "series": zero_crossing_values,
        },
        "pause_ratio": pause_ratio,
    }


class AudioAnalysisRunner:
    """Reusable Audio Analysis Runner coordinating feature extraction, CNN inference, and acoustic profiling."""

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir) if output_dir else Path("outputs") / "audio"
        self.features_dir = self.output_dir / "features"
        self.graphs_dir = self.output_dir / "graphs"
        self.features_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)

        self.processor = AudioProcessor(sample_rate=22050)
        self.models_dir = Path(__file__).parent / "models"
        self.cnn_model_path = self.models_dir / "audio_cnn.pth"

        # Load CNN if available
        self.cnn_model = None
        self.cnn_class_names = list(CLASS_NAMES)
        if self.cnn_model_path.exists():
            try:
                checkpoint = torch.load(str(self.cnn_model_path), map_location="cpu", weights_only=True)
                self.cnn_class_names = checkpoint.get("class_names", list(CLASS_NAMES))
                self.cnn_model = AudioCNN(class_count=len(self.cnn_class_names))
                self.cnn_model.load_state_dict(checkpoint["state_dict"])
                self.cnn_model.eval()
            except Exception as e:
                print(f"[AudioRunner Warning] Failed to load CNN model: {e}")

        # Load KMeans Classifier
        self.kmeans_classifier = AudioClassifier(
            output_dir=str(self.output_dir),
            model_dir=str(self.models_dir)
        )

    def extract_audio_from_video(self, video_path: str, output_wav: Path) -> bool:
        """Extracts mono 16kHz audio from a video using the imageio_ffmpeg binary."""
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            str(output_wav)
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return output_wav.exists() and output_wav.stat().st_size > 1000

    def _unverified_result(self, reason: str, stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Returns structured payload designating audio as unverified."""
        return {
            "audio_present": False,
            "verification_status": "Unverified (No Audio)",
            "message": reason,
            "signal_stats": stats or {},
            "acoustic_43_features": {},
            "time_series_metrics": {},
            "model_prediction": {
                "predicted_class": "Unverified (No Audio)",
                "confidence": 0.0,
                "confidence_pct": 0.0,
                "probabilities": {
                    "ADHD_like": 0.0,
                    "Autism_like": 0.0,
                    "Normal": 0.0
                }
            },
            "kmeans_prediction": {
                "acoustic_profile": "Unverified (No Audio)",
                "confidence": 0.0
            },
            "graphs": {}
        }

    def run(self, video_or_audio_path: str) -> Dict[str, Any]:
        """Runs the complete audio analysis pipeline."""
        src_path = Path(video_or_audio_path).resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Input file not found: {src_path}")

        extracted_wav = self.output_dir / "extracted_audio.wav"
        is_audio_file = src_path.suffix.lower() in [".wav", ".mp3", ".m4a", ".flac", ".ogg"]

        if is_audio_file:
            audio_path = src_path
            has_audio = True
        else:
            has_audio = self.extract_audio_from_video(str(src_path), extracted_wav)
            audio_path = extracted_wav if has_audio else None

        if not has_audio or audio_path is None or not audio_path.exists():
            return self._unverified_result("No audio track detected in input video.")

        # Silence and acoustic validity check
        try:
            sig, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            sig_mono = sig.mean(axis=1)
            duration = float(len(sig_mono) / sr) if sr > 0 else 0.0
            max_amp = float(np.max(np.abs(sig_mono))) if len(sig_mono) > 0 else 0.0
            rms = float(np.sqrt(np.mean(sig_mono**2))) if len(sig_mono) > 0 else 0.0

            stats = {
                "duration_s": round(duration, 2),
                "peak_amplitude": round(max_amp, 6),
                "rms_energy": round(rms, 6)
            }

            if duration < 0.5:
                return self._unverified_result(
                    f"Audio track duration ({duration:.2f}s) is too short for reliable acoustic analysis.",
                    stats
                )

            # Silence threshold: peak amplitude < 0.002 or RMS < 0.0002 (~ -74 dBFS)
            if max_amp < 0.002 or rms < 0.0002:
                return self._unverified_result(
                    f"Audio track is silent or below audible threshold (Peak Amp: {max_amp:.6f}, RMS: {rms:.6f}). No vocal signal detected.",
                    stats
                )
        except Exception as e:
            return self._unverified_result(f"Failed to decode audio stream: {str(e)}")

        # 1. Extract 43 Librosa Acoustic Features
        acoustic_43 = self.processor.extract_features(str(audio_path))

        # 2. Extract Frame-Level Acoustic Analysis (Pitch, Loudness, Speech Activity, Centroid, ZCR)
        acoustic_time_series = extract_acoustic_analysis(audio_path)

        # 3. Extract Mel-Spectrogram (64, 500)
        mel_spec = load_mel_spectrogram(audio_path)

        # 4. Run PyTorch AudioCNN Model Prediction
        cnn_result = {
            "predicted_class": "Not determined",
            "confidence": 0.0,
            "probabilities": {name: 0.0 for name in self.cnn_class_names}
        }
        if self.cnn_model is not None:
            try:
                features_tensor = torch.from_numpy(mel_spec[None, None, :, :])
                with torch.inference_mode():
                    logits = self.cnn_model(features_tensor)
                    probs = torch.softmax(logits, dim=1)[0].tolist()
                top_idx = int(np.argmax(probs))
                cnn_result = {
                    "predicted_class": self.cnn_class_names[top_idx],
                    "confidence": round(float(probs[top_idx]), 4),
                    "probabilities": {
                        name: round(float(p) * 100.0, 2)
                        for name, p in zip(self.cnn_class_names, probs)
                    }
                }
            except Exception as e:
                print(f"[AudioRunner Warning] CNN inference error: {e}")

        # 5. Run KMeans AudioClassifier Prediction
        kmeans_result = {}
        try:
            kmeans_pred = self.kmeans_classifier._predict_using_trained_model(acoustic_43)
            conf = float(kmeans_pred.get("confidence", 0.0))
            acoustic_prof = kmeans_pred.get("acoustic_profile", "Normal")
            # 3-category mapping from analyze_voice_batch.py
            if conf < 0.52:
                final_kmeans_label = "Normal"
            elif acoustic_prof in ["ADHD-like", "Autism-like"]:
                final_kmeans_label = acoustic_prof
            else:
                final_kmeans_label = "Normal"

            kmeans_result = {
                "acoustic_profile": acoustic_prof,
                "confidence": conf,
                "reason": kmeans_pred.get("reason", ""),
                "three_category_label": final_kmeans_label
            }
        except Exception as e:
            print(f"[AudioRunner Warning] KMeans inference error: {e}")

        # 6. Generate Data-Driven Graphs
        graph_paths = self._generate_graphs(mel_spec, acoustic_time_series)

        # 7. Save to JSON and CSV
        features_json_path = self.features_dir / "audio_features.json"
        features_csv_path = self.features_dir / "audio_features.csv"

        with open(features_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "audio_present": True,
                "acoustic_43_features": acoustic_43,
                "time_series_summary": {
                    k: {sub_k: v[sub_k] for sub_k in ["value", "label", "unit"] if sub_k in v}
                    for k, v in acoustic_time_series.items() if isinstance(v, dict)
                },
                "cnn_prediction": cnn_result,
                "kmeans_prediction": kmeans_result,
                "graph_paths": {k: str(v) for k, v in graph_paths.items()}
            }, f, indent=2)

        # Flatten for CSV export
        scalar_export = {**{f"acoustic_{k}": v for k, v in acoustic_43.items() if isinstance(v, (int, float))}}
        for metric_name, metric_data in acoustic_time_series.items():
            if isinstance(metric_data, dict) and "value" in metric_data:
                scalar_export[f"ts_{metric_name}_median"] = metric_data["value"]
        pd.DataFrame([scalar_export]).to_csv(features_csv_path, index=False)

        return {
            "audio_present": True,
            "verification_status": "Verified",
            "audio_file": str(audio_path),
            "signal_stats": stats,
            "acoustic_43_features": acoustic_43,
            "time_series_metrics": acoustic_time_series,
            "mel_spectrogram_shape": list(mel_spec.shape),
            "model_prediction": cnn_result,
            "kmeans_prediction": kmeans_result,
            "graphs": graph_paths,
            "features_json": str(features_json_path),
            "features_csv": str(features_csv_path)
        }

    def _generate_graphs(self, mel_spec: np.ndarray, time_series: Dict[str, Any]) -> Dict[str, str]:
        """Generates all real acoustic graphs directly from the extracted data."""
        graph_paths = {}

        # Graph 1: Mel-Spectrogram
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.imshow(mel_spec, aspect="auto", origin="lower", cmap="magma", extent=[0, 8, 0, 64])
        fig.colorbar(im, ax=ax, label="Normalized dB")
        ax.set_title("Audio Mel-Power Spectrogram (Hann STFT, 64 Bins)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Mel Frequency Bin")
        plt.tight_layout()
        mel_path = self.graphs_dir / "mel_spectrogram.png"
        fig.savefig(mel_path, dpi=150)
        plt.close(fig)
        graph_paths["mel_spectrogram"] = str(mel_path)

        # Graph 2: Pitch Contour Over Time
        pitch_series = time_series.get("pitch", {}).get("series", [])
        if pitch_series:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            time_axis = np.linspace(0, len(pitch_series) * 0.02, len(pitch_series))
            pitch_arr = np.array(pitch_series)
            # Plot only active pitch points to avoid zero-drop artifacts
            voiced = pitch_arr > 0
            ax.plot(time_axis[voiced], pitch_arr[voiced], color="#9c27b0", marker=".", markersize=3, linestyle="None", label="Detected Pitch")
            ax.axhline(time_series["pitch"]["value"], color="#e91e63", linestyle="--", label=f"Median: {time_series['pitch']['value']:.1f} Hz")
            ax.set_title("Speech Fundamental Frequency (Pitch Contour)", fontsize=12, fontweight="bold")
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Pitch (Hz)")
            ax.set_ylim(bottom=50, top=450)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper right")
            plt.tight_layout()
            pitch_path = self.graphs_dir / "pitch_contour.png"
            fig.savefig(pitch_path, dpi=150)
            plt.close(fig)
            graph_paths["pitch_contour"] = str(pitch_path)

        # Graph 3: Loudness Envelope (dBFS)
        loudness_series = time_series.get("loudness", {}).get("series", [])
        if loudness_series:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            time_axis = np.linspace(0, len(loudness_series) * 0.02, len(loudness_series))
            ax.plot(time_axis, loudness_series, color="#ff5722", linewidth=1.5, label="Loudness (dBFS)")
            ax.axhline(time_series["loudness"]["value"], color="#bf360c", linestyle="--", label=f"Median: {time_series['loudness']['value']:.1f} dBFS")
            ax.set_title("Acoustic Loudness Envelope Over Time", fontsize=12, fontweight="bold")
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Loudness (dBFS)")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="lower right")
            plt.tight_layout()
            loudness_path = self.graphs_dir / "loudness_envelope.png"
            fig.savefig(loudness_path, dpi=150)
            plt.close(fig)
            graph_paths["loudness_envelope"] = str(loudness_path)

        # Graph 4: Voice Speech Activity Timeline
        activity_series = time_series.get("speech_activity", {}).get("series", [])
        if activity_series:
            fig, ax = plt.subplots(figsize=(8, 2.8))
            time_axis = np.linspace(0, len(activity_series) * 0.02, len(activity_series))
            ax.fill_between(time_axis, activity_series, color="#4caf50", step="pre", alpha=0.4, label="Active Voice Frame")
            ax.plot(time_axis, activity_series, color="#2e7d32", drawstyle="steps-pre", linewidth=1.5)
            ax.set_title(f"Voice Activity Detection ({time_series['speech_activity']['label']})", fontsize=12, fontweight="bold")
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Activity (1=Voice, 0=Pause)")
            ax.set_yticks([0, 1])
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper right")
            plt.tight_layout()
            activity_path = self.graphs_dir / "speech_activity.png"
            fig.savefig(activity_path, dpi=150)
            plt.close(fig)
            graph_paths["speech_activity"] = str(activity_path)

        # Graph 5: Spectral Centroid Over Time
        centroid_series = time_series.get("spectral_centroid", {}).get("series", [])
        if centroid_series:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            time_axis = np.linspace(0, len(centroid_series) * 0.02, len(centroid_series))
            ax.plot(time_axis, centroid_series, color="#00bcd4", linewidth=1.5, label="Centroid (Hz)")
            ax.set_title("Spectral Centroid Trajectory", fontsize=12, fontweight="bold")
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Frequency (Hz)")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper right")
            plt.tight_layout()
            centroid_path = self.graphs_dir / "spectral_centroid.png"
            fig.savefig(centroid_path, dpi=150)
            plt.close(fig)
            graph_paths["spectral_centroid"] = str(centroid_path)

        # Graph 6: Zero-Crossing Rate Over Time
        zcr_series = time_series.get("zero_crossing_rate", {}).get("series", [])
        if zcr_series:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            time_axis = np.linspace(0, len(zcr_series) * 0.02, len(zcr_series))
            ax.plot(time_axis, zcr_series, color="#607d8b", linewidth=1.5, label="ZCR")
            ax.set_title("Zero-Crossing Rate Dynamic", fontsize=12, fontweight="bold")
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Rate")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper right")
            plt.tight_layout()
            zcr_path = self.graphs_dir / "zero_crossing_rate.png"
            fig.savefig(zcr_path, dpi=150)
            plt.close(fig)
            graph_paths["zero_crossing_rate"] = str(zcr_path)

        return graph_paths
