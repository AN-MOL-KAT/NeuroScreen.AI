from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except Exception as exc:  # pragma: no cover - fallback for broken environments
    KMeans = None
    StandardScaler = None
    HAS_SKLEARN = False
    SKLEARN_IMPORT_ERROR = exc

try:
    from ..config import logger
except Exception:  # pragma: no cover
    import logging
    logger = logging.getLogger("audio_analysis")

from .audio_processor import AudioProcessor


class AudioClassifier:
    """Describe acoustic patterns without attempting a clinical diagnosis."""

    def __init__(self, output_dir: str, model_dir: str) -> None:
        self.output_dir = output_dir
        self.model_dir = model_dir
        self.processor = AudioProcessor()
        self.scaler = StandardScaler() if StandardScaler is not None else None
        self.model = None
        self.feature_columns: list[str] = []
        self.cluster_name_map: dict[int, str] = {0: "Autism-like", 1: "ADHD-like"}
        self.model_path = os.path.join(model_dir, "audio_kmeans_model.joblib")
        self.metadata_path = os.path.join(model_dir, "audio_model_meta.json")
        if os.path.exists(self.model_path):
            self._load_model()
        elif not HAS_SKLEARN:
            logger.warning("scikit-learn is unavailable; using heuristic audio classification fallback")

    def analyze_file(self, file_path: str) -> dict[str, Any]:
        features = self.processor.extract_features(file_path)
        feature_vector = self._feature_vector_from_record(features)
        prediction = self._predict_using_trained_model(features)
        result = {
            "status": "success",
            "file_name": features["file_name"],
            "predicted_label": "Not determined",
            "acoustic_profile": prediction["acoustic_profile"],
            "confidence": round(float(prediction["confidence"]), 3),
            "reason": prediction["reason"],
            "screening": self._screening_result(),
            "duration_seconds": features["duration_seconds"],
            "rms_mean": round(features["rms_mean"], 4),
            "zcr_mean": round(features["zcr_mean"], 4),
            "spectral_centroid_mean": round(features["spectral_centroid_mean"], 4),
        }
        self._save_json(result)
        return result

    def analyze_directory(self, folder_path: str) -> dict[str, Any]:
        folder = os.path.abspath(folder_path)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Audio folder not found: {folder}")

        audio_files = self._list_audio_files(folder)
        if not audio_files:
            raise ValueError(f"No supported audio files found in {folder}")

        training_summary = self.train_from_directory(folder)
        predictions: list[dict[str, Any]] = []
        for file_path in audio_files:
            features = self.processor.extract_features(file_path)
            prediction = self._predict_using_trained_model(features)
            predictions.append({
                "file_name": os.path.basename(file_path),
                "predicted_label": "Not determined",
                "acoustic_profile": prediction["acoustic_profile"],
                "confidence": round(float(prediction["confidence"]), 3),
                "reason": prediction["reason"],
                "screening": self._screening_result(),
                "duration_seconds": round(features["duration_seconds"], 3),
            })

        summary = {
            "status": "success",
            "folder": folder,
            "files_analyzed": len(audio_files),
            "training_summary": training_summary,
            "predictions": predictions,
            "predicted_distribution": self._distribution(predictions),
        }
        self._save_json(summary, file_name="batch_results.json")
        self._save_csv(predictions)
        logger.info("Analyzed %s audio files from %s", len(audio_files), folder)
        return summary

    def train_from_directory(self, folder_path: str) -> dict[str, Any]:
        folder = os.path.abspath(folder_path)
        audio_files = self._list_audio_files(folder)
        if not audio_files:
            raise ValueError(f"No supported audio files found in {folder}")

        records: list[dict[str, Any]] = []
        for file_path in audio_files:
            features = self.processor.extract_features(file_path)
            records.append(features)

        dataframe = pd.DataFrame(records)
        self.feature_columns = [column for column in dataframe.columns if column not in {"file_name", "duration_seconds"}]
        matrix = dataframe[self.feature_columns].to_numpy(dtype=float)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        if HAS_SKLEARN and StandardScaler is not None and KMeans is not None:
            self.scaler = StandardScaler()
            scaled = self.scaler.fit_transform(matrix)

            self.model = KMeans(n_clusters=2, random_state=42, n_init=10)
            clusters = self.model.fit_predict(scaled)

            cluster_scores = []
            for cluster_id in range(2):
                cluster_points = scaled[clusters == cluster_id]
                if len(cluster_points) == 0:
                    continue
                score = float(np.mean(cluster_points[:, :3]))
                cluster_scores.append((cluster_id, score))
            cluster_scores.sort(key=lambda item: item[1], reverse=True)
            adhd_cluster = cluster_scores[0][0]
            autism_cluster = 1 - adhd_cluster if 1 - adhd_cluster in {0, 1} else (0 if adhd_cluster == 1 else 1)
            self.cluster_name_map = {adhd_cluster: "ADHD-like", autism_cluster: "Autism-like"}

            artifact = {
                "model": self.model,
                "scaler": self.scaler,
                "feature_columns": self.feature_columns,
                "cluster_name_map": self.cluster_name_map,
            }
        else:
            self.scaler = None
            self.model = None
            self.cluster_name_map = {0: "Autism-like", 1: "ADHD-like"}
            artifact = {
                "model": None,
                "scaler": None,
                "feature_columns": self.feature_columns,
                "cluster_name_map": self.cluster_name_map,
            }

        cluster_scores = []
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(artifact, self.model_path)
        with open(self.metadata_path, "w", encoding="utf-8") as handle:
            json.dump({
                "folder": folder,
                "files_trained": len(audio_files),
                "cluster_name_map": self.cluster_name_map,
                "feature_columns": self.feature_columns,
            }, handle, indent=2)

        logger.info("Trained audio classifier on %s files", len(audio_files))
        return {
            "status": "trained",
            "files_trained": len(audio_files),
            "cluster_name_map": self.cluster_name_map,
            "model_path": self.model_path,
            "method": "heuristic-fallback" if not HAS_SKLEARN else "kmeans",
        }

    def _list_audio_files(self, folder: str) -> list[str]:
        return sorted(
            [
                os.path.join(folder, name)
                for name in os.listdir(folder)
                if os.path.isfile(os.path.join(folder, name)) and os.path.splitext(name)[1].lower() in {".wav", ".mp3", ".m4a"}
            ]
        )

    def _load_model(self) -> None:
        if not os.path.exists(self.model_path):
            return
        artifact = joblib.load(self.model_path)
        self.model = artifact.get("model")
        self.scaler = artifact.get("scaler") if HAS_SKLEARN and StandardScaler is not None else None
        self.feature_columns = artifact.get("feature_columns", [])
        self.cluster_name_map = artifact.get("cluster_name_map", {0: "Autism-like", 1: "ADHD-like"})

    def _feature_vector_from_record(self, record: dict[str, Any]) -> np.ndarray:
        feature_names = [
            key for key in record.keys() if key not in {"file_name", "duration_seconds"}
        ]
        values = [float(record[name]) for name in feature_names]
        return np.nan_to_num(np.array(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

    def _predict_using_trained_model(self, features: dict[str, Any]) -> dict[str, Any]:
        vector = self._feature_vector_from_record(features)
        if not HAS_SKLEARN or self.model is None or self.scaler is None:
            return self._predict_from_features(vector)

        if len(self.feature_columns) == 0:
            return self._predict_from_features(vector)

        scaled_vector = self.scaler.transform(vector.reshape(1, -1))
        cluster_id = int(self.model.predict(scaled_vector)[0])
        predicted_label = self.cluster_name_map.get(cluster_id, "Unclear")
        distances = [
            self._distance_to_cluster_centroid(scaled_vector[0], centroid)
            for centroid in self.model.cluster_centers_
        ]
        if np.allclose(distances, 0):
            confidence = 1.0
        else:
            normalized_distances = np.array(distances) / max(float(np.max(distances)), 1e-6)
            exp_scores = np.exp(-normalized_distances)
            total = float(np.sum(exp_scores))
            if total <= 0:
                confidence = 0.5
            else:
                probabilities = exp_scores / total
                confidence = float(probabilities[cluster_id])
        return {
            "acoustic_profile": predicted_label,
            "confidence": round(float(max(0.0, min(1.0, confidence))), 3),
            "reason": self._reason_for_label(features, predicted_label),
        }

    def _predict_from_features(self, feature_vector: np.ndarray) -> dict[str, Any]:
        if HAS_SKLEARN and self.scaler is not None:
            scaled_vector = self.scaler.fit_transform(feature_vector.reshape(1, -1))
            dynamic_score = float(np.mean(scaled_vector[0, :10])) if len(feature_vector) > 0 else 0.0
        else:
            dynamic_score = float(np.mean(feature_vector[:10])) if len(feature_vector) > 0 else 0.0

        label = "Autism-like"
        confidence = 0.6
        reason = "Generic acoustic profile"
        if len(feature_vector) > 0:
            if dynamic_score > 0.2:
                label = "ADHD-like"
                confidence = 0.72
                reason = "Higher acoustic variability and energy shifts"
            else:
                label = "Autism-like"
                confidence = 0.68
                reason = "More stable and less dynamic acoustic profile"
        return {"acoustic_profile": label, "confidence": confidence, "reason": reason}

    def _screening_result(self) -> dict[str, Any]:
        return {
            "status": "not_determined",
            "adhd": "not_determined",
            "autism": "not_determined",
            "message": (
                "This short audio sample cannot diagnose ADHD or autism. "
                "Diagnosis requires a qualified clinician, developmental history, "
                "and assessment across settings."
            ),
            "next_step": "Discuss persistent concerns with a licensed healthcare professional.",
        }

    def _distance_to_cluster_centroid(self, vector: np.ndarray, centroid: np.ndarray) -> float:
        return float(np.linalg.norm(vector - centroid))

    def _reason_for_label(self, features: dict[str, Any], label: str) -> str:
        if label == "ADHD-like":
            return "More dynamic speech energy and spectral variation"
        if label == "Autism-like":
            return "More stable acoustic profile with reduced expressive variability"
        return "Acoustic profile is too uncertain for a confident label"

    def _distribution(self, predictions: list[dict[str, Any]]) -> dict[str, int]:
        distribution: dict[str, int] = {}
        for prediction in predictions:
            profile = prediction["acoustic_profile"]
            distribution[profile] = distribution.get(profile, 0) + 1
        return distribution

    def _save_json(self, payload: dict[str, Any], file_name: str = "prediction.json") -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        output_path = os.path.join(self.output_dir, file_name)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _save_csv(self, predictions: list[dict[str, Any]]) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        output_path = os.path.join(self.output_dir, "batch_results.csv")
        pd.DataFrame(predictions).to_csv(output_path, index=False)
