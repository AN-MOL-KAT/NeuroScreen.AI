from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from scipy.signal import resample_poly, stft
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


CLASS_NAMES = ("ADHD_like", "Autism_like", "Normal")
SAMPLE_RATE = 16_000
N_MELS = 64
MAX_DURATION_SECONDS = 8
MAX_FRAMES = 500
BATCH_SIZE = 8


class AudioCNN(nn.Module):
    def __init__(self, class_count: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(64, class_count),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def load_mel_spectrogram(path: Path) -> np.ndarray:
    signal, source_rate = sf.read(
        path,
        dtype="float32",
        always_2d=True,
    )
    signal = signal[: int(source_rate * MAX_DURATION_SECONDS)].mean(axis=1)
    if signal.size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    if source_rate != SAMPLE_RATE:
        divisor = math.gcd(source_rate, SAMPLE_RATE)
        signal = resample_poly(
            signal,
            SAMPLE_RATE // divisor,
            source_rate // divisor,
        )

    _, _, spectrum = stft(
        signal,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=1024,
        noverlap=768,
        nfft=1024,
        boundary="zeros",
        padded=True,
    )
    power_spectrum = np.abs(spectrum) ** 2
    frequencies = np.fft.rfftfreq(1024, d=1 / SAMPLE_RATE)
    mel_min = 2595.0 * np.log10(1.0)
    mel_max = 2595.0 * np.log10(1.0 + (SAMPLE_RATE / 2) / 700.0)
    mel_points = np.linspace(mel_min, mel_max, N_MELS + 2)
    hz_points = 700.0 * (10 ** (mel_points / 2595.0) - 1.0)
    filter_bank = np.zeros((N_MELS, len(frequencies)), dtype=np.float32)
    for index in range(N_MELS):
        left, center, right = hz_points[index : index + 3]
        filter_bank[index] = np.maximum(
            0.0,
            np.minimum(
                (frequencies - left) / max(center - left, 1e-12),
                (right - frequencies) / max(right - center, 1e-12),
            ),
        )

    mel_power = filter_bank @ power_spectrum
    mel_db = 10.0 * np.log10(np.maximum(mel_power, 1e-10))
    mel_db -= np.max(mel_db)
    mel_db = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0)
    if mel_db.shape[1] < MAX_FRAMES:
        mel_db = np.pad(
            mel_db,
            ((0, 0), (0, MAX_FRAMES - mel_db.shape[1])),
        )
    return mel_db[:, :MAX_FRAMES].astype(np.float32, copy=False)


def load_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    paths: list[Path] = []
    targets: list[int] = []
    class_counts: dict[str, int] = {}

    for class_index, class_name in enumerate(CLASS_NAMES):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing labeled class folder: {class_dir}")
        class_files = sorted(
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".wav"
        )
        if len(class_files) < 5:
            raise ValueError(
                f"{class_name} has {len(class_files)} WAV files; at least 5 are "
                "needed for a stratified train/validation/test split."
            )
        paths.extend(class_files)
        targets.extend([class_index] * len(class_files))
        class_counts[class_name] = len(class_files)

    features = np.stack([load_mel_spectrogram(path) for path in paths])
    return features[:, np.newaxis, :, :], np.asarray(targets), list(paths)


def make_loader(
    features: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(features[indices]),
        torch.from_numpy(targets[indices]).long(),
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def evaluate(
    model: AudioCNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, list[int], list[int]]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    actual: list[int] = []
    predicted: list[int] = []
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            targets = targets.to(device)
            logits = model(features)
            total_loss += float(loss_fn(logits, targets).item()) * len(targets)
            actual.extend(targets.cpu().tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
    return total_loss / len(actual), actual, predicted


def train(
    data_dir: Path,
    model_path: Path,
    report_path: Path,
    epochs: int,
    patience: int,
) -> dict[str, Any]:
    features, targets, paths = load_dataset(data_dir)
    indices = np.arange(len(targets))
    train_validation_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=targets,
    )
    train_indices, validation_indices = train_test_split(
        train_validation_indices,
        test_size=0.2,
        random_state=42,
        stratify=targets[train_validation_indices],
    )

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioCNN(len(CLASS_NAMES)).to(device)
    class_counts = np.bincount(targets[train_indices], minlength=len(CLASS_NAMES))
    class_weights = len(train_indices) / (
        len(CLASS_NAMES) * np.maximum(class_counts, 1)
    )
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
    train_loader = make_loader(features, targets, train_indices, shuffle=True)
    train_evaluation_loader = make_loader(
        features, targets, train_indices, shuffle=False
    )
    validation_loader = make_loader(
        features, targets, validation_indices, shuffle=False
    )
    test_loader = make_loader(features, targets, test_indices, shuffle=False)

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    epochs_run = 0
    epoch_history: list[dict[str, float | int]] = []

    for epoch in range(epochs):
        model.train()
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_features), batch_targets)
            loss.backward()
            optimizer.step()

        train_loss, train_actual, train_predicted = evaluate(
            model, train_evaluation_loader, device
        )
        validation_loss, validation_actual, validation_predicted = evaluate(
            model, validation_loader, device
        )
        train_accuracy = float(np.mean(np.asarray(train_actual) == train_predicted))
        validation_accuracy = float(
            np.mean(np.asarray(validation_actual) == validation_predicted)
        )
        epochs_run = epoch + 1
        epoch_history.append({
            "epoch": epochs_run,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })
        print(
            f"Epoch {epochs_run}/{epochs} - "
            f"train accuracy: {train_accuracy:.4f} - "
            f"validation accuracy: {validation_accuracy:.4f} - "
            f"validation loss: {validation_loss:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("CNN training did not produce a valid model.")
    model.load_state_dict(best_state)
    test_loss, actual, predicted = evaluate(model, test_loader, device)
    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(CLASS_NAMES))),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    confusion = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(CLASS_NAMES))),
    ).tolist()
    split_class_counts = {
        split_name: {
            class_name: int(np.sum(targets[split_indices] == class_index))
            for class_index, class_name in enumerate(CLASS_NAMES)
        }
        for split_name, split_indices in (
            ("train", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        )
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "class_names": list(CLASS_NAMES),
            "sample_rate": SAMPLE_RATE,
            "n_mels": N_MELS,
            "max_duration_seconds": MAX_DURATION_SECONDS,
            "max_frames": MAX_FRAMES,
        },
        model_path,
    )
    result: dict[str, Any] = {
        "purpose": "Experimental research only; not a clinical diagnostic tool.",
        "data_dir": str(data_dir.resolve()),
        "class_counts": {
            class_name: int(np.sum(targets == index))
            for index, class_name in enumerate(CLASS_NAMES)
        },
        "split_counts": {
            "train": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
        },
        "split_class_counts": split_class_counts,
        "split_files": {
            split_name: [Path(paths[index]).name for index in split_indices]
            for split_name, split_indices in (
                ("train", train_indices),
                ("validation", validation_indices),
                ("test", test_indices),
            )
        },
        "training_config": {
            "max_epochs": epochs,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "weight_decay": 0.001,
            "loss": "class-weighted cross-entropy",
            "class_weights": class_weights.tolist(),
            "early_stopping_patience": patience,
            "augmentation": False,
            "epoch_history": epoch_history,
        },
        "preprocessing": {
            "sample_rate": SAMPLE_RATE,
            "mono": True,
            "max_duration_seconds": MAX_DURATION_SECONDS,
            "spectrogram": "64-bin mel power spectrogram from Hann-window STFT",
            "n_fft": 1024,
            "hop_length": 256,
            "max_frames": MAX_FRAMES,
            "normalization": "dB relative to each clip maximum, clipped to 80 dB and scaled to [0, 1]",
        },
        "test_loss": test_loss,
        "test_metrics": report,
        "test_confusion_matrix": confusion,
        "class_order": list(CLASS_NAMES),
        "epochs_run": epochs_run,
        "device": str(device),
        "model_path": str(model_path.resolve()),
        "test_files": [Path(paths[index]).name for index in test_indices],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train an experimental CNN on labeled child-audio folders."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_dir / "audio_analysis" / "data" / "labeled",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=project_dir / "audio_analysis" / "models" / "audio_cnn.pth",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=project_dir / "audio_analysis" / "outputs" / "cnn_training_report.json",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("--epochs and --patience must be positive integers.")

    result = train(
        args.data_dir,
        args.model_output,
        args.report_output,
        args.epochs,
        args.patience,
    )
    print(f"Saved CNN model: {result['model_path']}")
    print(f"Saved test report: {args.report_output.resolve()}")
    print("Experimental only; do not use this model to diagnose a child.")


if __name__ == "__main__":
    main()
