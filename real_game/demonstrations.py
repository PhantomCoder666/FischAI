"""Train a lightweight action classifier from manually labelled screenshots.

The model predicts labels only. It does not send input to the game or control a client.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

LABEL_TO_ID = {"HOLD": 0, "TAP": 1, "RELEASE": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
IMAGE_SIZE = (64, 64)


def extract_features(frame: np.ndarray) -> np.ndarray:
    """Combine downsampled grayscale/edge features with a compact HSV histogram."""
    if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a non-empty BGR screenshot")
    resized = cv2.resize(frame, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    small_gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small_gray, 50, 150)
    shape_features = np.concatenate((
        small_gray.astype(np.float32).reshape(-1) / 255.0,
        edges.astype(np.float32).reshape(-1) / 255.0,
    ))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    colour_histogram = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4],
                                    [0, 180, 0, 256, 0, 256]).reshape(-1)
    cv2.normalize(colour_histogram, colour_histogram, alpha=1.0, norm_type=cv2.NORM_L1)
    return np.concatenate((shape_features, colour_histogram)).astype(np.float32)


def load_examples(dataset: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Read recorder CSV rows, skipping missing or unreadable image files."""
    labels_file = dataset / "labels.csv"
    if not labels_file.exists():
        raise FileNotFoundError(f"No labels.csv found in {dataset}")
    features: list[np.ndarray] = []
    targets: list[int] = []
    counts = {label: 0 for label in LABEL_TO_ID}
    with labels_file.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("labels.csv must contain image and label columns")
        for row in reader:
            label = str(row.get("label", "")).strip().upper()
            if label not in LABEL_TO_ID:
                continue
            image_path = dataset / str(row.get("image", ""))
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue
            features.append(extract_features(frame))
            targets.append(LABEL_TO_ID[label])
            counts[label] += 1
    if not features:
        raise ValueError("No usable labelled screenshots were found")
    return np.vstack(features), np.asarray(targets, dtype=np.int64), counts


def train(dataset: Path, output: Path) -> int:
    samples, targets, counts = load_examples(dataset)
    if len(samples) < 2:
        raise ValueError("Record at least two labelled screenshots before training")
    if len(np.unique(targets)) < 2:
        raise ValueError("Label examples with at least two different actions before training")
    neighbours = min(3, len(samples))
    payload = {
        "format": 1,
        "algorithm": "numpy-knn-grayscale-edges-hsv",
        "labels": {str(value): label for label, value in LABEL_TO_ID.items()},
        "sample_count": int(len(samples)),
        "neighbours": neighbours,
        "feature_length": int(samples.shape[1]),
        "class_counts": counts,
        "samples": samples.tolist(),
        "targets": targets.tolist(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(output)
    print(f"Trained on {len(samples)} screenshots: {counts}")
    print(f"Saved demonstration classifier to {output}")
    return int(len(samples))


def predict_frame(model_path: Path, frame: np.ndarray) -> tuple[str, float]:
    """Predict a manually defined action label directly from a BGR frame."""
    if not model_path.exists():
        raise FileNotFoundError(f"Demonstration model not found: {model_path}")
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    if payload.get("algorithm") != "numpy-knn-grayscale-edges-hsv":
        raise ValueError("Unsupported demonstration model")
    features = extract_features(frame)
    if features.size != int(payload["feature_length"]):
        raise ValueError("Screenshot feature shape does not match the saved model")
    samples = np.asarray(payload["samples"], dtype=np.float32)
    targets = np.asarray(payload["targets"], dtype=np.int64)
    if samples.ndim != 2 or samples.shape[1] != features.size or len(samples) != len(targets):
        raise ValueError("Saved demonstration samples are malformed")
    distances = np.sum((samples - features.reshape(1, -1)) ** 2, axis=1)
    k = min(int(payload["neighbours"]), len(samples))
    nearest = np.argpartition(distances, k - 1)[:k]
    neighbour_labels = targets[nearest]
    votes = np.bincount(neighbour_labels, minlength=len(LABEL_TO_ID))
    winners = np.flatnonzero(votes == votes.max())
    eligible = nearest[np.isin(neighbour_labels, winners)]
    best_index = int(eligible[np.argmin(distances[eligible])])
    label_id = str(int(targets[best_index]))
    label = payload["labels"].get(label_id)
    if label is None:
        raise ValueError(f"Model returned unknown action ID: {label_id}")
    return label, float(distances[best_index])


def predict(model_path: Path, image_path: Path) -> tuple[str, float]:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read screenshot: {image_path}")
    return predict_frame(model_path, frame)


def main() -> None:
    parser = argparse.ArgumentParser(description="Learn from manually labelled fishing screenshots")
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train", help="train a NumPy k-nearest-neighbour action classifier")
    p_train.add_argument("--dataset", type=Path, default=Path("datasets/fisch_demos"))
    p_train.add_argument("--output", type=Path, default=Path("models/demonstration_knn.json"))
    p_predict = sub.add_parser("predict", help="predict a label for one screenshot")
    p_predict.add_argument("--model", type=Path, default=Path("models/demonstration_knn.json"))
    p_predict.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args.dataset, args.output)
    else:
        label, distance = predict(args.model, args.image)
        print(f"Predicted action: {label} | nearest-neighbour distance: {distance:.4f}")


if __name__ == "__main__":
    main()
