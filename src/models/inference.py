from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat, whosmat

from src.config.settings import get_settings
from src.features.signal_processing import (
    DEFAULT_SAMPLE_RATE_HZ,
    FEATURE_COLUMNS,
    WINDOW_SIZE,
    compute_feature_frame,
    validate_signal,
    window_signal,
)
from src.models.modeling import INT_TO_CLASS


MODEL_FILE = "predictive_maintenance_pipeline_v3.joblib"
METADATA_FILE = "predictive_maintenance_metadata_v3.json"
MAX_SIGNAL_POINTS = 1_000_000
CLASS_DISPLAY_LABELS = {
    "normal": "Fonctionnement normal",
    "inner_race": "Défaut de bague interne",
    "outer_race": "Défaut de bague externe",
    "ball": "Défaut de bille",
}


@dataclass(frozen=True)
class ModelBundle:
    pipeline: object
    metadata: dict[str, object]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_bundle(model_dir: Path | None = None) -> ModelBundle:
    directory = model_dir or get_settings().model_dir
    metadata_path = directory / METADATA_FILE
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadonnees du modele absentes: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("feature_columns") != list(FEATURE_COLUMNS):
        raise ValueError("La liste des features du modele est incompatible avec le pipeline courant.")
    if int(metadata.get("window_size", 0)) != WINDOW_SIZE:
        raise ValueError("La taille de fenetre du modele est incompatible.")
    model_path = directory / str(metadata.get("model_file", ""))
    if not model_path.is_file():
        raise FileNotFoundError(f"Modele absent: {model_path}")
    if sha256_file(model_path) != metadata.get("model_sha256"):
        raise ValueError("L'empreinte du modele ne correspond pas aux metadonnees.")
    pipeline = joblib.load(model_path)
    if not hasattr(pipeline, "predict") or not hasattr(pipeline, "predict_proba"):
        raise TypeError("L'artefact ne fournit pas les interfaces de prediction attendues.")
    return ModelBundle(pipeline=pipeline, metadata=metadata)


def _sample_rate_from_csv(frame: pd.DataFrame) -> float | None:
    if "sample_rate_hz" not in frame.columns:
        return None
    rates = pd.to_numeric(frame["sample_rate_hz"], errors="raise").dropna().unique()
    if rates.size != 1 or float(rates[0]) <= 0:
        raise ValueError("La colonne sample_rate_hz doit contenir une unique valeur positive.")
    return float(rates[0])


def load_signal_bytes(
    filename: str,
    content: bytes,
    *,
    sample_rate_hz: float | None = None,
    max_points: int = MAX_SIGNAL_POINTS,
) -> tuple[np.ndarray, float, str]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        try:
            frame = pd.read_csv(io.BytesIO(content), nrows=max_points + 1)
        except Exception as exc:
            raise ValueError("Le fichier CSV est illisible.") from exc
        if "amplitude" not in frame.columns:
            raise ValueError("Le CSV doit contenir une colonne amplitude.")
        try:
            signal = pd.to_numeric(frame["amplitude"], errors="raise").to_numpy(dtype=np.float64)
        except Exception as exc:
            raise ValueError("La colonne amplitude doit etre entierement numerique.") from exc
        csv_rate = _sample_rate_from_csv(frame)
        effective_rate = sample_rate_hz if sample_rate_hz is not None else csv_rate
        source_format = "csv"
    elif suffix == ".mat":
        try:
            variables = whosmat(io.BytesIO(content))
        except Exception as exc:
            raise ValueError("Le fichier MAT est illisible.") from exc
        keys = [name for name, _shape, _kind in variables if name.endswith("_DE_time")]
        if len(keys) != 1:
            raise ValueError("Le MAT doit contenir exactement un canal *_DE_time.")
        selected_shape = next(shape for name, shape, _kind in variables if name == keys[0])
        if int(np.prod(selected_shape)) > max_points:
            raise ValueError(f"Le signal depasse la limite de {max_points} points.")
        try:
            mat_data = loadmat(io.BytesIO(content), variable_names=keys)
        except Exception as exc:
            raise ValueError("Le canal MAT est illisible.") from exc
        signal = np.asarray(mat_data[keys[0]]).reshape(-1)
        effective_rate = sample_rate_hz
        source_format = "mat"
    else:
        raise ValueError("Formats autorises: .csv et .mat.")

    rate = float(effective_rate or DEFAULT_SAMPLE_RATE_HZ)
    if rate <= 0:
        raise ValueError("La frequence d'echantillonnage doit etre positive.")
    return validate_signal(signal, max_points=max_points), rate, source_format


def predict_signal(bundle: ModelBundle, signal: np.ndarray, sample_rate_hz: float) -> dict[str, object]:
    values = validate_signal(signal, max_points=MAX_SIGNAL_POINTS)
    windowed = window_signal(values)
    features = compute_feature_frame(windowed.windows, sample_rate_hz)
    probabilities = np.asarray(bundle.pipeline.predict_proba(features))
    model_classes = [int(value) for value in bundle.pipeline.classes_]
    mean_probabilities = probabilities.mean(axis=0)
    best_position = int(np.argmax(mean_probabilities))
    sorted_probabilities = np.sort(mean_probabilities)[::-1]
    score_margin = float(sorted_probabilities[0] - sorted_probabilities[1])
    predicted_int = model_classes[best_position]
    predicted_label = INT_TO_CLASS[predicted_int]
    window_predictions = np.asarray(bundle.pipeline.predict(features), dtype=int)
    distribution = {
        INT_TO_CLASS[class_id]: int((window_predictions == class_id).sum())
        for class_id in model_classes
    }
    distribution_percentages = {
        label: float(count / windowed.windows.shape[0])
        for label, count in distribution.items()
    }

    def finite_feature_mean(column: str) -> float | None:
        values_for_feature = features[column].to_numpy(dtype=float)
        finite_values = values_for_feature[np.isfinite(values_for_feature)]
        return float(finite_values.mean()) if finite_values.size else None

    indicators = {
        "rms": finite_feature_mean("rms"),
        "std": finite_feature_mean("std"),
        "peak_to_peak": finite_feature_mean("peak_to_peak"),
        "kurtosis": finite_feature_mean("kurtosis"),
        "dominant_frequency_hz": finite_feature_mean("dominant_frequency"),
    }
    warnings: list[str] = []
    if windowed.trailing_points:
        warnings.append(
            f"{windowed.trailing_points} points finaux incomplets n'ont pas ete analyses."
        )
    return {
        "model_version": bundle.metadata["model_version"],
        "predicted_label": predicted_label,
        "predicted_display_label": CLASS_DISPLAY_LABELS[predicted_label],
        "confidence": float(mean_probabilities[best_position]),
        "score": float(mean_probabilities[best_position]),
        "score_margin": score_margin,
        "class_probabilities": {
            INT_TO_CLASS[class_id]: float(mean_probabilities[position])
            for position, class_id in enumerate(model_classes)
        },
        "class_scores": {
            INT_TO_CLASS[class_id]: float(mean_probabilities[position])
            for position, class_id in enumerate(model_classes)
        },
        "class_display_labels": {
            INT_TO_CLASS[class_id]: CLASS_DISPLAY_LABELS[INT_TO_CLASS[class_id]]
            for class_id in model_classes
        },
        "window_distribution": distribution,
        "window_distribution_percentages": distribution_percentages,
        "signal_indicators": indicators,
        "window_count": int(windowed.windows.shape[0]),
        "sample_count": int(values.size),
        "sample_rate_hz": float(sample_rate_hz),
        "signal_duration_seconds": float(values.size / sample_rate_hz),
        "warnings": warnings,
    }
