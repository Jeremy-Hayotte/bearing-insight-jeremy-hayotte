from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew


WINDOW_SIZE = 2048
OVERLAP_RATIO = 0.5
STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP_RATIO))
DEFAULT_SAMPLE_RATE_HZ = 12000.0
SAMPLE_PREFIX = "sample_"
PEAK_COUNT = 5
BAND_RANGES_HZ = (
    (0, 600),
    (600, 1200),
    (1200, 2400),
    (2400, 3600),
    (3600, 6000),
)

TEMPORAL_FEATURES = (
    "mean",
    "std",
    "rms",
    "energy",
    "max",
    "min",
    "peak_to_peak",
    "skewness",
    "kurtosis",
)
FREQUENCY_FEATURES = (
    "spectral_energy",
    "dominant_frequency",
    "dominant_amplitude",
    *(f"band_energy_{start}_{end}hz" for start, end in BAND_RANGES_HZ),
    *(name for index in range(1, PEAK_COUNT + 1) for name in (
        f"peak_{index}_amplitude",
        f"peak_{index}_frequency",
    )),
)
FEATURE_COLUMNS = (*TEMPORAL_FEATURES, *FREQUENCY_FEATURES)


@dataclass(frozen=True)
class WindowingResult:
    windows: np.ndarray
    trailing_points: int


def validate_signal(signal: np.ndarray, *, max_points: int | None = None) -> np.ndarray:
    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    if values.size < WINDOW_SIZE:
        raise ValueError(f"Le signal doit contenir au moins {WINDOW_SIZE} points.")
    if max_points is not None and values.size > max_points:
        raise ValueError(f"Le signal depasse la limite de {max_points} points.")
    if not np.isfinite(values).all():
        raise ValueError("Le signal contient des valeurs manquantes ou non finies.")
    return values


def window_signal(
    signal: np.ndarray,
    *,
    window_size: int = WINDOW_SIZE,
    step_size: int = STEP_SIZE,
) -> WindowingResult:
    values = np.asarray(signal)
    if values.size < window_size:
        return WindowingResult(
            windows=np.empty((0, window_size), dtype=np.float32),
            trailing_points=int(values.size),
        )
    windows = sliding_window_view(values, window_size)[::step_size]
    used_end = (windows.shape[0] - 1) * step_size + window_size
    return WindowingResult(
        windows=np.asarray(windows, dtype=np.float32),
        trailing_points=int(values.size - used_end),
    )


def compute_temporal_features(samples: np.ndarray) -> pd.DataFrame:
    mean_values = samples.mean(axis=1)
    std_values = samples.std(axis=1)
    rms_values = np.sqrt(np.mean(np.square(samples), axis=1))
    energy_values = np.sum(np.square(samples), axis=1)
    max_values = samples.max(axis=1)
    min_values = samples.min(axis=1)
    return pd.DataFrame(
        {
            "mean": mean_values,
            "std": std_values,
            "rms": rms_values,
            "energy": energy_values,
            "max": max_values,
            "min": min_values,
            "peak_to_peak": max_values - min_values,
            "skewness": skew(samples, axis=1, bias=False),
            "kurtosis": kurtosis(samples, axis=1, fisher=True, bias=False),
        }
    )


def compute_frequency_features(samples: np.ndarray, sample_rate_hz: float) -> pd.DataFrame:
    if sample_rate_hz <= 0:
        raise ValueError("La frequence d'echantillonnage doit etre positive.")
    fft_values = np.fft.rfft(samples, axis=1)
    magnitude = np.abs(fft_values)
    frequencies = np.fft.rfftfreq(samples.shape[1], d=1.0 / sample_rate_hz)
    dominant_index = np.argmax(magnitude[:, 1:], axis=1) + 1

    result: dict[str, np.ndarray] = {
        "spectral_energy": np.sum(np.square(magnitude), axis=1),
        "dominant_frequency": frequencies[dominant_index],
        "dominant_amplitude": magnitude[np.arange(magnitude.shape[0]), dominant_index],
    }
    for start_hz, end_hz in BAND_RANGES_HZ:
        mask = (frequencies >= start_hz) & (frequencies < end_hz)
        result[f"band_energy_{start_hz}_{end_hz}hz"] = np.sum(
            np.square(magnitude[:, mask]), axis=1
        )

    peak_amplitudes = np.zeros((samples.shape[0], PEAK_COUNT), dtype=np.float32)
    peak_frequencies = np.zeros((samples.shape[0], PEAK_COUNT), dtype=np.float32)
    for row_index, row_magnitude in enumerate(magnitude):
        peaks, _ = find_peaks(row_magnitude[1:])
        peaks = peaks + 1
        candidates = (
            np.argsort(row_magnitude[1:])[-PEAK_COUNT:] + 1
            if peaks.size == 0
            else peaks[np.argsort(row_magnitude[peaks])[-PEAK_COUNT:]]
        )
        ordered = candidates[np.argsort(row_magnitude[candidates])[::-1]][:PEAK_COUNT]
        peak_amplitudes[row_index, : ordered.size] = row_magnitude[ordered]
        peak_frequencies[row_index, : ordered.size] = frequencies[ordered]

    for peak_index in range(PEAK_COUNT):
        result[f"peak_{peak_index + 1}_amplitude"] = peak_amplitudes[:, peak_index]
        result[f"peak_{peak_index + 1}_frequency"] = peak_frequencies[:, peak_index]
    return pd.DataFrame(result, columns=FREQUENCY_FEATURES)


def compute_feature_frame(samples: np.ndarray, sample_rate_hz: float) -> pd.DataFrame:
    values = np.asarray(samples, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != WINDOW_SIZE:
        raise ValueError(f"Les fenetres doivent avoir la forme (n, {WINDOW_SIZE}).")
    frame = pd.concat(
        [
            compute_temporal_features(values),
            compute_frequency_features(values, sample_rate_hz),
        ],
        axis=1,
    )
    return frame.loc[:, FEATURE_COLUMNS]
