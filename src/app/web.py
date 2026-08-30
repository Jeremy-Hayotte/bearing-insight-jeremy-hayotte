from __future__ import annotations

import base64
import io
import logging
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf import FlaskForm, CSRFProtect
from flask_wtf.file import FileAllowed, FileField, FileRequired
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename
from wtforms import FloatField, SubmitField
from wtforms.validators import NumberRange, Optional

from src.features.signal_processing import FEATURE_COLUMNS, OVERLAP_RATIO, WINDOW_SIZE
from src.models.inference import (
    CLASS_DISPLAY_LABELS,
    ModelBundle,
    load_model_bundle,
    load_signal_bytes,
    predict_signal,
)


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".mat"}
CLASS_DESCRIPTIONS = {
    "normal": "Signature compatible avec le fonctionnement normal observé dans le domaine CWRU.",
    "inner_race": "Signature compatible avec un défaut localisé sur la bague interne du roulement.",
    "outer_race": "Signature compatible avec un défaut localisé sur la bague externe du roulement.",
    "ball": "Signature compatible avec un défaut affectant un élément roulant du roulement.",
}
logger = logging.getLogger(__name__)
csrf = CSRFProtect()
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[],
    storage_uri=os.environ.get("RATELIMIT_STORAGE_URI", "memory://"),
)


class PredictionForm(FlaskForm):
    signal_file = FileField(
        "Fichier de signal CSV ou MAT",
        validators=[FileRequired(), FileAllowed(["csv", "mat"], "Formats autorises: CSV et MAT.")],
    )
    sample_rate_hz = FloatField(
        "Frequence d'echantillonnage en Hz (facultatif)",
        default=12000.0,
        validators=[Optional(), NumberRange(min=1, max=1_000_000)],
    )
    submit = SubmitField("Analyser le signal")


def signal_preview(signal: np.ndarray) -> str:
    indexes = np.linspace(0, signal.size - 1, min(signal.size, 2500), dtype=int)
    figure, axis = plt.subplots(figsize=(10, 3))
    axis.plot(indexes, signal[indexes], linewidth=0.8, color="#0f766e")
    axis.set_xlabel("Index d'echantillon")
    axis.set_ylabel("Amplitude")
    axis.grid(alpha=0.18, color="#64748b")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=110)
    plt.close(figure)
    return base64.b64encode(output.getvalue()).decode("ascii")


def _parse_upload(file_storage, sample_rate_hz: float | None):
    safe_name = secure_filename(file_storage.filename or "")
    if not safe_name or Path(safe_name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Formats autorises: .csv et .mat.")
    content = file_storage.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Le fichier depasse la limite de 25 Mio.")
    signal, rate, source_format = load_signal_bytes(
        safe_name,
        content,
        sample_rate_hz=sample_rate_hz,
    )
    return signal, rate, source_format, len(content), safe_name


def create_app(config: dict | None = None, *, bundle: ModelBundle | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY"),
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
        WTF_CSRF_TIME_LIMIT=3600,
        JSON_SORT_KEYS=False,
    )
    if config:
        app.config.update(config)
    if not app.config.get("SECRET_KEY") and not app.config.get("TESTING"):
        raise RuntimeError("FLASK_SECRET_KEY doit etre definie.")

    csrf.init_app(app)
    limiter.init_app(app)
    model_bundle = bundle or load_model_bundle()
    app.extensions["model_bundle"] = model_bundle

    @app.after_request
    def add_security_headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; "
            "script-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; "
            "form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        return response

    @app.get("/")
    def index():
        return render_template("index.html", form=PredictionForm())

    @app.get("/about")
    def about():
        metadata = model_bundle.metadata
        metrics = metadata.get("metrics", {})
        return render_template(
            "about.html",
            model_version=metadata.get("model_version", "inconnue"),
            protocol_version=metadata.get("protocol_version", "inconnu"),
            model_name=metadata.get("model_name", "Random Forest V3"),
            feature_count=len(FEATURE_COLUMNS),
            window_size=WINDOW_SIZE,
            overlap_percent=int(OVERLAP_RATIO * 100),
            class_labels=CLASS_DISPLAY_LABELS,
            metrics=metrics if isinstance(metrics, dict) else {},
        )

    @app.post("/predict")
    @limiter.limit("20 per minute")
    def predict_page():
        form = PredictionForm()
        if not form.validate_on_submit():
            return render_template("index.html", form=form), 400
        started = time.perf_counter()
        try:
            signal, rate, source_format, size, safe_name = _parse_upload(
                form.signal_file.data,
                form.sample_rate_hz.data,
            )
            result = predict_signal(model_bundle, signal, rate)
            result["source_format"] = source_format
            result["source_name"] = safe_name
            result["source_size_bytes"] = size
            result["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
            preview = signal_preview(signal)
            logger.info(
                "prediction format=%s bytes=%d samples=%d duration_ms=%.1f label=%s",
                source_format,
                size,
                signal.size,
                (time.perf_counter() - started) * 1000,
                result["predicted_label"],
            )
            return render_template(
                "result.html",
                result=result,
                preview=preview,
                class_descriptions=CLASS_DESCRIPTIONS,
            )
        except ValueError as exc:
            logger.warning("rejected_prediction duration_ms=%.1f", (time.perf_counter() - started) * 1000)
            form.signal_file.errors.append(str(exc))
            return render_template("index.html", form=form), 400

    @app.post("/api/v1/predict")
    @csrf.exempt
    @limiter.limit("10 per minute")
    def predict_api():
        if "file" not in request.files:
            return jsonify({"error": "Un fichier CSV ou MAT est requis."}), 400
        try:
            rate_value = request.form.get("sample_rate_hz")
            rate = float(rate_value) if rate_value else None
            signal, effective_rate, source_format, size, safe_name = _parse_upload(
                request.files["file"], rate
            )
            result = predict_signal(model_bundle, signal, effective_rate)
            result["source_format"] = source_format
            result["source_name"] = safe_name
            result["source_size_bytes"] = size
            logger.info(
                "api_prediction format=%s bytes=%d samples=%d label=%s",
                source_format,
                size,
                signal.size,
                result["predicted_label"],
            )
            return jsonify(result)
        except (TypeError, ValueError):
            return jsonify({"error": "Le signal fourni est invalide ou non pris en charge."}), 400

    @app.get("/health")
    @limiter.exempt
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_version": model_bundle.metadata["model_version"],
                "protocol_version": model_bundle.metadata["protocol_version"],
            }
        )

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Le fichier depasse la limite de 25 Mio."}), 413
        form = PredictionForm()
        form.signal_file.errors.append("Le fichier depasse la limite de 25 Mio.")
        return render_template("index.html", form=form), 413

    return app


def main() -> None:
    from waitress import serve

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = create_app()
    serve(app, host=os.environ.get("APP_HOST", "127.0.0.1"), port=int(os.environ.get("APP_PORT", "8000")))


if __name__ == "__main__":
    main()
