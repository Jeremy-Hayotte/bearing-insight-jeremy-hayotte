from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    model_dir: Path


def get_settings() -> Settings:
    return Settings(
        model_dir=PROJECT_ROOT / os.environ.get("MODEL_DIR", "models"),
    )
