from __future__ import annotations

CLASS_LABELS = ("normal", "inner_race", "outer_race", "ball")
CLASS_TO_INT = {label: index for index, label in enumerate(CLASS_LABELS)}
INT_TO_CLASS = {value: key for key, value in CLASS_TO_INT.items()}
