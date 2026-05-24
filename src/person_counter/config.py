from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    path: str
    config: str | None
    framework: str
    input_width: int
    input_height: int
    scale: float
    mean: tuple[float, float, float]
    swap_rb: bool


@dataclass(frozen=True)
class DetectionConfig:
    person_class_id: int
    confidence_threshold: float
    nms_threshold: float
    every_n_frames: int
    async_inference: bool


@dataclass(frozen=True)
class TrackingConfig:
    max_disappeared: int
    max_distance: float


@dataclass(frozen=True)
class CountingConfig:
    line: tuple[int, int, int, int]
    max_occupancy: int


@dataclass(frozen=True)
class DisplayConfig:
    show_window: bool
    draw_tracks: bool
    draw_line: bool
    window_name: str


@dataclass(frozen=True)
class AppConfig:
    model: ModelConfig
    detection: DetectionConfig
    tracking: TrackingConfig
    counting: CountingConfig
    display: DisplayConfig


def _tuple(value: Any, length: int, item_type: type) -> tuple:
    if not isinstance(value, list | tuple) or len(value) != length:
        raise ValueError(f"Expected a sequence with {length} values, got {value!r}")
    return tuple(item_type(item) for item in value)


def load_config(path: str | Path) -> AppConfig:
    with Path(path).open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    model = raw["model"]
    detection = raw["detection"]
    tracking = raw["tracking"]
    counting = raw["counting"]
    display = raw["display"]

    return AppConfig(
        model=ModelConfig(
            path=str(model["path"]),
            config=model.get("config"),
            framework=str(model.get("framework", "onnx")).lower(),
            input_width=int(model["input_width"]),
            input_height=int(model["input_height"]),
            scale=float(model.get("scale", 1.0)),
            mean=_tuple(model.get("mean", [0.0, 0.0, 0.0]), 3, float),
            swap_rb=bool(model.get("swap_rb", True)),
        ),
        detection=DetectionConfig(
            person_class_id=int(detection.get("person_class_id", 1)),
            confidence_threshold=float(detection.get("confidence_threshold", 0.5)),
            nms_threshold=float(detection.get("nms_threshold", 0.4)),
            every_n_frames=max(1, int(detection.get("every_n_frames", 1))),
            async_inference=bool(detection.get("async_inference", False)),
        ),
        tracking=TrackingConfig(
            max_disappeared=int(tracking.get("max_disappeared", 20)),
            max_distance=float(tracking.get("max_distance", 80)),
        ),
        counting=CountingConfig(
            line=_tuple(counting["line"], 4, int),
            max_occupancy=int(counting.get("max_occupancy", 30)),
        ),
        display=DisplayConfig(
            show_window=bool(display.get("show_window", True)),
            draw_tracks=bool(display.get("draw_tracks", True)),
            draw_line=bool(display.get("draw_line", True)),
            window_name=str(display.get("window_name", "Conteo de personas")),
        ),
    )
