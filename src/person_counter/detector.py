from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DetectionConfig, ModelConfig


@dataclass(frozen=True)
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int

    @property
    def centroid(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)


class PersonDetector:
    """OpenCV DNN wrapper for SSD/ResNet person detection models."""

    def __init__(self, model: ModelConfig, detection: DetectionConfig) -> None:
        self.model = model
        self.detection = detection
        model_path = Path(model.path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}. Put your SSD/ResNet model in models/ "
                "or update configs/default.yaml."
            )

        if model.framework == "onnx":
            self.net = cv2.dnn.readNetFromONNX(str(model_path))
        elif model.framework == "tensorflow":
            self.net = cv2.dnn.readNetFromTensorflow(str(model_path), model.config or "")
        else:
            raise ValueError("model.framework must be 'onnx' or 'tensorflow'")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=self.model.scale,
            size=(self.model.input_width, self.model.input_height),
            mean=self.model.mean,
            swapRB=self.model.swap_rb,
            crop=False,
        )
        self.net.setInput(blob)
        outputs = self.net.forward()
        detections = self._parse_outputs(outputs, width, height)
        return self._apply_nms(detections)

    def _parse_outputs(self, outputs: np.ndarray, width: int, height: int) -> list[Detection]:
        output = np.asarray(outputs)
        if output.ndim == 4 and output.shape[-1] == 7:
            return self._parse_tf_ssd(output.reshape(-1, 7), width, height)
        if output.ndim in (2, 3) and output.shape[-1] >= 6:
            return self._parse_xyxy(output.reshape(-1, output.shape[-1]), width, height)
        raise ValueError(f"Unsupported model output shape: {output.shape}")

    def _parse_tf_ssd(self, rows: np.ndarray, width: int, height: int) -> list[Detection]:
        detections: list[Detection] = []
        for row in rows:
            confidence = float(row[2])
            class_id = int(row[1])
            if not self._is_person(class_id, confidence):
                continue
            x1, y1, x2, y2 = row[3:7]
            bbox = (
                int(max(0, min(width - 1, x1 * width))),
                int(max(0, min(height - 1, y1 * height))),
                int(max(0, min(width - 1, x2 * width))),
                int(max(0, min(height - 1, y2 * height))),
            )
            detections.append(Detection(bbox=bbox, confidence=confidence, class_id=class_id))
        return detections

    def _parse_xyxy(self, rows: np.ndarray, width: int, height: int) -> list[Detection]:
        detections: list[Detection] = []
        for row in rows:
            x1, y1, x2, y2 = row[:4]
            confidence = float(row[4])
            class_id = int(row[5])
            if not self._is_person(class_id, confidence):
                continue
            if max(x1, y1, x2, y2) <= 1.5:
                x1, x2 = x1 * width, x2 * width
                y1, y2 = y1 * height, y2 * height
            bbox = (
                int(max(0, min(width - 1, x1))),
                int(max(0, min(height - 1, y1))),
                int(max(0, min(width - 1, x2))),
                int(max(0, min(height - 1, y2))),
            )
            detections.append(Detection(bbox=bbox, confidence=confidence, class_id=class_id))
        return detections

    def _is_person(self, class_id: int, confidence: float) -> bool:
        return (
            class_id == self.detection.person_class_id
            and confidence >= self.detection.confidence_threshold
        )

    def _apply_nms(self, detections: list[Detection]) -> list[Detection]:
        if not detections:
            return []
        boxes = []
        scores = []
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(detection.confidence)

        indexes = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            self.detection.confidence_threshold,
            self.detection.nms_threshold,
        )
        if len(indexes) == 0:
            return []
        return [detections[int(index)] for index in np.array(indexes).flatten()]
