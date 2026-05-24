from __future__ import annotations

import cv2

from .counter import CountState, Line
from .detector import Detection
from .tracker import Track


def draw_overlay(
    frame,
    detections: list[Detection],
    tracks: dict[int, Track],
    line: Line,
    state: CountState,
    over_capacity: bool,
    draw_tracks: bool = True,
    draw_line: bool = True,
):
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 180, 80), 2)
        cv2.putText(
            frame,
            f"persona {detection.confidence:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 180, 80),
            2,
        )

    if draw_tracks:
        for track in tracks.values():
            x, y = track.centroid
            cv2.circle(frame, (x, y), 4, (255, 190, 60), -1)
            cv2.putText(
                frame,
                f"ID {track.track_id}",
                (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 190, 60),
                1,
            )

    if draw_line:
        x1, y1, x2, y2 = line
        cv2.line(frame, (x1, y1), (x2, y2), (80, 150, 255), 2)

    color = (0, 0, 255) if over_capacity else (255, 255, 255)
    cv2.rectangle(frame, (12, 12), (360, 112), (20, 20, 20), -1)
    cv2.putText(frame, f"Entradas: {state.entered}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"Salidas: {state.exited}", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"Ocupacion: {state.occupancy}", (24, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame
