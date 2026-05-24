from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2

from .config import load_config
from .counter import LineCounter
from .detector import PersonDetector
from .tracker import CentroidTracker
from .visualization import draw_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conteo de personas con SSD/ResNet")
    parser.add_argument("--source", required=True, help="Ruta de video, imagen o indice de camara, por ejemplo 0")
    parser.add_argument("--config", default="configs/default.yaml", help="Archivo YAML de configuracion")
    parser.add_argument("--output", help="Ruta para guardar video procesado")
    parser.add_argument("--csv", help="Ruta CSV para registrar conteos por frame")
    return parser.parse_args()


def open_source(source: str):
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    detector = PersonDetector(config.model, config.detection)
    tracker = CentroidTracker(config.tracking.max_disappeared, config.tracking.max_distance)
    counter = LineCounter(config.counting.line, config.counting.max_occupancy)

    capture = open_source(args.source)
    if not capture.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente de video: {args.source}")

    writer = None
    csv_file = None
    csv_writer = None
    frame_index = 0
    start_time = time.perf_counter()
    last_detections = []
    tracks = {}
    state = counter.state
    pending_detection: Future | None = None
    executor = ThreadPoolExecutor(max_workers=1) if config.detection.async_inference else None

    try:
        if args.csv:
            Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
            csv_file = Path(args.csv).open("w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["frame", "entered", "exited", "occupancy", "fps"])

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1

            should_detect = frame_index == 1 or frame_index % config.detection.every_n_frames == 0
            if executor is not None:
                if pending_detection is not None and pending_detection.done():
                    last_detections = pending_detection.result()
                    tracks = tracker.update([detection.centroid for detection in last_detections])
                    state = counter.update(tracks)
                    pending_detection = None
                if should_detect and pending_detection is None:
                    pending_detection = executor.submit(detector.detect, frame.copy())
            elif should_detect:
                last_detections = detector.detect(frame)
                tracks = tracker.update([detection.centroid for detection in last_detections])
                state = counter.update(tracks)
            detections = last_detections

            elapsed = max(time.perf_counter() - start_time, 1e-6)
            fps = frame_index / elapsed
            frame = draw_overlay(
                frame,
                detections,
                tracks,
                config.counting.line,
                state,
                counter.is_over_capacity,
                config.display.draw_tracks,
                config.display.draw_line,
            )

            if writer is None and args.output:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.output, fourcc, max(1.0, capture.get(cv2.CAP_PROP_FPS)), (width, height))

            if writer is not None:
                writer.write(frame)

            if csv_writer is not None:
                csv_writer.writerow([frame_index, state.entered, state.exited, state.occupancy, f"{fps:.2f}"])

            if config.display.show_window:
                cv2.imshow(config.display.window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
