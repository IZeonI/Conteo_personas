from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot


Point = tuple[int, int]


@dataclass
class Track:
    track_id: int
    centroid: Point
    previous_centroid: Point | None = None
    disappeared: int = 0
    counted: bool = False
    history: list[Point] = field(default_factory=list)

    def update(self, centroid: Point) -> None:
        self.previous_centroid = self.centroid
        self.centroid = centroid
        self.disappeared = 0
        self.history.append(centroid)


class CentroidTracker:
    def __init__(self, max_disappeared: int = 20, max_distance: float = 80) -> None:
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self._next_id = 1
        self.tracks: dict[int, Track] = {}

    def update(self, centroids: list[Point]) -> dict[int, Track]:
        if not centroids:
            self._mark_all_disappeared()
            return self.tracks

        if not self.tracks:
            for centroid in centroids:
                self._register(centroid)
            return self.tracks

        unmatched_tracks = set(self.tracks.keys())
        unmatched_centroids = set(range(len(centroids)))
        pairs = self._distance_pairs(centroids)

        for distance, track_id, centroid_index in pairs:
            if distance > self.max_distance:
                continue
            if track_id not in unmatched_tracks or centroid_index not in unmatched_centroids:
                continue
            self.tracks[track_id].update(centroids[centroid_index])
            unmatched_tracks.remove(track_id)
            unmatched_centroids.remove(centroid_index)

        for track_id in unmatched_tracks:
            self._mark_disappeared(track_id)

        for centroid_index in unmatched_centroids:
            self._register(centroids[centroid_index])

        return self.tracks

    def _distance_pairs(self, centroids: list[Point]) -> list[tuple[float, int, int]]:
        pairs = []
        for track_id, track in self.tracks.items():
            for index, centroid in enumerate(centroids):
                distance = hypot(track.centroid[0] - centroid[0], track.centroid[1] - centroid[1])
                pairs.append((distance, track_id, index))
        return sorted(pairs, key=lambda item: item[0])

    def _register(self, centroid: Point) -> None:
        track = Track(track_id=self._next_id, centroid=centroid, history=[centroid])
        self.tracks[self._next_id] = track
        self._next_id += 1

    def _mark_all_disappeared(self) -> None:
        for track_id in list(self.tracks):
            self._mark_disappeared(track_id)

    def _mark_disappeared(self, track_id: int) -> None:
        track = self.tracks[track_id]
        track.disappeared += 1
        if track.disappeared > self.max_disappeared:
            del self.tracks[track_id]
