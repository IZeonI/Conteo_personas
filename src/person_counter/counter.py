from __future__ import annotations

from dataclasses import dataclass

from .tracker import Track


Line = tuple[int, int, int, int]


@dataclass
class CountState:
    entered: int = 0
    exited: int = 0
    occupancy: int = 0


class LineCounter:
    def __init__(self, line: Line, max_occupancy: int) -> None:
        self.line = line
        self.max_occupancy = max_occupancy
        self.state = CountState()

    @property
    def is_over_capacity(self) -> bool:
        return self.state.occupancy > self.max_occupancy

    def update(self, tracks: dict[int, Track]) -> CountState:
        for track in tracks.values():
            if track.counted or track.previous_centroid is None:
                continue
            before = self._side(track.previous_centroid)
            after = self._side(track.centroid)
            if before == 0 or after == 0 or before == after:
                continue

            if before < after:
                self.state.entered += 1
                self.state.occupancy += 1
            else:
                self.state.exited += 1
                self.state.occupancy = max(0, self.state.occupancy - 1)
            track.counted = True
        return self.state

    def _side(self, point: tuple[int, int]) -> float:
        x1, y1, x2, y2 = self.line
        px, py = point
        return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
