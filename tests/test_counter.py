from person_counter.counter import LineCounter
from person_counter.tracker import Track


def test_counts_entry_when_track_crosses_line_downward():
    counter = LineCounter(line=(0, 10, 100, 10), max_occupancy=2)
    track = Track(track_id=1, centroid=(50, 12), previous_centroid=(50, 8))

    state = counter.update({1: track})

    assert state.entered == 1
    assert state.exited == 0
    assert state.occupancy == 1
    assert track.counted is True


def test_counts_exit_when_track_crosses_line_upward():
    counter = LineCounter(line=(0, 10, 100, 10), max_occupancy=2)
    counter.state.occupancy = 1
    track = Track(track_id=1, centroid=(50, 8), previous_centroid=(50, 12))

    state = counter.update({1: track})

    assert state.entered == 0
    assert state.exited == 1
    assert state.occupancy == 0


def test_does_not_count_same_track_twice():
    counter = LineCounter(line=(0, 10, 100, 10), max_occupancy=2)
    track = Track(track_id=1, centroid=(50, 12), previous_centroid=(50, 8))

    counter.update({1: track})
    track.previous_centroid = (50, 8)
    track.centroid = (50, 12)
    state = counter.update({1: track})

    assert state.entered == 1
