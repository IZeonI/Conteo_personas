from person_counter.tracker import CentroidTracker


def test_registers_tracks_for_new_centroids():
    tracker = CentroidTracker()

    tracks = tracker.update([(10, 10), (40, 40)])

    assert len(tracks) == 2
    assert tracks[1].centroid == (10, 10)
    assert tracks[2].centroid == (40, 40)


def test_updates_existing_track_with_near_centroid():
    tracker = CentroidTracker(max_distance=20)
    tracker.update([(10, 10)])

    tracks = tracker.update([(14, 13)])

    assert len(tracks) == 1
    assert tracks[1].previous_centroid == (10, 10)
    assert tracks[1].centroid == (14, 13)


def test_removes_track_after_disappearing_too_long():
    tracker = CentroidTracker(max_disappeared=1)
    tracker.update([(10, 10)])

    tracker.update([])
    tracks = tracker.update([])

    assert tracks == {}
