import numpy as np
import pytest

from app.qa.spatial import SpatialIndex


def make_index(points: list[tuple[float, float]], input_indices: list[int]) -> SpatialIndex:
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return SpatialIndex(arr[:, 0], arr[:, 1], np.asarray(input_indices, dtype=np.intp))


def test_nearest_maps_back_to_input_indices() -> None:
    # Input rows 0 and 2 were invalid and skipped, so tree positions differ
    # from input indices; the wrapper must hide that.
    index = make_index([(0, 0), (100, 0), (200, 0)], [1, 3, 4])
    result = index.nearest(np.array([90.0, 260.0]), np.array([0.0, 0.0]))
    assert result.indices.tolist() == [3, 4]
    assert result.distances.tolist() == pytest.approx([10.0, 60.0])


def test_nearest_on_empty_index() -> None:
    index = make_index([], [])
    result = index.nearest(np.array([1.0]), np.array([1.0]))
    assert result.indices.tolist() == [-1]
    assert np.isinf(result.distances[0])
    assert len(index) == 0


def test_within_radius() -> None:
    index = make_index([(0, 0), (3, 4), (10, 0)], [0, 1, 2])
    assert index.within(0, 0, 5.0) == [0, 1]  # (3,4) is exactly 5 m: inclusive
    assert index.within(0, 0, 4.99) == [0]
    assert make_index([], []).within(0, 0, 5.0) == []


def test_self_pairs_within() -> None:
    index = make_index([(0, 0), (1.5, 0), (50, 0), (52.5, 0)], [7, 8, 9, 10])
    assert index.self_pairs_within(2.0) == [(7, 8)]
    assert index.self_pairs_within(3.0) == [(7, 8), (9, 10)]
    assert make_index([], []).self_pairs_within(2.0) == []


def test_shape_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="same shape"):
        SpatialIndex(np.zeros(2), np.zeros(3), np.zeros(2, dtype=np.intp))
