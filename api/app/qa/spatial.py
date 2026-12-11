"""Spatial index over projected points.

Comparing every survey point with every reference asset is O(n x m): 50,000 x
50,000 points is 2.5 billion distance computations. Shapely's ``STRtree`` is a
packed R-tree built once in O(n log n); each nearest/radius query then visits
only a few tree nodes, so a whole run is roughly O(n log n).

The wrapper exists for two reasons:

1. Only points with valid coordinates go into the tree, so tree positions do
   not match input positions. The wrapper translates back to input indices so
   callers never deal with that offset.
2. It exposes exactly the three queries the checks need, in meters, using
   Shapely 2's vectorized calls (one C-level call for all points instead of a
   Python loop).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import STRtree

from .geo import FloatArray

IntArray = NDArray[np.intp]


@dataclass(frozen=True, slots=True)
class NearestResult:
    """Nearest neighbour for each query point (aligned with the query order).

    ``indices`` holds input indices into the indexed layer, ``-1`` where the
    index is empty. ``distances`` is in meters, ``inf`` where there is no match.
    """

    indices: IntArray
    distances: FloatArray


class SpatialIndex:
    """STRtree over a subset of points, addressed by their original input index."""

    def __init__(self, xs: FloatArray, ys: FloatArray, input_indices: IntArray) -> None:
        """Index points ``(xs[i], ys[i])`` that came from ``input_indices[i]`` in the input."""
        if not (xs.shape == ys.shape == input_indices.shape):
            raise ValueError("xs, ys and input_indices must have the same shape")
        self._input_indices = input_indices
        self._geoms = shapely.points(xs, ys)
        self._tree = STRtree(self._geoms)

    def __len__(self) -> int:
        """Return the number of indexed points."""
        return int(self._input_indices.size)

    def nearest(self, xs: FloatArray, ys: FloatArray) -> NearestResult:
        """Return the nearest indexed point for every query point.

        ``all_matches=False`` returns one neighbour even on exact ties, so the
        output stays aligned one-to-one with the queries.
        """
        n = xs.size
        indices = np.full(n, -1, dtype=np.intp)
        distances = np.full(n, np.inf, dtype=np.float64)
        if n == 0 or len(self) == 0:
            return NearestResult(indices, distances)
        queries = shapely.points(xs, ys)
        (query_pos, tree_pos), dist = self._tree.query_nearest(
            queries, return_distance=True, all_matches=False
        )
        indices[query_pos] = self._input_indices[tree_pos]
        distances[query_pos] = dist
        return NearestResult(indices, distances)

    def within(self, x: float, y: float, radius_m: float) -> list[int]:
        """Return input indices of indexed points within ``radius_m`` of ``(x, y)``."""
        if len(self) == 0:
            return []
        tree_pos = self._tree.query(shapely.Point(x, y), predicate="dwithin", distance=radius_m)
        return sorted(int(i) for i in self._input_indices[tree_pos])

    def self_pairs_within(self, radius_m: float) -> list[tuple[int, int]]:
        """Return every pair ``(a, b)``, ``a < b``, of indexed points within ``radius_m``.

        One vectorized query of the tree against its own geometries; each pair
        is reported once and self-matches are dropped.
        """
        if len(self) == 0:
            return []
        left, right = self._tree.query(self._geoms, predicate="dwithin", distance=radius_m)
        mask = left < right
        a = self._input_indices[left[mask]]
        b = self._input_indices[right[mask]]
        return sorted((int(min(i, j)), int(max(i, j))) for i, j in zip(a, b, strict=True))
