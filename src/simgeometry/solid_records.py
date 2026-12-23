"""Simple 3D solids as rows of numbers, for membership tests inside compiled kernels.

A kernel that moves points one step after the other cannot call ``contains_points``. It
takes the shapes as an array of records instead and tests them with
``simgeometry_containing_record`` of ``simgeometry/kernels/solid_records.cuh`` (CUDA);
`containing_record` is the same test in NumPy.
"""

from __future__ import annotations

import numpy as np

from simgeometry.objects import Cone, Cuboid, Cylinder, Sphere, Tube
from simgeometry.operations import BooleanShape
from simgeometry.shapes import Shape

__all__ = [
    "RECORD_COLUMNS",
    "containing_record",
    "scale_records",
    "solid_records",
]

#: The columns of a record. ``kind`` is 0 for a box and 1 for a solid of revolution;
#: ``inverted`` is 1 for everything but the solid. ``a0, a1, a2`` are the half sides of a
#: box, or the unit axis of a solid of revolution, which reaches ``half_length`` to both
#: sides of the centre along it and, at the axial coordinate ``s``, from the distance
#: ``inner_radius`` to ``radius + slope * s``. A sphere has the axis zero.
RECORD_COLUMNS = (
    "kind", "inverted", "x", "y", "z", "a0", "a1", "a2",
    "half_length", "inner_radius", "radius", "slope",
)  # fmt: skip


def _record(shape: Shape) -> tuple[float, ...] | None:
    """The record of one shape, or ``None`` if it has none."""
    # the exact types: a subclass may contain other points
    kind = type(shape)
    if kind not in (Cuboid, Sphere, Cylinder, Tube, Cone):
        return None
    if getattr(shape, "fillet", 0.0) > 0:
        return None
    centre = tuple(float(c) for c in shape.midpoint)
    inverted = float(shape.inverted)
    if kind is Cuboid:
        half = tuple(0.5 * float(side) for side in shape.side_lengths)
        return (0.0, inverted, *centre, *half, 0.0, 0.0, 0.0, 0.0)
    if kind is Sphere:
        return (1.0, inverted, *centre, 0.0, 0.0, 0.0, 0.0, 0.0, float(shape.radius), 0.0)  # fmt: skip
    inner = shape.inner_radius if kind is Tube else 0.0
    start, end = shape._end_radii()
    slope = (end - start) / shape.length
    return (
        1.0, inverted, *centre, *shape.axis, 0.5 * shape.length, inner,
        0.5 * (start + end), slope,
    )  # fmt: skip


def solid_records(shape: Shape) -> np.ndarray | None:
    """The records of ``shape``: ``(n, 12)`` with the columns `RECORD_COLUMNS`.

    A `Cuboid`, `Sphere`, `Cylinder`, `Tube` or `Cone` without a fillet has one record, a
    union (``a | b``) of them one per part. Every other shape has none: the result is
    ``None``, and the caller has to use ``contains_points``.

    Example
    -------
    The two parts of a union::

        solid_records(Sphere((0, 0, 0), 1.0) | Tube((0, 0, 1), (0, 0, 2), 0.5, 1.0))
    """
    if type(shape) is BooleanShape:
        if shape.operation != "union":
            return None
        left, right = solid_records(shape.left), solid_records(shape.right)
        if left is None or right is None:
            return None
        return np.concatenate([left, right])
    record = _record(shape)
    return None if record is None else np.array([record], dtype=float)


def scale_records(
    records: np.ndarray, origin: tuple[float, float, float], length: float
) -> np.ndarray:
    """``records`` in the coordinates ``(p - origin) / length``."""
    out = np.array(records, dtype=float)
    out[:, 2:5] = (out[:, 2:5] - np.asarray(origin, dtype=float)) / length
    box = out[:, 0] == 0
    out[box, 5:8] /= length
    out[:, 8:11] /= length
    return out


def containing_record(records: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The first record containing each of the ``(3, n)`` points, or -1."""
    points = np.asarray(points)
    found = np.full(points.shape[1], -1, dtype=np.int64)
    for row, record in enumerate(records):
        relative = points - record[2:5, None]
        a = record[5:8, None]
        if record[0] == 0:
            inside = np.all(np.abs(relative) <= a, axis=0)
        else:
            s = np.sum(relative * a, axis=0)
            rho2 = np.sum((relative - s * a) ** 2, axis=0)
            outer = record[10] + record[11] * s
            inside = (
                (np.abs(s) <= record[8]) & (rho2 >= record[9] ** 2) & (rho2 <= outer**2)
            )
        found[(found < 0) & (inside != (record[1] != 0))] = row
    return found
