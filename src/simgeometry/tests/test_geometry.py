"""Tests for geometry."""

import cunumpy as xp

from simgeometry.objects import Circle, Rectangle


def test_objects(verbose: bool = False) -> None:
    # Test Rectangle
    """Verify object construction helpers."""
    square = Rectangle(midpoint=(0, 0), side_lengths=(1, 2), bc={})

    assert xp.array_equal(square.midpoint, [0, 0])
    assert xp.array_equal(square.side_lengths, [1, 2])

    # Test Circle
    circle = Circle(midpoint=[0, 0], radius=1, bc={})

    assert xp.array_equal(circle.midpoint, [0, 0])
    # For scalar values, use xp.isclose
    assert xp.isclose(circle.radius, 1)

    print("Circle:", circle)
    print("Square:", square)
