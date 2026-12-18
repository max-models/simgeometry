"""The decomposition views of mpiarray draw simgeometry shapes inside the subdomains."""

import pytest
from mpiarray.domain_decomposition import DomainDecomposition


def test_decomposition_show_3d_returns_a_plotter(tmp_path) -> None:
    """The 3D view draws one box per rank (and the shape) with plasma-plots."""
    pv = pytest.importorskip("pyvista")
    pytest.importorskip("plasma_plots")
    pytest.importorskip("skimage")
    from simgeometry import Sphere

    preview = DomainDecomposition.preview(8, ndim=3)
    plotter = preview.show_3d(
        (0.0, 0.0, 0.0),
        (2.0, 1.0, 1.0),
        (17, 9, 9),
        shape=Sphere((1.0, 0.5, 0.5), 0.3),
        resolution=12,
        display=False,
        save=tmp_path / "ranks.png",
    )
    try:
        assert isinstance(plotter, pv.Plotter)
        assert len(plotter.meshes) == 9
        assert plotter.legend is not None
        assert (tmp_path / "ranks.png").stat().st_size > 0
    finally:
        plotter.close()
    # Many ranks are coloured by a rank scalar bar instead of a legend.
    plotter = DomainDecomposition.preview(64, ndim=3).show_3d(
        (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (9, 9, 9), display=False
    )
    try:
        assert len(plotter.meshes) == 64 and "rank" in plotter.scalar_bars
    finally:
        plotter.close()
    with pytest.raises(ValueError, match="three-dimensional"):
        DomainDecomposition.preview(4, ndim=2).show_3d((0, 0), (1, 1), (5, 5))


def test_decomposition_show_draws_one_rectangle_per_rank() -> None:
    """The 2D Matplotlib view: a rectangle and a label per rank, the shape on top."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from simgeometry import Circle

    ax = DomainDecomposition.preview(6, ndim=2).show(
        (0.0, 0.0), (2.0, 1.0), (17, 9), shape=Circle((1.0, 0.5), 0.3), display=False
    )
    try:
        assert len(ax.patches) == 6
        assert [t.get_text() for t in ax.texts] == [f"rank {r}" for r in range(6)]
        assert len(ax.lines) == 1
    finally:
        plt.close("all")
