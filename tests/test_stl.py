import numpy as np
import pytest

import meshlane

from . import helpers


@pytest.mark.parametrize(
    "mesh",
    [helpers.empty_mesh, helpers.tri_mesh],
)
@pytest.mark.parametrize(
    "binary, tol",
    [
        (False, 1.0e-15),
        # binary STL only operates in single precision
        (True, 1.0e-8),
    ],
)
def test_stl(mesh, binary, tol, tmp_path):
    def writer(*args, **kwargs):
        return meshlane.stl.write(*args, binary=binary, **kwargs)

    helpers.write_read(tmp_path, writer, meshlane.stl.read, mesh, tol)


def _two_sets_mesh():
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], dtype=float
    )
    cells = [
        meshlane.CellBlock("triangle", np.array([[0, 1, 2], [0, 2, 3]])),
        meshlane.CellBlock("quad", np.array([[1, 4, 5, 2]])),
    ]
    cell_sets = {
        "ground": [np.array([0, 1]), np.array([], dtype=int)],
        "wall": [np.array([], dtype=int), np.array([0])],
    }
    return meshlane.Mesh(points, cells, cell_sets=cell_sets)


def test_named_solids_round_trip(tmp_path):
    path = tmp_path / "solids.stl"
    meshlane.stl.write(path, _two_sets_mesh())
    text = path.read_text()
    assert "solid ground" in text and "endsolid wall" in text
    # the quad is split into two triangles
    assert text.count("facet normal") == 4

    mesh = meshlane.read(path)
    assert sum(len(c.data) for c in mesh.cells) == 4
    assert {k: len(v[0]) for k, v in mesh.cell_sets.items()} == {"ground": 2, "wall": 2}


def test_single_solid_option(tmp_path):
    path = tmp_path / "one.stl"
    meshlane.stl.write(path, _two_sets_mesh(), solids=False)
    text = path.read_text()
    assert text.count("endsolid") == 1
    assert meshlane.read(path).cell_sets == {}


def test_polygon_fan(tmp_path):
    points = np.array([[0, 0, 0], [1, 0, 0], [1.5, 1, 0], [0.5, 1.5, 0], [-0.5, 1, 0]])
    mesh = meshlane.Mesh(points, [meshlane.CellBlock("polygon", [[0, 1, 2, 3, 4]])])
    path = tmp_path / "poly.stl"
    meshlane.stl.write(path, mesh)
    assert path.read_text().count("facet normal") == 3


def test_binary_drops_names(tmp_path):
    path = tmp_path / "b.stl"
    meshlane.stl.write(path, _two_sets_mesh(), binary=True)
    mesh = meshlane.read(path)
    assert sum(len(c.data) for c in mesh.cells) == 4
