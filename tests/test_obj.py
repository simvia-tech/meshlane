import pathlib

import numpy as np
import pytest

import meshlane

from . import helpers


@pytest.mark.parametrize(
    "mesh",
    [
        helpers.empty_mesh,
        helpers.tri_mesh,
        helpers.quad_mesh,
        helpers.tri_quad_mesh,
        helpers.polygon_mesh,
    ],
)
def test_obj(mesh, tmp_path):
    for k, c in enumerate(mesh.cells):
        mesh.cells[k] = meshlane.CellBlock(c.type, c.data.astype(np.int32))

    helpers.write_read(tmp_path, meshlane.obj.write, meshlane.obj.read, mesh, 1.0e-12)


@pytest.mark.skip("Fails point data consistency check.")
@pytest.mark.parametrize(
    "filename, ref_sum, ref_num_cells", [("elephav.obj", 3.678372172450000e05, 1148)]
)
def test_reference_file(filename, ref_sum, ref_num_cells):
    this_dir = pathlib.Path(__file__).resolve().parent
    filename = this_dir / "meshes" / "obj" / filename

    mesh = meshlane.read(filename)
    tol = 1.0e-5
    s = np.sum(mesh.points)
    assert abs(s - ref_sum) < tol * abs(ref_sum)
    assert mesh.cells[0].type == "triangle"
    assert len(mesh.cells[0].data) == ref_num_cells


# Two objects as written by the QGIS 3D scene export: "o" statements and faces with
# negative (relative) vertex indices.
QGIS_OBJ = """mtllib scene.mtl
o ground
s off
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f -4 -3 -2
f -4 -2 -1
o buildings_0/0_CHUNK
v 0.2 0.2 0
v 0.4 0.2 0
v 0.4 0.2 1
f -3 -2 -1
g buildings_0/1_CHUNK
v 0.6 0.6 0
v 0.8 0.6 0
v 0.8 0.8 0
v 0.6 0.8 0
f 8 9 10 11
"""


def test_read_relative_indices_and_names(tmp_path):
    path = tmp_path / "scene.obj"
    path.write_text(QGIS_OBJ)
    mesh = meshlane.read(path)

    assert len(mesh.points) == 11
    tri = np.concatenate([c.data for c in mesh.cells if c.type == "triangle"])
    # relative indices resolved against the vertices read so far
    assert tri.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6]]
    quad = [c.data for c in mesh.cells if c.type == "quad"]
    assert quad[0].tolist() == [[7, 8, 9, 10]]

    assert set(mesh.cell_sets) == {
        "ground",
        "buildings_0/0_CHUNK",
        "buildings_0/1_CHUNK",
    }
    sizes = {k: sum(len(m) for m in v) for k, v in mesh.cell_sets.items()}
    assert sizes == {"ground": 2, "buildings_0/0_CHUNK": 1, "buildings_0/1_CHUNK": 1}


def test_absolute_indices_unchanged(tmp_path):
    path = tmp_path / "abs.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    mesh = meshlane.read(path)
    assert mesh.cells[0].data.tolist() == [[0, 1, 2]]
    assert mesh.cell_sets == {}
