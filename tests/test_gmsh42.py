import numpy as np
import pytest

import meshlane


def test_gmsh42_embedded_entities(tmp_path):
    # Point 4 is embedded in curve 1. The remaining curves and the surface
    # each have an empty embedded-entity list, still prefixed by a count.
    path = tmp_path / "triangle.msh"
    path.write_text(
        """$MeshFormat
4.2 0 8
$EndMeshFormat
$Entities
4 3 1 0
1 0 0 0 0
2 2 0 0 0
3 0 1 0 0
4 1 0 0 0
1 0 0 0 2 0 0 0 2 1 -2 1 0 4
2 0 0 0 2 1 0 0 2 2 -3 0
3 0 0 0 0 1 0 0 2 3 -1 0
5 0 0 0 2 1 0 1 17 3 1 2 3 0
$EndEntities
$Nodes
4 4 1 4
0 1 0 1
1
0 0 0
0 2 0 1
2
2 0 0
0 3 0 1
3
0 1 0
0 4 0 1
4
1 0 0
$EndNodes
$Elements
1 2 1 2
2 5 2 2
1 1 4 3
2 4 2 3
$EndElements
"""
    )
    mesh = meshlane.read(path)
    np.testing.assert_array_equal(mesh.cells_dict["triangle"], [[0, 3, 2], [3, 1, 2]])
    np.testing.assert_array_equal(mesh.cell_data["gmsh:physical"][0], [17, 17])
    np.testing.assert_array_equal(
        mesh.cell_sets["gmsh:bounding_entities"][0], [1, 2, 3]
    )


@pytest.mark.parametrize(
    "section, data",
    [
        (
            "NodeData",
            '1\n"temperature"\n1\n0.0\n3\n0\n1\n4\n1 4 1 4\n4\n1 2 3 4\n5 6 7 8',
        ),
        ("Polytopes", "1 1 2 2\n2 1 34 1\n0 6\n2 3 1 3 4 0"),
    ],
)
def test_gmsh42_unsupported_sections(tmp_path, section, data):
    # The 4.1 reader would either misinterpret values or drop cells.
    path = tmp_path / "field.msh"
    path.write_text(
        f"""$MeshFormat
4.2 0 8
$EndMeshFormat
$Nodes
1 4 1 4
2 1 0 4
1
2
3
4
0 0 0
1 0 0
1 1 0
0 1 0
$EndNodes
$Elements
1 1 1 1
2 1 2 1
1 1 2 3
$EndElements
${section}
{data}
$End{section}
"""
    )
    with pytest.raises(meshlane.ReadError, match=f"MSH 4.2.*{section}"):
        meshlane.gmsh.read(path)
