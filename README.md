<h1 align="center">meshlane</h1>

<p align="center"><img src="https://raw.githubusercontent.com/simvia-tech/meshlane/main/logo/meshlane.svg" width="400" style="max-width: 100%;" /></p>

<p align="center">I/O for mesh files: convert smoothly between many formats.</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://github.com/simvia-tech/meshlane/blob/main/LICENSE.txt)
[![PyPI version](https://img.shields.io/pypi/v/meshlane.svg?style=flat-square)](https://pypi.org/project/meshlane/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg?style=flat-square)](https://github.com/psf/black)

> **meshlane** is an actively maintained descendant of
> [meshio](https://github.com/nschloe/meshio) by Nico Schlömer.
> It builds directly on meshio's codebase and history, and extends it with new
> format support and fixes geared toward FEA/CFD interoperability
> (code_aster, Ansys, OpenFOAM, Salome/MED). See [Relationship to meshio](#relationship-to-meshio).

There are many mesh formats for representing unstructured meshes. meshlane reads
and writes all of the following and converts smoothly between them:

> [Abaqus](http://abaqus.software.polimi.it/v6.14/index.html) (`.inp`),
> ANSYS msh (`.msh`),
> **Ansys/APDL input** (`.inp`, `.cdb`),
> [AVS-UCD](https://lanl.github.io/LaGriT/pages/docs/read_avs.html) (`.avs`),
> [CGNS](https://cgns.github.io/) (`.cgns`),
> [DOLFIN XML](https://manpages.ubuntu.com/manpages/jammy/en/man1/dolfin-convert.1.html) (`.xml`),
> [Exodus](https://nschloe.github.io/meshio/exodus.pdf) (`.e`, `.exo`),
> [FLAC3D](https://www.itascacg.com/software/flac3d) (`.f3grid`),
> [H5M](https://www.mcs.anl.gov/~fathom/moab-docs/h5mmain.html) (`.h5m`),
> [Kratos/MDPA](https://github.com/KratosMultiphysics/Kratos/wiki/Input-data) (`.mdpa`),
> [Medit](https://people.sc.fsu.edu/~jburkardt/data/medit/medit.html) (`.mesh`, `.meshb`),
> [MED/Salome](https://docs.salome-platform.org/latest/dev/MEDCoupling/developer/med-file.html) (`.med`),
> [Nastran](https://help.autodesk.com/view/NSTRN/2019/ENU/?guid=GUID-42B54ACB-FBE3-47CA-B8FE-475E7AD91A00) (bulk data, `.bdf`, `.fem`, `.nas`),
> [Netgen](https://github.com/ngsolve/netgen) (`.vol`, `.vol.gz`),
> [Neuroglancer precomputed format](https://github.com/google/neuroglancer/tree/master/src/neuroglancer/datasource/precomputed#mesh-representation-of-segmented-object-surfaces),
> [Gmsh](https://gmsh.info/doc/texinfo/gmsh.html#File-formats) (formats 2.2, 4.0, 4.1, `.msh`),
> [OBJ](https://en.wikipedia.org/wiki/Wavefront_.obj_file) (`.obj`),
> [OFF](https://segeval.cs.princeton.edu/public/off_format.html) (`.off`),
> **OpenFOAM polyMesh** (.foam, ASCII and binary),
> **[OpenVolumeMesh](https://www.graphics.rwth-aachen.de/software/openvolumemesh/)** (`.ovm`, ASCII),
> [PERMAS](https://www.intes.de) (`.post`, `.post.gz`, `.dato`, `.dato.gz`),
> [PLY](<https://en.wikipedia.org/wiki/PLY_(file_format)>) (`.ply`),
> [STL](<https://en.wikipedia.org/wiki/STL_(file_format)>) (`.stl`),
> [Tecplot .dat](http://paulbourke.net/dataformats/tp/),
> [TetGen .node/.ele](https://wias-berlin.de/software/tetgen/fformats.html),
> [SVG](https://www.w3.org/TR/SVG/) (2D output only) (`.svg`),
> [SU2](https://su2code.github.io/docs_v7/Mesh-File/) (`.su2`),
> [UGRID](https://www.simcenter.msstate.edu/software/documentation/ug_io/3d_grid_file_type_ugrid.html) (`.ugrid`),
> [VTK](https://vtk.org/wp-content/uploads/2015/04/file-formats.pdf) (`.vtk`),
> [VTU](https://vtk.org/Wiki/VTK_XML_Formats) (`.vtu`),
> [WKT](https://en.wikipedia.org/wiki/Well-known_text_representation_of_geometry) ([TIN](https://en.wikipedia.org/wiki/Triangulated_irregular_network)) (`.wkt`),
> [XDMF](https://xdmf.org/index.php/XDMF_Model_and_Format) (`.xdmf`, `.xmf`).

## What meshlane adds over meshio

- **OpenFOAM polyMesh reader and writer**: reads ASCII and binary, arbitrary cell types
  (tri / quad / polyhedra); writes ASCII or binary polyMesh with boundary patches taken
  from the face groups (MED, Gmsh...), e.g. `meshlane convert mesh.med case/case.foam`
  then `meshlane binary case/case.foam`.
- **Ansys/APDL** `.inp` / `.cdb` reader & writer for FEA interoperability.
- **Ansys Fluent** `.msh` and `.msh.h5` (HDF5) reader: rebuilds the volume cells
  from the faces (tetra, pyramid, wedge, hexahedron, polyhedra; triangles, quads and
  polygons in 2D), ASCII and binary, with the named zones as groups.
- **Ansys Fluent** `.msh` writer, in the face-based layout Fluent reads: cell and
  face zones from the groups, zone types chosen by name (`zone_types`), polyhedra.
  `.msh` files are written as Gmsh by default: use `file_format="ansys"` (CLI:
  `--output-format ansys`) for Fluent.
- **CGNS** reader & writer (HDF5 files): unstructured and structured zones, linear
  and quadratic elements, MIXED sections and polyhedra (NGON_n/NFACE_n); boundary
  conditions and families as groups, flow solutions as point/cell data. Written files
  pass `cgnscheck`; `meshlane.cgns.read_multi`/`write_multi` keep one mesh per zone.
- **OpenVolumeMesh** `.ovm` reader & writer (tetra, pyramid, wedge and hexahedron
  cells), e.g. to convert the output of the [AlgoHex](https://github.com/cgg-bern/AlgoHex)
  hexahedral mesher.
- **MED/Salome improvements:**
  - multi-mesh files (several meshes in one `.med`)
  - polygon cell support, including ragged/Voronoi meshes
  - multi-timestep result fields, with `NDT`/`NOR`/`PDT` preserved
  - round-trip of mesh metadata, field units and component names
  - MED 4.1 bitmask metadata and HDF5 link-creation-order, so files stay
    readable by Salome / medfile / mdump
  - extended field data types (float32/64, int32/64)
  - robust handling of missing `FAS` / `NOEUD` / `GRO` sections and merged cell blocks
- **OBJ → STL for snappyHexMesh**: the OBJ reader resolves relative (negative) face
  indices, as written by the QGIS 3D scene export, and keeps the `o`/`g` names as cell
  sets; the ASCII STL writer triangulates quads and polygons and writes one named
  `solid` per cell set, which snappyHexMesh reads as separate regions (the STL reader
  reads them back as cell sets).
- Encoding and parsing robustness fixes (Latin-1 metadata, group name parsing).

## Installation

meshlane is available [on PyPI](https://pypi.org/project/meshlane/):

<!--pytest-codeblocks:skip-->

```sh
pip install meshlane[all]
```

(`[all]` pulls in the optional dependencies `netCDF4` and `h5py`, required for the
CGNS, H5M, MED and XDMF formats. By default only numpy is needed.)

To install from source instead:

<!--pytest-codeblocks:skip-->

```sh
git clone https://github.com/simvia-tech/meshlane.git
cd meshlane
pip install -e .[all]
```

## Usage

Command line:

<!--pytest-codeblocks:skip-->

```sh
meshlane convert    input.msh output.vtk   # convert between two formats
meshlane info       input.xdmf             # show some info about the mesh
meshlane compress   input.vtu              # compress the mesh file
meshlane decompress input.vtu              # decompress the mesh file
meshlane binary     input.msh              # convert to binary format
meshlane ascii      input.msh              # convert to ASCII format
```

`convert` can also scale and move the points (`--scale` first, then `--translate`) and
merge cell sets by name pattern. For instance, from a QGIS 3D scene export (coordinates
normalized, buildings split into tiles) to a named multi-solid STL in metres:

<!--pytest-codeblocks:skip-->

```sh
meshlane convert scene.obj site.stl --ascii \
    --scale 2.205 --translate 0 0 -2.4 \
    --merge-sets "buildings*:buildings" --merge-sets "Terrain*:terrain"
```

In Python, read a mesh:

<!--pytest-codeblocks:skip-->

```python
import meshlane

mesh = meshlane.read(
    filename,                # path, os.PathLike, or a buffer/open file
    # file_format="stl",     # optional; inferred from the extension
)
# mesh.points, mesh.cells, mesh.cells_dict, ...
```

Write a mesh:

```python
import meshlane

points = [
    [0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
    [1.0, 1.0], [2.0, 0.0], [2.0, 1.0],
]
cells = [
    ("triangle", [[0, 1, 2], [1, 3, 2]]),
    ("quad", [[1, 4, 5, 3]]),
]

mesh = meshlane.Mesh(
    points,
    cells,
    point_data={"T": [0.3, -1.2, 0.5, 0.7, 0.0, -3.0]},
    cell_data={"a": [[0.1, 0.2], [0.4]]},
)
mesh.write("foo.vtk")

# Or, equivalently:
meshlane.write_points_cells("foo.vtk", points, cells)
```

For both reading and writing you may pass `file_format=` explicitly (e.g. to force
ASCII over binary VTK).

### Time series

The [XDMF format](https://xdmf.org/index.php/XDMF_Model_and_Format) supports time
series sharing one mesh:

<!--pytest-codeblocks:skip-->

```python
with meshlane.xdmf.TimeSeriesWriter(filename) as writer:
    writer.write_points_cells(points, cells)
    for t in [0.0, 0.1, 0.21]:
        writer.write_data(t, point_data={"phi": data})
```

<!--pytest-codeblocks:skip-->

```python
with meshlane.xdmf.TimeSeriesReader(filename) as reader:
    points, cells = reader.read_points_cells()
    for k in range(reader.num_steps):
        t, point_data, cell_data = reader.read_data(k)
```

## Testing

<!--pytest-codeblocks:skip-->

```sh
tox
```

(Some test meshes are stored with Git LFS; run `git lfs pull` after cloning.)

## Relationship to meshio

meshlane is a fork of [meshio](https://github.com/nschloe/meshio). We kept the full
git history and authorship so the original work remains properly attributed. We
started a separate project, rather than only contributing upstream, to move faster
on the FEA/CFD interoperability features we need (code_aster, Ansys, code_saturne, OpenFOAM,
Salome, etc.) and to maintain them under active development.

meshio is no longer actively maintained. [Simvia](https://simvia.tech) is a company
willing to commit time and people to keep this project alive and moving forward.

## Contributing

Everyone is welcome, individuals and companies alike. If you want to help us keep
meshlane maintained, we would be glad to have you on board. We will do our best to
triage issues quickly and to give timely, constructive feedback on pull requests.

Huge thanks to Nico Schlömer and all meshio contributors for the foundation this
project is built on.

## License

meshlane is published under the [MIT license](https://github.com/simvia-tech/meshlane/blob/main/LICENSE.txt), the same as meshio.
Copyright is retained by the original meshio authors and the meshlane contributors.
