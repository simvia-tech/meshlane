"""
I/O for the STL format, cf.
<https://en.wikipedia.org/wiki/STL_(file_format)>.
"""

from __future__ import annotations

import io
import os

import numpy as np

from ..__about__ import __version__
from .._common import warn
from .._exceptions import ReadError
from .._files import open_file
from .._helpers import register_format
from .._mesh import CellBlock, Mesh


def read(filename):
    with open_file(filename, "rb") as f:
        # Checking if the file is ASCII format is normally done by checking if the
        # first 5 characters of the header is "solid".
        # ```
        # header = f.read(80).decode()
        # ```
        # Unfortunately, there are mesh files out there which are binary and still put
        # "solid" there.
        # A suggested alternative is to pretend the file is binary, read the
        # num_triangles and see if it matches the file size
        # (https://stackoverflow.com/a/7394842/353337).
        filesize_bytes = os.path.getsize(filename)
        if filesize_bytes < 80:
            return _read_ascii(f)

        f.read(80)
        # cast to Python int: numpy 2 (NEP 50) keeps the uint32 dtype, so
        # num_triangles * 50 overflows and wraps for large files.
        num_triangles = int(np.fromfile(f, count=1, dtype="<u4")[0])
        # for each triangle, one has 3 float32 (facet normal), 9 float32 (facet),
        # and 1 int16 (attribute count), 50 bytes in total
        if 84 + num_triangles * 50 == filesize_bytes:
            return _read_binary(f, num_triangles)

        # rewind: the "solid <name>" lines are read by _read_ascii
        f.seek(0)
        return _read_ascii(f)


# np.loadtxt is super slow
# Code adapted from <https://stackoverflow.com/a/8964779/353337>.
def iter_loadtxt(
    infile,
    skiprows: int = 0,
    comments: str | tuple[str, ...] = "#",
    dtype=float,
    usecols: tuple[int] | None = None,
):
    def iter_func():
        items = None
        for _ in range(skiprows):
            try:
                next(infile)
            except StopIteration:
                raise ReadError("EOF Skipped too many rows")

        for line in infile:
            line = line.decode().strip()
            if line.startswith(comments):
                continue
            # remove all text
            items = line.split()[-3:]
            usecols_ = range(len(items)) if usecols is None else usecols
            for idx in usecols_:
                yield dtype(items[idx])

        if items is None:
            iter_loadtxt.rowlength = 3
            return

        iter_loadtxt.rowlength = len(items) if usecols is None else len(usecols)

    data = np.fromiter(iter_func(), dtype=dtype)
    return data.reshape((-1, iter_loadtxt.rowlength))


def _read_ascii(f):
    # The file has the form
    # ```
    # solid foo
    #   facet normal 0.455194 -0.187301 -0.870469
    #    outer loop
    #     vertex 266.36 234.594 14.6145
    #     vertex 268.582 234.968 15.6956
    #     vertex 267.689 232.646 15.7283
    #    endloop
    #   endfacet
    #   # [...] more facets [...]
    # endsolid foo
    # ```
    # possibly with several solids one after the other. The coordinates are read by
    # iter_loadtxt, which skips the text; the solid names are collected in a first pass
    # and become cell sets.
    content = f.read()
    names, counts = _solid_names(content)

    data = iter_loadtxt(
        io.BytesIO(content),
        comments=("solid", "outer loop", "endloop", "endfacet", "endsolid"),
        # usecols=(1, 2, 3),
    )

    if data.shape[0] % 4 != 0:
        raise ReadError()

    # split off the facet normals
    facet_rows = np.zeros(len(data), dtype=bool)
    facet_rows[0::4] = True
    facet_normals = data[facet_rows]
    data = data[~facet_rows]

    cell_sets = {}
    if data.shape[0] == 0:
        points = []
        cells = {}
        cell_data = {}
    else:
        facets = np.split(data, data.shape[0] // 3)
        points, cells = data_from_facets(facets)
        cell_data = {"facet_normals": [facet_normals]}
        # one cell set per named solid (an unnamed single solid gives none)
        start = 0
        for name, count in zip(names, counts):
            if name:
                members = np.arange(start, start + count)
                if name in cell_sets:
                    members = np.concatenate([cell_sets[name][0], members])
                cell_sets[name] = [members]
            start += count

    return Mesh(points, cells, cell_data=cell_data, cell_sets=cell_sets)


def _solid_names(content: bytes) -> tuple[list[str], list[int]]:
    """Names of the solids of an ASCII STL file and their number of facets."""
    names, counts = [], []
    for raw in content.splitlines():
        line = raw.strip()
        if line.startswith(b"solid"):
            names.append(line[5:].decode(errors="replace").strip())
            counts.append(0)
        elif line.startswith(b"facet"):
            if not counts:
                names.append("")
                counts.append(0)
            counts[-1] += 1
    return names, counts


def data_from_facets(facets):
    # Now, all facets contain the point coordinate. Try to identify individual points
    # and build the data arrays.
    if len(facets) == 0:
        points = np.empty((0, 3), dtype=float)
        cells = []
    else:
        pts = np.concatenate(facets)
        # TODO equip `unique()` with a tolerance
        # Use return_index so we can use sort on `idx` such that the order is
        # preserved; see <https://stackoverflow.com/a/15637512/353337>.
        _, idx, inv = np.unique(pts, axis=0, return_index=True, return_inverse=True)
        k = np.argsort(idx)
        points = pts[idx[k]]
        inv_k = np.argsort(k)
        cells = [CellBlock("triangle", inv_k[inv].reshape(-1, 3))]
    return points, cells


def _read_binary(f, num_triangles: int):
    # for each triangle, one has 3 float32 (facet normal), 9 float32 (facet), and 1
    # int16 (attribute count)
    out = np.fromfile(
        f,
        count=num_triangles,
        dtype=np.dtype(
            [("normal", "<f4", (3,)), ("facet", "<f4", (3, 3)), ("attr count", "<i2")]
        ),
    )
    # discard normals, attribute count
    facets = out["facet"]
    # if not np.all(out["attr count"] == 0):
    #     print(out["attr count"])
    #     raise ReadError("Nonzero attr count")

    points, cells = data_from_facets(facets)
    return Mesh(points, cells)


def _triangulate(mesh):
    """Triangles of all surface cells, and the (block, cell) each one comes from.

    Quads and polygons are split into a fan of triangles from their first node; other
    cell types are discarded with a warning.
    """
    tris, origin = [], []
    discarded = set()
    for k, block in enumerate(mesh.cells):
        if block.type == "triangle":
            data = np.asarray(block.data)
            tris.append(data)
            origin.append(
                np.column_stack([np.full(len(data), k), np.arange(len(data))])
            )
        elif block.type in ("quad", "polygon"):
            groups = {}
            for i, cell in enumerate(block.data):
                groups.setdefault(len(cell), []).append(i)
            for n, idx in groups.items():
                cell_nodes = np.array([block.data[i] for i in idx]).reshape(-1, n)
                for j in range(1, n - 1):
                    tris.append(cell_nodes[:, [0, j, j + 1]])
                    origin.append(np.column_stack([np.full(len(idx), k), idx]))
        else:
            discarded.add(block.type)
    if discarded:
        warn(
            "STL can only write surface cells. Discarding "
            + ", ".join(sorted(discarded))
            + "."
        )
    if not tris:
        return np.empty((0, 3), dtype=int), np.empty((0, 2), dtype=int)
    return np.concatenate(tris), np.concatenate(origin)


def _solids(mesh, origin):
    """Split the triangles by cell set: list of (name, triangle indices).

    Each triangle goes to the first set that holds its cell; the triangles of no set
    form a last, unnamed solid.
    """
    owner = np.full(len(origin), -1)
    names = []
    for name, members in mesh.cell_sets.items():
        mask = np.zeros(len(origin), dtype=bool)
        for k, ids in enumerate(members):
            if ids is None or len(ids) == 0:
                continue
            in_block = origin[:, 0] == k
            mask |= in_block & np.isin(origin[:, 1], np.asarray(ids))
        if not mask.any():
            continue
        if (owner[mask] >= 0).any():
            warn(
                f"Cell set '{name}' overlaps a previous set: shared triangles are "
                "written in the first one only."
            )
        owner[mask & (owner < 0)] = len(names)
        names.append(name)
    solids = [(name, np.flatnonzero(owner == i)) for i, name in enumerate(names)]
    rest = np.flatnonzero(owner < 0)
    if len(rest) > 0 or not solids:
        solids.append(("", rest))
    return solids


def write(filename, mesh, binary=False, solids=True):
    """Write an STL file.

    Quads and polygons are triangulated. In ASCII files, each cell set becomes a named
    ``solid`` (as read by snappyHexMesh for instance); ``solids=False`` writes a single
    unnamed solid. Binary STL has no names: all triangles go to one solid.
    """
    tri, origin = _triangulate(mesh)
    if len(tri) == 0:
        warn("STL can only write triangle cells. No triangle cells found.")

    if mesh.points.shape[1] == 2:
        warn(
            "STL requires 3D points, but 2D points given. Appending 0 third component."
        )
        points = np.column_stack([mesh.points, np.zeros_like(mesh.points[:, 0])])
    else:
        points = mesh.points

    pts = points[tri] if len(tri) else np.empty((0, 3, 3))
    only_triangles = all(block.type == "triangle" for block in mesh.cells)
    if "facet_normals" in mesh.cell_data and only_triangles and len(tri):
        normals = np.concatenate(mesh.cell_data["facet_normals"])
    else:
        normals = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
        nrm = np.sqrt(np.einsum("ij,ij->i", normals, normals))
        nrm[nrm == 0.0] = 1.0
        normals = (normals.T / nrm).T

    if binary:
        if solids and mesh.cell_sets:
            warn("Binary STL has no solid names: cell sets are not written.")
        _write_binary(filename, pts, normals)
    else:
        groups = _solids(mesh, origin) if solids else [("", np.arange(len(pts)))]
        _write_ascii(filename, pts, normals, groups)


def _write_ascii(filename, pts, normals, groups=None):
    if groups is None:
        groups = [("", np.arange(len(pts)))]
    with open_file(filename, "w") as fh:
        for name, idx in groups:
            fh.write(f"solid {name}".rstrip() + "\n")
            for local_pts, normal in zip(pts[idx], normals[idx]):
                out = (
                    "\n".join(
                        [
                            "facet normal {} {} {}".format(*normal),
                            " outer loop",
                            "  vertex {} {} {}".format(*local_pts[0]),
                            "  vertex {} {} {}".format(*local_pts[1]),
                            "  vertex {} {} {}".format(*local_pts[2]),
                            " endloop",
                            "endfacet",
                        ]
                    )
                    + "\n"
                )
                fh.write(out)
            fh.write(f"endsolid {name}".rstrip() + "\n")


def _write_binary(filename, pts, normals):
    with open_file(filename, "wb") as fh:
        # 80 character header data
        msg = f"This file was generated by meshlane v{__version__}."
        msg += (79 - len(msg)) * "X"
        msg += "\n"
        fh.write(msg.encode())

        fh.write(np.array(len(pts)).astype("<u4"))

        dtype = np.dtype(
            [
                ("normal", ("<f4", 3)),
                ("points", ("<f4", (3, 3))),
                ("attr", "<u2"),
            ]
        )
        a = np.empty(len(pts), dtype=dtype)
        a["normal"] = normals
        a["points"] = pts
        a["attr"] = 0
        a.tofile(fh)


register_format("stl", [".stl"], read, {"stl": write})
