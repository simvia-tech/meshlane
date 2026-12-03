"""
I/O for the Wavefront .obj file format, cf.
<https://en.wikipedia.org/wiki/Wavefront_.obj_file>.
"""

import datetime

import numpy as np

from ..__about__ import __version__
from .._exceptions import WriteError
from .._files import open_file
from .._helpers import register_format
from .._mesh import CellBlock, Mesh


def read(filename):
    with open_file(filename, "r") as f:
        mesh = read_buffer(f)
    return mesh


def read_buffer(f):
    """Read a Wavefront OBJ stream.

    Face vertex indices may be absolute (1-based) or relative (negative, counted back
    from the last vertex read so far, as written by QGIS and other exporters). The names
    of the ``o`` (object) and ``g`` (group) statements are kept as ``cell_sets``; faces
    before any ``o``/``g`` statement belong to no set.
    """
    points = []
    vertex_normals = []
    texture_coords = []
    face_groups = []
    face_group_ids = []
    face_group_names = []
    face_group_id = -1
    name = None
    while True:
        line = f.readline()

        if not line:
            # EOF
            break

        strip = line.strip()

        if len(strip) == 0 or strip[0] == "#":
            continue

        split = strip.split()

        if split[0] == "v":
            points.append([float(item) for item in split[1:4]])
        elif split[0] == "vn":
            vertex_normals.append([float(item) for item in split[1:]])
        elif split[0] == "vt":
            texture_coords.append([float(item) for item in split[1:]])
        elif split[0] == "s":
            # "s 1" or "s off" controls smooth shading
            pass
        elif split[0] == "f":
            n_points = len(points)
            dat = []
            for item in split[1:]:
                idx = int(item.split("/")[0])
                # 1-based absolute index, or negative index relative to the end
                dat.append(n_points + idx if idx < 0 else idx - 1)
            if len(face_groups) == 0 or (
                len(face_groups[-1]) > 0 and len(face_groups[-1][-1]) != len(dat)
            ):
                face_groups.append([])
                face_group_ids.append(face_group_id)
                face_group_names.append(name)

            face_groups[-1].append(dat)
        elif split[0] in ("g", "o"):
            # new group (g) or object (o): start a new block, named after it
            face_group_id += 1
            name = " ".join(split[1:]) if len(split) > 1 else None
            face_groups.append([])
            face_group_ids.append(face_group_id)
            face_group_names.append(name)
        else:
            # who knows
            pass

    # There may be empty groups, too. <https://github.com/nschloe/meshio/issues/770>
    # Remove them.
    keep = [k for k, f in enumerate(face_groups) if len(f) > 0]
    face_groups = [face_groups[k] for k in keep]
    face_group_ids = [face_group_ids[k] for k in keep]
    face_group_names = [face_group_names[k] for k in keep]

    points = np.array(points, dtype=float).reshape(-1, 3)
    texture_coords = np.array(texture_coords)
    vertex_normals = np.array(vertex_normals)
    point_data = {}
    # texture coordinates and normals are indexed separately in OBJ files: they are
    # only kept as point data when there is one per vertex
    if len(texture_coords) > 0 and len(texture_coords) == len(points):
        point_data["obj:vt"] = texture_coords
    if len(vertex_normals) > 0 and len(vertex_normals) == len(points):
        point_data["obj:vn"] = vertex_normals

    # convert to numpy arrays
    face_groups = [np.array(f) for f in face_groups]
    cell_data = {"obj:group_ids": []}
    cells = []
    for f, gid in zip(face_groups, face_group_ids):
        if f.shape[1] == 3:
            cells.append(CellBlock("triangle", f))
        elif f.shape[1] == 4:
            cells.append(CellBlock("quad", f))
        else:
            cells.append(CellBlock("polygon", f))
        cell_data["obj:group_ids"].append(np.full(len(f), gid, dtype=int))

    cell_sets = {}
    for k, (f, set_name) in enumerate(zip(face_groups, face_group_names)):
        if set_name is None:
            continue
        if set_name not in cell_sets:
            cell_sets[set_name] = [np.array([], dtype=int) for _ in face_groups]
        cell_sets[set_name][k] = np.arange(len(f))

    return Mesh(
        points, cells, point_data=point_data, cell_data=cell_data, cell_sets=cell_sets
    )


def write(filename, mesh):
    for c in mesh.cells:
        if c.type not in ["triangle", "quad", "polygon"]:
            raise WriteError(
                "Wavefront .obj files can only contain triangle or quad cells."
            )

    with open_file(filename, "w") as f:
        f.write(
            "# Created by meshlane v{}, {}\n".format(
                __version__, datetime.datetime.now().isoformat()
            )
        )
        for p in mesh.points:
            f.write(f"v {p[0]} {p[1]} {p[2]}\n")

        if "obj:vn" in mesh.point_data:
            dat = mesh.point_data["obj:vn"]
            fmt = "vn " + " ".join(["{}"] * dat.shape[1]) + "\n"
            for vn in dat:
                f.write(fmt.format(*vn))

        if "obj:vt" in mesh.point_data:
            dat = mesh.point_data["obj:vt"]
            fmt = "vt " + " ".join(["{}"] * dat.shape[1]) + "\n"
            for vt in dat:
                f.write(fmt.format(*vt))

        for cell_block in mesh.cells:
            fmt = "f " + " ".join(["{}"] * cell_block.data.shape[1]) + "\n"
            for c in cell_block.data:
                f.write(fmt.format(*(c + 1)))


register_format("obj", [".obj"], read, {"obj": write})
