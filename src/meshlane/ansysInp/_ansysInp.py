"""
Autonomous I/O for the Ansys MAPDL "coded database" format (.cdb / .inp).

This module reads AND writes the format by directly parsing MAPDL blocks
(ET/ETBLOCK, NBLOCK, EBLOCK, CMBLOCK) and converting them to/from
the neutral pivot object meshlane.Mesh. No external dependencies nor passing
through another format.

"""
import re

import numpy as np

from .._exceptions import ReadError, WriteError
from .._files import open_file
from .._helpers import register_format
from .._mesh import Mesh, topological_dimension

# ----- Ansys type <-> meshlane type mappings -----
_FAMILY = {}
for _n in (5, 45, 70, 87, 90, 92, 95, 162, 185, 186, 187, 226, 227, 285):
    _FAMILY[_n] = "solid"
for _n in (28, 43, 63, 93, 131, 132, 181, 281):
    _FAMILY[_n] = "shell"
for _n in (25, 42, 77, 82, 182, 183, 223):
    _FAMILY[_n] = "plane"
for _n in (1, 3, 4, 21, 180, 188, 189, 288, 289):
    _FAMILY[_n] = "line"

_TO_MESHIO = {
    ("solid", 4): "tetra", ("solid", 10): "tetra10",
    ("solid", 8): "hexahedron", ("solid", 20): "hexahedron20",
    ("solid", 6): "wedge", ("solid", 15): "wedge15",
    ("solid", 5): "pyramid", ("solid", 13): "pyramid13",
    ("shell", 3): "triangle", ("shell", 6): "triangle6",
    ("shell", 4): "quad", ("shell", 8): "quad8",
    ("plane", 3): "triangle", ("plane", 6): "triangle6",
    ("plane", 4): "quad", ("plane", 8): "quad8",
    ("line", 2): "line", ("line", 3): "line3",
}

_FROM_MESHIO = {
    "tetra": 285, "tetra10": 187, "hexahedron": 185, "hexahedron20": 186,
    "wedge": 185, "wedge15": 186, "pyramid": 185, "pyramid13": 186,
    "triangle": 181, "triangle6": 281, "quad": 181, "quad8": 281,
    "line": 188, "line3": 189,
}

# 2D (plane) model: surface elements become PLANE182 (linear) / PLANE183 (quadratic),
# not shells. The 1D blocks are boundary edges that carry boundary conditions, not
# structural members of the analysis, so write() keeps their groups as node components
# instead of writing the edges as elements.
_FROM_MESHIO_PLANE = {
    "triangle": 182, "triangle6": 183,
    "quad": 182, "quad8": 183,
}

# PLANE183 KEYOPT(1) sets the shape: 1 = 6-node triangle, 0 = 8-node quad. Without
# it ANSYS assumes the quad form and the element won't initialize.
_PLANE183_KEYOPT1 = {"triangle6": 1, "quad8": 0}

# ANSYS contact/target elements (TARGE169/170, CONTA171-178) overlay the solid
# faces and read as flat, zero-volume solids, so they are skipped.
_CONTACT = {169, 170, 171, 172, 173, 174, 175, 176, 177, 178}


def _degenerate8(n):
    # ANSYS fills all 8 hex slots even for a tet/wedge/pyramid, repeating node
    # ids to do it (a tet is written "I J K K M M M M"). Which slots repeat tells
    # the real shape: return it with just its distinct nodes.
    top = n[4] == n[5] == n[6] == n[7]
    if top and n[2] == n[3]:
        return "tetra", [n[0], n[1], n[2], n[4]]
    if top:
        return "pyramid", [n[0], n[1], n[2], n[3], n[4]]
    if n[2] == n[3] and n[6] == n[7]:
        return "wedge", [n[0], n[1], n[2], n[4], n[5], n[6]]
    return "hexahedron", n


def _degenerate20(n):
    # The quadratic twin of _degenerate8: n[0:8] are corners, n[8:20] the 12
    # edge midpoints. Corners fold the same way and keep each real edge's
    # midpoint, taken from ANSYS's edge order (bottom 8-11, top 12-15,
    # verticals 16-19).
    top = n[4] == n[5] == n[6] == n[7]
    if top and n[2] == n[3]:
        return "tetra10", [n[0], n[1], n[2], n[4],
                           n[8], n[9], n[11], n[16], n[17], n[18]]
    if top:
        return "pyramid13", [n[0], n[1], n[2], n[3], n[4],
                             n[8], n[9], n[10], n[11], n[16], n[17], n[18], n[19]]
    if n[2] == n[3] and n[6] == n[7]:
        return "wedge15", [n[0], n[1], n[2], n[4], n[5], n[6],
                           n[8], n[9], n[11], n[12], n[13], n[15],
                           n[16], n[17], n[18]]
    return "hexahedron20", n


def _degenerate_quad(n):
    # ANSYS writes a triangular shell/plane as a quad with a repeated corner
    # (node 3 = node 4). 4 nodes -> triangle, 8 nodes -> triangle6.
    if len(n) == 4:
        if n[2] == n[3]:
            return "triangle", [n[0], n[1], n[2]]
        return "quad", n
    if n[2] == n[3]:
        return "triangle6", [n[0], n[1], n[2], n[4], n[5], n[7]]
    return "quad8", n


def _int_width(fmt):
    m = re.search(r"(\d+)i(\d+)", fmt, re.IGNORECASE)
    return int(m.group(2)) if m else 0


def _int_count(fmt):
    # number of integer fields in a block format, e.g. 3 in "(3i9,6e21...)"
    m = re.search(r"(\d+)i(\d+)", fmt, re.IGNORECASE)
    return int(m.group(1)) if m else 1


def _real_width(fmt):
    m = re.search(r"(\d+)[eg](\d+)\.", fmt, re.IGNORECASE)
    return int(m.group(2)) if m else 0


def _resolve_int(tok, params):
    # An ET/TYPE token may be a literal (e.g. "185"), or a *SET name (e.g."tid").
    # Return its int value, or None if the name was never set.
    tok = tok.split("!")[0].strip()
    try:
        return int(float(tok))
    except ValueError:
        return params.get(tok.upper())


def _resolve_etype(tok, params):
    # The type token of an ET command may be the numeric type (e.g. "183"), a
    # *SET parameter, or the ANSYS element NAME (e.g. "PLANE183", "SOLID185").
    # Element names are <letters><number>, so fall back to the trailing number.
    v = _resolve_int(tok, params)
    if v is not None:
        return v
    m = re.search(r"(\d+)\s*$", tok.split("!")[0].strip())
    return int(m.group(1)) if m else None


def _slice_ints(line, width):
    out = []
    line = line.rstrip("\n")
    for i in range(0, len(line), width):
        chunk = line[i:i + width].strip()
        if chunk:
            try:
                out.append(int(chunk))
            except ValueError:
                # Non numerical chunk, ignore (e.g. "R5.3" in "N,R5.3,LOC,...")
                break
    return out


def _slice_reals(s, width):
    out = []
    for i in range(0, len(s), width):
        chunk = s[i:i + width].strip()
        if chunk:
            out.append(float(chunk))
    return out

def _is_data_line(line):
    s = line.strip()
    if not s:
        return False
    
    up = s.upper()

    _KEYWORDS = (
        "FINISH", "NBLOCK", "EBLOCK", "CMBLOCK", "ETBLOCK",
        "/PREP7", "/SOLU", "/POST1", "/EOF",
        "KEYOPT", "MPDATA", "MPTEMP", "LOCAL", "SECBLOCK",
        "RLBLOCK", "DBLOCK", "FBLOCK", "SFEBLOCK",
    )
    for kw in _KEYWORDS:
        if up.startswith(kw):
            return False
        
    if re.match(r"^[A-Z]{1,8},", up):
        return False

    if s.startswith("!") or s.startswith("/"):
        return False

    return True
    

# READ
def read(filename):
    with open_file(filename, "r") as f:
        lines = f.read().splitlines()
    return _read_lines(lines)


def _read_lines(lines):
    etype_lib, node_id, coords, elements = {}, [], [], []
    node_comps, elem_comps = {}, {}
    params = {}
    saw_block = False
    active_type = None
    i, n = 0, len(lines)
    while i < n:
        line = lines[i].strip()
        up = line.upper()

        # Track the active element type. In COMPACT EBLOCKs the type is not on each
        # element line, it is whatever the last TYPE command set. TYPE may share a
        # line with other commands, e.g. "MAT,1 $ TYPE,1 $ REAL,1 $ SECNUM,1".
        if "TYPE," in up:
            for part in up.split("$"):
                part = part.strip()
                if part.startswith("TYPE,"):
                    try:
                        active_type = int(part.split(",")[1].split("!")[0])
                    except (ValueError, IndexError):
                        pass

        if up.startswith("*SET,"):
            # APDL parameter (e.g. *set,tid,4), so ET lines can name a type by
            # parameter, like "et,tid,170".
            p = line.split(",")
            if len(p) >= 3:
                val = _resolve_int(p[2], params)
                if val is not None:
                    params[p[1].strip().upper()] = val
            i += 1
        elif up.startswith("ET,"):
            p = line.split(",")
            if len(p) >= 3:
                tid = _resolve_int(p[1], params)
                num = _resolve_etype(p[2], params)
                if tid is not None and num is not None:
                    etype_lib[tid] = num
            i += 1
        elif up.startswith("ETBLOCK"):
            saw_block = True
            ntypes = int(line.split(",")[1].split("!")[0].strip())
            iw = _int_width(lines[i + 1]) or 9
            i += 2
            got = 0
            while i < n and got < ntypes:
                if not _is_data_line(lines[i]):
                    break
                v = _slice_ints(lines[i], iw)
                if v and v[0] == -1:
                    i += 1
                    break
                if len(v) >= 2:
                    etype_lib[v[0]] = v[1]
                    got += 1
                i += 1
        elif up.startswith("NBLOCK"):
            saw_block = True
            iw = _int_width(lines[i + 1]) or 9
            rw = _real_width(lines[i + 1]) or 20
            n_int = _int_count(lines[i + 1]) or 1
            i += 2
            while i < n:
                l = lines[i]
                s = l.strip().upper()
                if s.startswith("N,") or s.startswith("-1") or s == "":
                    i += 1
                    break
                if not _is_data_line(l):
                    break
                try:
                    nid = int(l[0:iw])
                except ValueError:
                    i += 1
                    continue
                if nid < 0:
                    i += 1
                    break

                rs = (_slice_reals(l[n_int * iw:], rw) + [0.0, 0.0, 0.0])[:3]
                node_id.append(nid)
                coords.append(rs)
                i += 1
        elif up.startswith("EBLOCK") and "COMPACT" in up:
            # COMPACT EBLOCK: rows are "elem_id node1 ... nodeN" (no per-element
            # header) and the type is the active TYPE. Read the whole block as one
            # integer stream and split it by the element count from the header.
            # This also handles elements that wrap across lines (e.g. a 20-node hex).
            saw_block = True
            parts = [p.strip() for p in up.split(",")]
            try:
                num_elem = int(parts[4].split("!")[0])
            except (IndexError, ValueError):
                num_elem = 0
            iw = _int_width(lines[i + 1]) or 9
            i += 2
            flat = []
            while i < n:
                l = lines[i]
                if l.strip().startswith("-1"):
                    i += 1
                    break
                if not _is_data_line(l):
                    break
                flat += _slice_ints(l, iw)
                i += 1
            if num_elem and flat and len(flat) % num_elem == 0:
                rec = len(flat) // num_elem
                for k in range(num_elem):
                    chunk = flat[k * rec:(k + 1) * rec]
                    elements.append((active_type, chunk[0], chunk[1:]))
            elif flat:
                raise ReadError(
                    "COMPACT EBLOCK: cannot determine node count "
                    f"({len(flat)} integers for {num_elem} elements)."
                )
        elif up.startswith("EBLOCK"):
            # SOLID EBLOCK: each element line is a fixed header
            # (material, type, ..., node count, elem_id) followed by the node
            # numbers, which continue on the next line if they don't all fit.
            saw_block = True
            iw = _int_width(lines[i + 1]) or 9
            i += 2
            while i < n:
                l = lines[i]
                if l.strip().startswith("-1"):
                    i += 1
                    break
                if not _is_data_line(l):
                    break

                fields = _slice_ints(l, iw)
                if not fields:
                    i += 1
                    continue
                etype_local, nnodes, elem_id = fields[1], fields[8], fields[10]
                nodes = fields[11:]
                i += 1
                while len(nodes) < nnodes and i < n:
                    next_1 = lines[i]
                    if not _is_data_line(next_1):
                        break
                    if next_1.strip().startswith("-1"):
                        break
                    nodes += _slice_ints(lines[i], iw)
                    i += 1
                elements.append((etype_local, elem_id, nodes[:nnodes]))
        elif up.startswith("CMBLOCK"):
            saw_block = True
            p = line.split(",")
            cname = p[1].strip()
            entity = p[2].strip().upper()
            numitems = int(p[3].split("!")[0].strip())
            iw = _int_width(lines[i + 1]) or 10
            i += 2
            items = []
            while i < n and len(items) < numitems:
                if not _is_data_line(lines[i]):
                    break
                items += _slice_ints(lines[i], iw)
                i += 1
            items = items[:numitems]
            expanded, prev = [], None
            for it in items:
                if it < 0:
                    if prev is None:
                        raise ReadError(
                            f"Invalid CMBLOCK '{cname}': range marker "
                            "(negative value) before any base value."
                        )
                    expanded += list(range(prev + 1, -it + 1))
                    prev = -it
                else:
                    expanded.append(it)
                    prev = it
            dest = node_comps if entity.startswith("NODE") else elem_comps
            dest[cname] = expanded
        else:
            i += 1

    if not saw_block:
        raise ReadError("No MAPDL block (NBLOCK/EBLOCK/CMBLOCK) found.")
    return _build_mesh(etype_lib, node_id, coords, elements, node_comps, elem_comps)


def _resolve_type(ansys_num, nodes):
    # Element type from (family, node count). Degenerate elements (shapes ANSYS
    # stores with repeated nodes) collapse to their real type: solids to
    # tet/wedge/pyramid, shells/planes to triangle.
    family = _FAMILY.get(ansys_num, "solid")
    if family == "solid" and len(nodes) == 8:
        return _degenerate8(nodes)
    if family == "solid" and len(nodes) == 20:
        return _degenerate20(nodes)
    if family in ("shell", "plane") and len(nodes) in (4, 8):
        return _degenerate_quad(nodes)
    key = (family, len(nodes))
    if key not in _TO_MESHIO:
        raise ReadError(f"Unsupported type: Ansys {ansys_num} with {len(nodes)} nodes.")
    return _TO_MESHIO[key], nodes


def _is_plane_model(families, points):
    # True when the mesh is a 2D plane model, so it can be returned with 2D points
    # (and later re-exported as PLANE rather than shell/solid). Requires plane-family
    # elements, no solid or shell (boundary lines are fine), and all nodes flat in z.
    if "plane" not in families or (families & {"solid", "shell"}):
        return False
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        return False
    scale = float(np.ptp(points[:, :2])) if points.size else 0.0
    return bool(np.all(np.abs(points[:, 2]) <= 1e-9 + 1e-6 * scale))


def _build_mesh(etype_lib, node_id, coords, elements, node_comps, elem_comps):
    points = np.array(coords, dtype=float)
    nid_to_index = {nid: k for k, nid in enumerate(node_id)}
    blocks, eid_to_loc = {}, {}
    families = set()
    for etype_local, elem_id, nodes in elements:
        ansys_num = etype_lib.get(etype_local)
        if ansys_num in _CONTACT:
            continue  # drop ANSYS contact/target overlays (see _CONTACT)
        families.add(_FAMILY.get(ansys_num, "solid"))
        mtype, nodes = _resolve_type(ansys_num, nodes)
        blocks.setdefault(mtype, [])
        eid_to_loc[elem_id] = (mtype, len(blocks[mtype]))
        blocks[mtype].append([nid_to_index[x] for x in nodes])
    cells = [(t, np.array(c, dtype=int)) for t, c in blocks.items()]
    order = [t for t, _ in cells]

    if _is_plane_model(families, points):
        points = points[:, :2]

    point_sets = {
        name: np.array([nid_to_index[x] for x in ids if x in nid_to_index], dtype=int)
        for name, ids in node_comps.items()
    }
    cell_sets = {}
    for name, ids in elem_comps.items():
        per = [[] for _ in order]
        for eid in ids:
            if eid in eid_to_loc:
                t, loc = eid_to_loc[eid]
                per[order.index(t)].append(loc)
        cell_sets[name] = [np.array(p, dtype=int) for p in per]
    return Mesh(points, cells, point_sets=point_sets, cell_sets=cell_sets)


# Write: ET/ETBLOCK and NBLOCK blocks are written first, then EBLOCK, then CMBLOCK.
def write(filename, mesh):
    pts = mesh.points
    is_2d = pts.shape[1] == 2
    if is_2d:
        pts = np.column_stack([pts, np.zeros(len(pts))])

    # 2D model: only surface blocks become PLANE elements; 0D/1D blocks are set
    # aside (by original index) so their groups become node components below.
    # 3D: write every block (historic behavior).
    emap = _FROM_MESHIO_PLANE if is_2d else _FROM_MESHIO
    kept, dropped = [], []  # each: (original_block_index, CellBlock)
    for bi, b in enumerate(mesh.cells):
        is_surface = (not is_2d) or topological_dimension.get(b.type, 3) == 2
        if is_surface:
            if b.type not in emap:
                raise WriteError(f"Unhandled meshlane type: {b.type}")
            kept.append((bi, b))
        else:
            dropped.append((bi, b))

    type_slot = {}
    for _, b in kept:
        type_slot.setdefault(b.type, len(type_slot) + 1)

    with open_file(filename, "w") as f:
        f.write("/PREP7\n")
        for t, slot in type_slot.items():
            f.write(f"ET,{slot},{emap[t]}\n")
            if emap[t] == 183:
                f.write(f"KEYOPT,{slot},1,{_PLANE183_KEYOPT1[t]}\n")
        nn = len(pts)
        f.write(f"NBLOCK,6,SOLID,{nn},{nn}\n(3i9,6e20.13)\n")
        for k, (x, y, z) in enumerate(pts):
            f.write(f"{k+1:9d}{0:9d}{0:9d}" + "% .13E% .13E% .13E" % (x, y, z) + "\n")
        f.write("N,R5.3,LOC,      -1,\n")

        ntot = sum(len(b.data) for _, b in kept)
        f.write(f"EBLOCK,19,SOLID,{ntot},{ntot}\n(19i9)\n")
        eid = 0
        loc_to_eid = {}  # (original_block_index, local_index) -> element id
        for bi, b in kept:
            slot = type_slot[b.type]
            # SHELL181 represents a triangle by assigning the same node to K and L.
            triangular_shell = b.type == "triangle" and emap[b.type] == 181
            for li, conn in enumerate(b.data):
                eid += 1
                loc_to_eid[(bi, li)] = eid
                nodes = [int(x) + 1 for x in conn]
                if triangular_shell:
                    nodes.append(nodes[-1])
                first = [1, slot, 1, 1, 0, 0, 0, 0, len(nodes), 0, eid] + nodes[:8]
                f.write("".join(f"{v:9d}" for v in first) + "\n")
                if len(nodes) > 8:
                    f.write("".join(f"{v:9d}" for v in nodes[8:]) + "\n")
        f.write(f"{-1:9d}\n")

        # dropped (boundary) block connectivity, by original index, for node components
        dropped_conn = {bi: b.data for bi, b in dropped}

        for name, ids in mesh.point_sets.items():
            vals = [int(x) + 1 for x in ids]
            f.write(f"CMBLOCK,{name},NODE,{len(vals):9d}\n(8i10)\n")
            _write_items(f, vals)
        for name, blocks in mesh.cell_sets.items():
            elem_vals = sorted(
                loc_to_eid[(bi, int(li))]
                for bi, arr in enumerate(blocks)
                for li in np.asarray(arr).tolist()
                if (bi, int(li)) in loc_to_eid
            )
            if elem_vals:
                # group with real elements -> element component
                f.write(f"CMBLOCK,{name},ELEM,{len(elem_vals):9d}\n(8i10)\n")
                _write_items(f, elem_vals)
                continue
            # pure boundary group -> node component
            node_vals = set()
            for bi, arr in enumerate(blocks):
                if bi in dropped_conn:
                    for li in np.asarray(arr).tolist():
                        node_vals.update(int(x) + 1 for x in dropped_conn[bi][int(li)])
            if node_vals:
                nv = sorted(node_vals)
                f.write(f"CMBLOCK,{name},NODE,{len(nv):9d}\n(8i10)\n")
                _write_items(f, nv)
        f.write("FINISH\n")


def _write_items(f, vals):
    for i in range(0, len(vals), 8):
        f.write("".join(f"{v:10d}" for v in vals[i:i + 8]) + "\n")


register_format("ansysInp", [".cdb", ".inp"], read, {"ansysInp": write})
