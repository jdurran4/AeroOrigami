"""
Generate the radmap band crease pattern from the shared dgb_mesh.fem.

Unlike the disk (converted from Alexandra's map_*.csv, a flat local-frame
pattern needing a z-offset — see convert_radmap), the band gore-seam pattern
is derived directly from the fine mesh's Band_Edge_Leading / Band_Edge_Trailing
/ Band_Seams blocks, so it's already in the correct global frame.

Adapted from band_crease_generator2 (Origami_Parachute/origami/omesh.py),
which was written against a custom parse_fem_blocks() dict. Here `blocks` is
built from a pyaeroori Mesh instead: blocks[name]["TOPOLOGY"] is a list of
node-id lists, matching the shape the original function expects.

Needs dgb_mesh.fem (not distributed; see ../README.md). Run from crease_patterns/:
    python radmap/generate_band_creases.py
"""

import os
import sys
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # crease_patterns/

from pyaeroori import load_mesh
from pyaeroori.mesh import Mesh
from convert_alexandra_creases import _write_csv, _summarise

HERE = Path(__file__).parent


# ── Helpers ported from Origami_Parachute/origami/omesh.py ────────────────────

def snap_point(pt, tol=1e-8):
    return (round(pt[0] / tol) * tol, round(pt[1] / tol) * tol, round(pt[2] / tol) * tol)


def order_edges_into_loop(edges, tol=1e-8):
    """Order boundary edges head-to-tail so they form a closed polyline.
       Snaps points to tolerance grid first to avoid near-duplicate vertices."""
    snapped_edges = [(snap_point(p1, tol), snap_point(p2, tol)) for p1, p2 in edges]

    adj = {}
    for p1, p2 in snapped_edges:
        adj.setdefault(p1, []).append(p2)
        adj.setdefault(p2, []).append(p1)

    start = min(adj.keys(), key=lambda p: (round(p[0] / tol), round(p[1] / tol)))

    loop = []
    visited = set()
    current = start
    while True:
        neighbors = adj[current]
        next_node = None
        for n in neighbors:
            if (current, n) not in visited and (n, current) not in visited:
                next_node = n
                break
        if next_node is None:
            break
        loop.append((current, next_node))
        visited.add((current, next_node))
        current = next_node
        if current == start:
            break
    return loop


def _mesh_blocks_topology(mesh: Mesh, names: list[str]) -> dict:
    """blocks[name]["TOPOLOGY"] = list of node-id lists, same shape the
    original parse_fem_blocks()-based function expects."""
    return {
        name: {"TOPOLOGY": [mesh.elements[eid][1] for eid in mesh.blocks.get(name, [])]}
        for name in names
    }


# ── Band crease generator (adapted from omesh.py) ──────────────────────────────

def band_crease_generator2(blocks, nodes, plot=True, every_nth=2):
    """
    Generate clean crease data for the band canopy in 3D.

    Parameters
    ----------
    blocks : dict
        blocks[name]["TOPOLOGY"] for Band_Edge_Leading, Band_Edge_Trailing,
        Band_Seams — each a list of node-id lists (2 ids per 2-node element).
    nodes : dict
        Node dictionary {nid: (x,y,z)}.
    plot : bool
        If True, plots the crease pattern in 3D.
    every_nth : int
        Only fold every nth seam (should evenly divide the total seam count,
        80, so mountain/valley alternation wraps cleanly). Seams not selected
        are still included — as flat (type 'B', unfolded) seams, same as
        Alexandra's DGB pattern draws every gore. This keeps every gore's
        rim node in the mesh (so e.g. Suspension_Lines cables always have a
        real node to attach to — no floating disconnected node in Step 5)
        and keeps every panel a clean rectangle for Path A: a flat seam
        splits what would otherwise be one wide 2-gore panel into two
        properly planar 1-gore panels, rather than leaving an unsupported
        mid-panel rim point that made the panel a non-planar hexagon.

    Returns
    -------
    dict with leading_loop, trailing_loop, seam_groups, mountain, valley,
    flat, points
    """
    creases = {
        "leading_loop": [], "trailing_loop": [], "seam_groups": [],
        "mountain": [], "valley": [], "flat": [], "points": [],
    }
    all_points = set()

    def node_coords(nid):
        return snap_point(nodes[nid])

    def insert_points_into_polyline(loop_pts, seam_endpoints, tol=1e-6):
        new_loop = []
        n = len(loop_pts)
        for i in range(n - 1):
            p1, p2 = loop_pts[i], loop_pts[i + 1]
            new_loop.append(p1)
            v = np.array(p2) - np.array(p1)
            seg_len2 = np.dot(v, v)
            candidates = []
            for sp in seam_endpoints:
                w = np.array(sp) - np.array(p1)
                if all(min(p1[j], p2[j]) - tol <= sp[j] <= max(p1[j], p2[j]) + tol for j in range(3)):
                    cross = np.linalg.norm(np.cross(v, w))
                    if cross < tol:
                        t = np.dot(w, v) / seg_len2
                        if 0.0 < t < 1.0:
                            candidates.append((t, sp))
            candidates.sort(key=lambda x: x[0])
            for _, sp in candidates:
                new_loop.append(sp)
        new_loop.append(loop_pts[-1])
        return new_loop

    def rim_loop(edge_block_name, corner_points):
        """Rim loop filtered to `corner_points` — every gore corner (both
        drawn-fold and flat-seam), so every panel edge (1 gore wide) is a
        clean 4-vertex rectangle."""
        edges = [(node_coords(n1), node_coords(n2))
                 for n1, n2 in blocks[edge_block_name]["TOPOLOGY"]]
        loop = order_edges_into_loop(edges)
        loop_pts = [loop[0][0]] + [seg[1] for seg in loop]

        loop_pts = insert_points_into_polyline(loop_pts, corner_points, tol=1e-6)
        filtered = [p for p in loop_pts if p in corner_points]
        if filtered and filtered[0] != filtered[-1]:
            filtered.append(filtered[0])
        return filtered

    # --- gore seams: group contiguous 2-node elements into leading→trailing chains ---
    seam_groups = []
    seams = blocks.get("Band_Seams", {}).get("TOPOLOGY", [])
    current, last_end = [], None
    for n1, n2 in seams:
        p1, p2 = node_coords(n1), node_coords(n2)
        if last_end is not None and p1 != last_end:
            seam_groups.append(current)
            current = []
        if not current:
            current.append(p1)
        current.append(p2)
        last_end = p2
    if current:
        seam_groups.append(current)

    # simplify seams: only keep leading->trailing endpoints
    simple_seams = [[seam[0], seam[-1]] for seam in seam_groups if len(seam) >= 2]
    creases["seam_groups"] = simple_seams

    mv = 1  # start with mountain
    all_corners = set()  # every gore corner: drawn-fold + flat
    for i, seam in enumerate(simple_seams):
        if i % every_nth == 0:
            if mv == 1:
                creases["mountain"].append(seam)
                mv = 0
            else:
                creases["valley"].append(seam)
                mv = 1
        else:
            creases["flat"].append(seam)
        all_points.update(seam)
        all_corners.update(seam)

    creases["points"] = sorted(all_points)

    # --- leading / trailing rim loops: every gore corner, so each 1-gore
    # panel (bounded by 2 seams, drawn or flat, + top/bottom rim) is a
    # clean 4-vertex rectangle ---
    creases["leading_loop"] = rim_loop("Band_Edge_Leading", all_corners)
    all_points.update(creases["leading_loop"])
    creases["trailing_loop"] = rim_loop("Band_Edge_Trailing", all_corners)
    all_points.update(creases["trailing_loop"])

    if plot:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")
        for seam in creases["mountain"]:
            xs, ys, zs = zip(*seam)
            ax.plot(xs, ys, zs, "r-*", label="Mountain" if "Mountain" not in ax.get_legend_handles_labels()[1] else "")
        for seam in creases["valley"]:
            xs, ys, zs = zip(*seam)
            ax.plot(xs, ys, zs, "b-*", label="Valley" if "Valley" not in ax.get_legend_handles_labels()[1] else "")
        for seam in creases["flat"]:
            xs, ys, zs = zip(*seam)
            ax.plot(xs, ys, zs, "-*", color="gray", label="Flat" if "Flat" not in ax.get_legend_handles_labels()[1] else "")
        if creases["leading_loop"]:
            xs, ys, zs = zip(*creases["leading_loop"])
            ax.plot(xs, ys, zs, "ko-", linewidth=2, label="Leading Rim")
        if creases["trailing_loop"]:
            xs, ys, zs = zip(*creases["trailing_loop"])
            ax.plot(xs, ys, zs, "go-", linewidth=2, label="Trailing Rim")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.set_title("Band Origami Crease Pattern (3D)")
        ax.legend()
        ax.set_box_aspect([1, 1, 1])
        plt.show()

    return creases


# ── AeroOrigami CSV export ──────────────────────────────────────────────────────

def _closed_loop_segments(loop_pts: list) -> list[tuple]:
    """loop_pts is already closed (first == last) — consecutive pairs only."""
    return [(loop_pts[i], loop_pts[i + 1]) for i in range(len(loop_pts) - 1)]


def write_band_creases(
    mesh_file: Path,
    out_path:  Path,
    every_nth: int = 2,
    angle:     float = math.pi,
    plot:      bool = True,
) -> None:
    """
    Generate radmap's band crease CSV from the shared fine mesh.

    angle : fold-angle magnitude (radians) written for every mountain (+angle)
            and valley (-angle) gore seam.
    """
    mesh = load_mesh(mesh_file)
    blocks = _mesh_blocks_topology(
        mesh, ["Band_Edge_Leading", "Band_Edge_Trailing", "Band_Seams"]
    )
    creases = band_crease_generator2(blocks, mesh.nodes, plot=plot, every_nth=every_nth)

    rows = []
    for p1, p2 in creases["mountain"]:
        rows.append([*p1, *p2, angle, "C"])
    for p1, p2 in creases["valley"]:
        rows.append([*p1, *p2, -angle, "C"])
    for p1, p2 in creases["flat"]:
        rows.append([*p1, *p2, 0.0, "B"])
    for p1, p2 in _closed_loop_segments(creases["leading_loop"]):
        rows.append([*p1, *p2, 0.0, "B"])
    for p1, p2 in _closed_loop_segments(creases["trailing_loop"]):
        rows.append([*p1, *p2, 0.0, "B"])

    _write_csv(out_path, rows)
    _summarise(out_path.name, rows)


if __name__ == "__main__":
    write_band_creases(
        mesh_file=Path(os.environ.get("DGB_MESH", HERE.parent / "dgb_mesh.fem")),
        out_path=HERE / "data" / "radmap_band_creases.csv",
        every_nth=2,
        angle=math.pi,
        plot=True,
    )
