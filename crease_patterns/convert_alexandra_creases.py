"""
Convert Miura-Ori CSVs (Alexandra's format: nodes/edges/angles/boundary loops,
stored column-major 3-rows-per-point) into the AeroOrigami crease format.

Alexandra's files store data column-major (3 rows × N cols) in separate files
for nodes, edges, angles, and boundary loops.  This script transposes and
merges them into a single row-major CSV per region.

The low-level conversion (`convert_region`) is naming-agnostic — callers pass
the exact filenames for nodes/edges/angles/boundary loops. Dataset-specific
wrappers below (`convert_alexandra_dgb`, `convert_radmap`) build those
filenames for each source's naming convention.

Run from this directory:
    python convert_alexandra_creases.py
"""

import csv
import math
from pathlib import Path

HERE = Path(__file__).parent

# ── Helpers ───────────────────────────────────────────────────────────────────

def _read_csv_float(filepath: Path) -> list[list[float]]:
    """Read a headerless CSV; return list of rows as float lists."""
    with open(filepath, newline="") as f:
        return [[float(v) for v in row] for row in csv.reader(f) if row]


def _points_from_matrix(mat: list[list[float]]) -> list[tuple[float, float, float]]:
    """
    Node matrices are 3 rows × N cols (row 0 = x, 1 = y, 2 = z).
    Return a list of N (x, y, z) tuples.
    """
    xs, ys, zs = mat[0], mat[1], mat[2]
    return [(xs[i], ys[i], zs[i]) for i in range(len(xs))]


def _boundary_segments(pts: list[tuple]) -> list[tuple[tuple, tuple]]:
    """Connect N ordered boundary points into N closed-loop segments."""
    n = len(pts)
    return [(pts[i], pts[(i + 1) % n]) for i in range(n)]


def _write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x1", "y1", "z1", "x2", "y2", "z2", "angle", "type"])
        writer.writerows(rows)


def _summarise(name: str, rows: list) -> None:
    n_m = sum(1 for r in rows if r[7] == "C" and r[6] >= 0)
    n_v = sum(1 for r in rows if r[7] == "C" and r[6] <  0)
    n_b = sum(1 for r in rows if r[7] == "B")
    print(f"  {name}: {n_m} mountain, {n_v} valley, {n_b} boundary")


# ── Generic single-region conversion ───────────────────────────────────────────

def convert_region(
    src_dir:        Path,
    out_path:       Path,
    *,
    nodes:          str,
    edges:          str,
    angles:         str,
    boundary_loops: list[str],
    offset:         tuple[float, float, float] = (0.0, 0.0, 0.0),
    angle_sign:     float = 1.0,
) -> None:
    """
    Convert one region's Alexandra-format Miura-Ori CSVs to the AeroOrigami
    crease format.

    nodes/edges/angles/boundary_loops are filenames (relative to src_dir).
    Any number of closed boundary loops may be given — e.g. one loop each for
    a disk's outer edge + inner vent, or a band's top + bottom rims.
    NaN angles mark panel-boundary edges with no fold target — written as
    type 'B' rather than a fold ('C').

    offset : added to every point. Some source patterns are defined in a flat
    local frame (e.g. z=0) and need translating into the physical mesh's
    global frame (e.g. the DGB disk plane at z=47.5) before crease-to-mesh
    matching in remesh() will work.

    angle_sign : multiplied onto every non-NaN fold angle (1.0 or -1.0). Use
    this when a source's regions disagree on mountain/valley sign convention
    — applied here at conversion time rather than by editing the raw CSVs, so
    Alexandra's exports stay untouched and the flip can't be double-applied
    or forgotten. See convert_flasher for the current case.
    """
    pts        = _points_from_matrix(_read_csv_float(src_dir / nodes))
    edge_idx   = _read_csv_float(src_dir / edges)   # 2 × M, 1-based node indices
    fold_angle = _read_csv_float(src_dir / angles)  # 1 × M

    dx, dy, dz = offset
    def _shift(p: tuple[float, float, float]) -> tuple[float, float, float]:
        return (p[0] + dx, p[1] + dy, p[2] + dz)

    rows = []
    for i, angle in enumerate(fold_angle[0]):
        n1 = int(edge_idx[0][i]) - 1
        n2 = int(edge_idx[1][i]) - 1
        p1, p2 = _shift(pts[n1]), _shift(pts[n2])
        if math.isnan(angle):
            rows.append([*p1, *p2, 0.0, "B"])
        else:
            rows.append([*p1, *p2, angle_sign * angle, "C"])

    for loop_file in boundary_loops:
        loop_pts = [_shift(p) for p in _points_from_matrix(_read_csv_float(src_dir / loop_file))]
        for p1, p2 in _boundary_segments(loop_pts):
            rows.append([*p1, *p2, 0.0, "B"])

    _write_csv(out_path, rows)
    _summarise(out_path.name, rows)


# ── Dataset-specific wrappers ────────────────────────────────────────────────

def convert_alexandra_dgb(src_dir: Path, out_dir: Path) -> None:
    """
    Alexandra's original DGB disk+band Miura-Ori CSVs (`miura_N40_*` naming).

    Outputs:
      dgb_disk_creases.csv   — disk region (outer edge + inner vent boundary)
      dgb_band_creases.csv   — band region (top + bottom rim boundary)
    """
    convert_region(
        src_dir, out_dir / "dgb_disk_creases.csv",
        nodes="miura_N40_nodes.csv", edges="miura_N40_edges.csv",
        angles="miura_N40_angles.csv",
        boundary_loops=["miura_N40_edge.csv", "miura_N40_vent.csv"],
    )
    convert_region(
        src_dir, out_dir / "dgb_band_creases.csv",
        nodes="miura_N40_nodes_band.csv", edges="miura_N40_edges_band.csv",
        angles="miura_N40_angles_band.csv",
        boundary_loops=["miura_N40_bottom_band.csv", "miura_N40_top_band.csv"],
    )


def convert_radmap(
    src_dir: Path,
    out_dir: Path,
    density: str = "mid",
    z_offset: float = 47.5,
) -> None:
    """
    Radial-map single-region Miura-Ori CSVs (`map_*` naming).

    Unlike the DGB pattern, radmap has no separate band — one region covers
    the whole canopy (outer edge + inner vent boundary).

    density  : "" (base), "dense", or "mid" — selects e.g. map_nodes_mid.csv
               vs. map_nodes.csv / map_nodes_dense.csv.
    z_offset : the map_*.csv source is a flat local pattern at z=0; the DGB
               disk plane in dgb_mesh.fem sits at z=47.5 (matches
               dgb_disk_creases.csv), so this shifts the pattern to align.

    Output: radmap_disk_creases.csv (paired with radmap_band_creases.csv,
    generated separately by generate_band_creases.py from the fine mesh).
    """
    suf = f"_{density}" if density else ""
    convert_region(
        src_dir, out_dir / "radmap_disk_creases.csv",
        nodes=f"map_nodes{suf}.csv", edges=f"map_edges{suf}.csv",
        angles=f"map_angles{suf}.csv",
        boundary_loops=[f"map_edge{suf}.csv", f"map_vent{suf}.csv"],
        offset=(0.0, 0.0, z_offset),
    )


def convert_miura(src_dir: Path, out_dir: Path, variant: str = "v2") -> None:
    """
    Miura-flat disk+band Miura-Ori CSVs (`miura_flat_alpha85_*` naming).

    Unlike radmap's disk, this source is already in the shared dgb_mesh.fem's
    global frame (disk z=47.5, band z=43.996-46.597, same x/y footprint as
    radmiura/radmap) — no z_offset needed.

    variant : "" (base), "v1", "v2", "dense", or "dense_v2" — selects e.g.
              miura_flat_alpha85_v2_nodes.csv vs. miura_flat_alpha85_nodes.csv.

    Outputs:
      miura_disk_creases.csv   — disk region (outer edge + inner vent boundary)
      miura_band_creases.csv   — band region (top + bottom rim boundary)
    """
    suf    = f"_{variant}" if variant else ""
    prefix = f"miura_flat_alpha85_dense{suf}"
    convert_region(
        src_dir, out_dir / "miura_disk_creases.csv",
        nodes=f"{prefix}_nodes.csv", edges=f"{prefix}_edges.csv",
        angles=f"{prefix}_angles.csv",
        boundary_loops=[f"{prefix}_edge.csv", f"{prefix}_vent.csv"],
    )
    convert_region(
        src_dir, out_dir / "miura_band_creases.csv",
        nodes=f"{prefix}_nodes_band.csv", edges=f"{prefix}_edges_band.csv",
        angles=f"{prefix}_angles_band.csv",
        boundary_loops=[f"{prefix}_bottom_band.csv", f"{prefix}_top_band.csv"],
    )


def convert_flasher(src_dir: Path, out_dir: Path) -> None:
    """
    Flasher disk+band Miura-Ori CSVs (`flasher_N10_*` naming).

    Same "Alexandra format" as the other sources — edges.csv/angles.csv pair
    has NaN-angle rows for panel-internal triangulation edges (type 'B'),
    real mountain/valley fold edges otherwise. Already in dgb_mesh.fem's
    global frame (disk z=47.5, band z=43.9955-46.597) — no z_offset needed.

    Outputs:
      flasher_disk_creases.csv   — disk region (outer edge + inner vent boundary)
      flasher_band_creases.csv   — band region (top + bottom rim boundary)

    NOTE — missing band seam edge. Alexandra's exporter drops one edge from
    the band: the 10-fold symmetry means every hub edge should appear 10
    times, and one appears only 9 times (the sector that wraps back to node
    1). The pattern still meshes, so this does NOT surface as an error here —
    it shows up as one sector folding unlike the other nine. Repair the CSVs
    BEFORE converting:

        python fix_flasher_seam_edge.py --check    # is this export affected?
        python fix_flasher_seam_edge.py           # append the missing edge

    That script derives the edge and its fold angle from the 9 intact
    sectors, so it is correct for any resolution (do not hardcode the
    flasher_N10 values — looser's angle is pi/40, not 3.2201...). It is
    idempotent and backs up to *.csv.bak. See its docstring for the full
    write-up of the bug.

    NOTE — disk/band angle sign mismatch. Alexandra's disk angles use the
    opposite mountain/valley sign convention from her band angles (flagged
    2026-09-17). Available as an option — pass angle_sign=-1.0 to the disk's
    convert_region call below — but NOT applied by default yet (2026-09-18:
    decided to hold off flipping until we've talked to Alexandra). Flipping
    here rather than editing flasher_*_N10_angles.csv keeps her raw exports
    untouched and makes the flip apply fresh every run if/when it's turned on.
    """
    convert_region(
        src_dir, out_dir / "flasher_disk_creases.csv",
        nodes="flasher_looser_N10_nodes.csv", edges="flasher_looser_N10_edges.csv",
        angles="flasher_looser_N10_angles.csv",
        boundary_loops=["flasher_looser_N10_edge.csv", "flasher_looser_N10_vent.csv"],
        # angle_sign=-1.0,  # uncomment if disk mountain/valley convention needs flipping — see NOTE above
    )
    convert_region(
        src_dir, out_dir / "flasher_band_creases.csv",
        nodes="flasher_looser_N10_nodes_band.csv", edges="flasher_looser_N10_edges_band.csv",
        angles="flasher_looser_N10_angles_band.csv",
        boundary_loops=["flasher_looser_N10_bottom_band.csv", "flasher_looser_N10_top_band.csv"],
    )


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    alexandra_src = HERE / "radmiura" / "data" / "alexandra_csv_miura"
    if alexandra_src.is_dir():
        print("Converting Alexandra's DGB disk+band CSVs...")
        convert_alexandra_dgb(alexandra_src, HERE / "radmiura" / "data")
    else:
        print(f"Skipping DGB conversion — source not found: {alexandra_src}")

    print("Converting radmap CSVs (density='mid')...")
    convert_radmap(HERE / "radmap" / "csv", HERE / "radmap" / "data", density="mid")

    print("Converting miura CSVs (variant='v2')...")
    convert_miura(HERE / "miura" / "data", HERE / "miura" / "data", variant="v2")

    # Alexandra's flasher band export is missing its wrap-around seam edge —
    # run this first if these CSVs are a fresh export (see convert_flasher).
    # Uncomment to repair automatically, or run the script by hand:
    #     python fix_flasher_seam_edge.py --check
    # import fix_flasher_seam_edge
    # fix_flasher_seam_edge.repair_variant(
    #     HERE / "flasher" / "csv",
    #     fix_flasher_seam_edge.ACTIVE_VARIANT,
    #     check_only=False,
    # )

    print("Converting flasher CSVs...")
    convert_flasher(HERE / "flasher" / "csv", HERE / "flasher" / "data")

    print("Done.")
