"""
Tie the flasher disk's vent-ring nodes to a common in-plane radius.

BACKGROUND
----------
The vent (the disk's central hole) is where all 10 gores converge, and it's
where the fold is hardest to control: a node that bends outward even one
element-edge-length out of the ring can collapse an adjacent element and
stall the Newton solve. The user's fix (2026-09-18): hold every vent-ring
node's radius within a tight tolerance of every other's — NOT pinned to a
fixed radius, just tied together, the same "tie, don't pin" idea as
flasher_valley_spines.py's z-tie.

WHY SELECT FROM THE BUILT MESH, NOT ALEXANDRA'S RAW vent.csv
--------------------------------------------------------------
Alexandra's raw flasher_looser_N10_vent.csv boundary loop has 107 points.
But flasher/run.py's vent_mesh_size refinement (2026-09-18, see
disk_mesh_size() there) asks Gmsh for ~0.025 m elements right at the vent,
so Gmsh subdivides that 107-point polyline further — the actual surrogate
ends up with ~270 nodes on the vent ring, not 107. Matching only the
original 107 points would silently exclude most of the newest, least-
constrained nodes right at the vent — plausibly the very ones bending out.
So this module selects directly off the built surrogate by geometry (a
narrow radius band around the vent, on the disk plane) rather than
resolving Alexandra's raw points the way the z-tie's spine points are
resolved. Verified 2026-09-18: the true ring sits at r in [0.7519, 0.7525],
with an 11mm gap before the next interior ring (0.7637) — an 0.005 m
default band sits safely inside that gap.

THE LINEARIZATION
------------------
Same first-order radius expansion min_radius already uses: for a node at
(x0, y0) with r0 = |(x0,y0)|, unit radial direction n = (x0, y0)/r0, and
in-plane displacement u = (ux, uy),
    r_new ≈ r0 + n·u
Tying two nodes i, j's radius within +-delta of EACH OTHER (their own raw
r0 need not be identical — small per-node variation in Alexandra's export
is expected, see the radii above) gives two opposing inequalities:
    (r0_i + n_i·u_i) - (r0_j + n_j·u_j) <=  delta
    (r0_j + n_j·u_j) - (r0_i + n_i·u_i) <=  delta
Each expands to a 4-term row (x,y per node) — more than add_physics's
"custom" LMPC type could express until its 2026-09-18 extension to accept
an explicit "terms" list; see that change in pyaeroori/physics.py.

USAGE (see flasher/run.py for the actual call site)
----------------------------------------------------
    from flasher_vent_ring import vent_nominal_geometry, build_vent_radius_tie_lmpc

    vent_r0, vent_z = vent_nominal_geometry(HERE / "csv", variant="flasher_looser_N10")
    vent_lmpc = build_vent_radius_tie_lmpc(surrogate, vent_r0, vent_z, delta=0.001)
    config.lmpc_rows.extend(add_physics(surrogate, ..., lmpc=vent_lmpc).lmpc_rows)
    # (or splice into the same add_physics(..., lmpc=[...]) call as the z-tie)

Run this file directly for a standalone check (needs a built surrogate —
see --pipeline-state):
    python flasher_vent_ring.py --pipeline-state flasher/sim_files/pipeline_state.pkl
"""

from __future__ import annotations

import argparse
import csv
import math
import pickle
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyaeroori.surrogate import Surrogate

HERE = Path(__file__).parent
CSV_DIR = HERE / "flasher" / "csv"
DEFAULT_VARIANT = "flasher_looser_N10"   # keep in sync with convert_flasher()

# Default radius band for isolating the vent ring on the built mesh. Verified
# 2026-09-18 against flasher_looser_N10 + the disk vent refinement in run.py:
# true ring at r in [0.7519, 0.7525], next interior ring starts at 0.7637 —
# an 11mm gap, so 0.005 m sits with comfortable margin on both sides.
# Retune only if the disk's overall scale or vent refinement changes a lot.
DEFAULT_RADIUS_BAND = 0.005
DEFAULT_Z_TOL        = 1e-3


# ── Reading the raw vent boundary CSV (for its nominal radius/z only) ────────

def _read_floats(path: Path) -> list[list[float]]:
    with open(path, newline="") as f:
        return [[float(v) for v in row] for row in csv.reader(f) if row]


def vent_nominal_geometry(
    csv_dir: Path = CSV_DIR,
    variant: str = DEFAULT_VARIANT,
) -> tuple[float, float]:
    """
    Return (nominal_radius, z) for the disk's vent boundary loop, derived
    from Alexandra's raw *_vent.csv (mean radius of its points; z taken from
    the first point, asserted consistent). Used only to LOCATE the ring on
    the built mesh — see this module's docstring for why the tie itself
    selects nodes from the mesh rather than from these raw points.
    """
    mat = _read_floats(csv_dir / f"{variant}_vent.csv")
    xs, ys, zs = mat[0], mat[1], mat[2]
    radii = [math.hypot(x, y) for x, y in zip(xs, ys)]
    z0 = zs[0]
    if any(abs(z - z0) > 1e-6 for z in zs):
        raise SystemExit(
            f"{variant}_vent.csv: points aren't all at the same z "
            f"({min(zs)}..{max(zs)}) — the disk isn't flat where expected, "
            f"or this variant needs a different offset."
        )
    return (sum(radii) / len(radii), z0)


# ── Selecting the vent ring off the built surrogate ──────────────────────────

def select_vent_ring_nodes(
    surrogate: "Surrogate",
    nominal_radius: float,
    z_ref: float,
    *,
    z_tol: float = DEFAULT_Z_TOL,
    radius_band: float = DEFAULT_RADIUS_BAND,
    include_duplicates: bool = False,
) -> list[int]:
    """
    Return surrogate node IDs on the disk plane within radius_band of
    nominal_radius.

    Geometric, not topological: catches every vent-boundary node regardless
    of how finely Gmsh subdivided Alexandra's original polyline (see module
    docstring).

    include_duplicates : False (default) collapses hinge-duplicate copies to
    their pre-duplication original via surrogate.node_origin, the same way
    flasher_valley_spines.build_valley_z_tie_lmpc does, to roughly halve the
    LMPC row count. True ties every copy individually instead — at the vent,
    where the tolerance is tight enough (1mm) that even the small residual
    gap the joint's own penalty stiffness allows between two copies matters,
    the user opted (2026-09-18) to tie every one directly rather than trust
    the joint to hold copies together well enough on its own.
    """
    matched = sorted({
        nid for nid, (x, y, z) in surrogate.nodes.items()
        if abs(z - z_ref) < z_tol and abs(math.hypot(x, y) - nominal_radius) < radius_band
    })
    if include_duplicates:
        print(f"  vent ring: {len(matched)} surrogate nodes matched "
              f"(r0={nominal_radius:.4f} +-{radius_band}, z={z_ref:.4f} +-{z_tol}) "
              f"— using all, including hinge-duplicate copies")
        return matched
    originals = sorted({surrogate.node_origin.get(nid, nid) for nid in matched})
    print(f"  vent ring: {len(matched)} surrogate nodes matched "
          f"(r0={nominal_radius:.4f} +-{radius_band}, z={z_ref:.4f} +-{z_tol}) "
          f"-> {len(originals)} original (non-duplicate) nodes")
    return originals


# ── Building the radius-tie LMPC list ─────────────────────────────────────────

def build_vent_radius_tie_lmpc(
    surrogate: "Surrogate",
    nominal_radius: float,
    z_ref: float,
    *,
    z_tol: float = DEFAULT_Z_TOL,
    radius_band: float = DEFAULT_RADIUS_BAND,
    delta: float = 0.001,
    include_duplicates: bool = False,
) -> list[dict]:
    """
    Soft-tie the linearized in-plane radius of every vent-ring node to a
    single shared reference node, within +-delta of each other (NOT to a
    fixed radius) — see this module's docstring for the linearization and
    why a star topology (one reference) is used, same reasoning as
    flasher_valley_spines.build_valley_z_tie_lmpc's z-tie.

    include_duplicates : see select_vent_ring_nodes — False (default) ties
    only original (pre-duplication) nodes; True ties every hinge-duplicate
    copy too, roughly doubling the LMPC row count.

    Returns a list of {"type": "custom", "terms": [...], "rhs": ...} dicts
    — pass into add_physics(..., lmpc=this_list) or splice with other
    entries, e.g. lmpc=[*valley_z_tie_lmpc, *this_list].
    """
    tied_nodes = select_vent_ring_nodes(surrogate, nominal_radius, z_ref,
                                         z_tol=z_tol, radius_band=radius_band,
                                         include_duplicates=include_duplicates)
    if len(tied_nodes) < 2:
        raise SystemExit(
            f"build_vent_radius_tie_lmpc: only {len(tied_nodes)} vent-ring "
            f"node(s) resolved — need >= 2 to form a tie. Check "
            f"nominal_radius/z_ref/radius_band."
        )

    def _r0_n(nid: int) -> tuple[float, float, float]:
        x, y, _ = surrogate.nodes[nid]
        r0 = math.hypot(x, y)
        if r0 < 1e-12:
            raise SystemExit(f"build_vent_radius_tie_lmpc: node {nid} is at the origin — "
                              f"can't form a radial direction.")
        return r0, x / r0, y / r0

    reference, *rest = tied_nodes
    r0_ref, nx_ref, ny_ref = _r0_n(reference)
    print(f"  vent radius-tie: reference node {reference} at r0={r0_ref:.4f}; "
          f"tying {len(rest)} other node(s) within +-{delta} m")

    lmpc: list[dict] = []
    for nid in rest:
        r0_i, nx_i, ny_i = _r0_n(nid)
        d_r0 = r0_i - r0_ref   # baseline radius offset — NOT assumed to be 0
                                # (Alexandra's raw vent points aren't all at
                                # exactly the same radius either; see
                                # vent_nominal_geometry's docstring)

        # (r0_i + n_i.u_i) - (r0_ref + n_ref.u_ref) <= delta
        #   =>  n_i.u_i - n_ref.u_ref  <=  delta - d_r0
        lmpc.append({
            "type": "custom", "rhs": delta - d_r0,
            "terms": [(nid, 1, nx_i), (nid, 2, ny_i),
                      (reference, 1, -nx_ref), (reference, 2, -ny_ref)],
        })
        # mirror: (r0_ref + n_ref.u_ref) - (r0_i + n_i.u_i) <= delta
        #   =>  n_ref.u_ref - n_i.u_i  <=  delta + d_r0
        lmpc.append({
            "type": "custom", "rhs": delta + d_r0,
            "terms": [(reference, 1, nx_ref), (reference, 2, ny_ref),
                      (nid, 1, -nx_i), (nid, 2, -ny_i)],
        })

    print(f"  vent radius-tie: {len(lmpc)} LMPC rows for {len(tied_nodes)} tied nodes "
          f"(2 rows/node x 4 terms/row, star topology to 1 reference)")
    return lmpc


# ── Standalone check ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--variant", default=DEFAULT_VARIANT)
    ap.add_argument("--csv-dir", type=Path, default=CSV_DIR)
    ap.add_argument("--pipeline-state", type=Path, required=True,
                    help="pipeline_state.pkl from a prior run.py run (needed for a built surrogate)")
    ap.add_argument("--delta", type=float, default=0.001)
    ap.add_argument("--radius-band", type=float, default=DEFAULT_RADIUS_BAND)
    args = ap.parse_args()

    r0, z0 = vent_nominal_geometry(args.csv_dir, args.variant)
    print(f"vent nominal geometry: r0={r0:.4f}  z={z0:.4f}")

    with open(args.pipeline_state, "rb") as f:
        surrogate = pickle.load(f)["surrogate"]
    lmpc = build_vent_radius_tie_lmpc(surrogate, r0, z0,
                                       radius_band=args.radius_band, delta=args.delta)
    print(f"\n{len(lmpc)} LMPC rows ready")
