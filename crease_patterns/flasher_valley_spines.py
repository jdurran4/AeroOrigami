"""
Identify the flasher disk's "main" valley spines (the radial valley lines
running from the vent out to the rim, one per gore) and build a soft LMPC
tie holding their z-displacement together — without pinning it to zero.

BACKGROUND
----------
The flasher disk's valley folds are not simple straight radial edges. Each
gore's valley network is a *spine* of hub nodes (one per ring, increasing
radius) with a "minor" accordion-pleat branch hanging off each hub — a single
extra valley edge per ring that does not itself reach the vent or the rim.
Both the crease topology and the underlying geometry (radius/angle) confirm
this pattern; see main_valley_spine_points()'s docstring for how "main" is
distinguished from "minor" here.

Topologically (in the valley-only crease graph, restricted to one gore's
connected component):
    - the spine's interior hubs have the component's maximum node degree
      (they connect to their two spine neighbors plus one minor branch tip);
    - the two spine ENDPOINTS (innermost, at the vent; outermost, at the rim)
      have the same degree as the minor branch tips (both are degree-1 in
      this subgraph) but are distinguished from them by radius: they are the
      min/max-radius degree-1 nodes in the component, whereas minor tips sit
      at intermediate radii, one per hub.

WHY A TIE, NOT A FIXED-Z BOUND
-------------------------------
The goal (per discussion with the user, 2026-09-18) is for the disk's main
valley lines to stay roughly coplanar with EACH OTHER while mountains fold
freely — not for them to stay at any particular fixed z. AERO-S's LMPC block
is inequality-only (no native equality), so "tie" is built the same way the
existing radial_motion LMPC type builds its ±delta band: two opposing
one-node inequalities become a two-node inequality pair bounding
    |u_z(node) - u_z(reference)| <= delta
This reuses add_physics's existing "custom" LMPC type verbatim — no changes
to pyaeroori/physics.py's LMPC handling were needed, only the (separately
added) NodeQuery.near_any() selector for resolving the scattered/curved
spine points.

WHY ORIGINAL NODES, NOT BOTH HINGE-DUPLICATE COPIES
----------------------------------------------------
build_surrogate() duplicates every crease node once per non-owner panel
(Surrogate.node_origin maps duplicate -> original; the original keeps its
pre-duplication ID). Using every copy would double the tied node count for
no benefit here — the two copies of a hinge node are already held close
together by the joint's own penalty stiffness — so build_valley_z_tie_lmpc()
collapses matches through node_origin before building ties, roughly halving
the LMPC row count.

USAGE (see flasher/run.py for the actual call site)
----------------------------------------------------
    from flasher_valley_spines import main_valley_spine_points, build_valley_z_tie_lmpc

    spine_points = main_valley_spine_points(HERE / "csv", variant="flasher_looser_N10")
    valley_lmpc  = build_valley_z_tie_lmpc(surrogate, spine_points, delta=0.05)
    config = add_physics(surrogate, ..., lmpc=valley_lmpc)

Run this file directly for a standalone check/summary of the split, with no
surrogate required:
    python flasher_valley_spines.py --variant flasher_looser_N10
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyaeroori.surrogate import Surrogate

HERE = Path(__file__).parent
CSV_DIR = HERE / "flasher" / "csv"
DEFAULT_VARIANT = "flasher_looser_N10"   # keep in sync with convert_flasher()


# ── Reading disk CSVs ─────────────────────────────────────────────────────────

def _read_floats(path: Path) -> list[list[float]]:
    with open(path, newline="") as f:
        return [[float(v) for v in row] for row in csv.reader(f) if row]


def _points(mat: list[list[float]]) -> list[tuple[float, float, float]]:
    xs, ys, zs = mat[0], mat[1], mat[2]
    return [(xs[i], ys[i], zs[i]) for i in range(len(xs))]


def _radius(p: tuple[float, float, float]) -> float:
    return math.hypot(p[0], p[1])


# ── Main-spine extraction ─────────────────────────────────────────────────────

def main_valley_spine_points(
    csv_dir: Path = CSV_DIR,
    variant: str = DEFAULT_VARIANT,
    *,
    expected_gores: int | None = None,
) -> list[tuple[float, float, float]]:
    """
    Return (x, y, z) points for the disk's main valley spines, in Alexandra's
    raw coordinate frame (already dgb_mesh.fem's global frame per
    convert_flasher — no offset needed).

    Classification per connected component of the valley-only (fold_angle <
    0, non-boundary) crease graph:
        main  = nodes at the component's max degree (spine interior hubs)
                + the 2 degree-1 nodes at min/max radius (spine endpoints)
        minor = every other node (the accordion branch tips) — excluded

    expected_gores : if given, raise unless exactly this many components are
    found (defaults to None = skip the check; flasher_N10-family patterns
    should pass expected_gores=10).

    Raises SystemExit with a specific complaint if a component doesn't have
    exactly one degree tier below the max, or doesn't have exactly 2
    extremal-radius leaves — rather than silently guessing wrong on a
    pattern this hasn't been validated against.
    """
    nodes_path = csv_dir / f"{variant}_nodes.csv"
    edges_path = csv_dir / f"{variant}_edges.csv"
    angles_path = csv_dir / f"{variant}_angles.csv"
    P = _points(_read_floats(nodes_path))
    E = _read_floats(edges_path)
    A = _read_floats(angles_path)[0]

    adj: dict[int, set[int]] = defaultdict(set)
    for i, (a, b) in enumerate(zip(E[0], E[1])):
        if math.isnan(A[i]) or A[i] >= 0:      # boundary or mountain — skip
            continue
        a, b = int(a), int(b)
        adj[a].add(b)
        adj[b].add(a)

    # Connected components of the valley-only graph.
    seen: set[int] = set()
    comps: list[set[int]] = []
    for n in adj:
        if n in seen:
            continue
        stack, comp = [n], set()
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            seen.add(x)
            stack.extend(adj[x] - comp)
        comps.append(comp)

    if expected_gores is not None and len(comps) != expected_gores:
        raise SystemExit(
            f"{variant}: found {len(comps)} valley-only components, "
            f"expected {expected_gores}. The pattern's valley topology may "
            f"have changed — re-derive the main/minor split before trusting "
            f"this function."
        )

    main_points: list[tuple[float, float, float]] = []
    minor_count = 0
    for comp in comps:
        degrees = {n: len(adj[n]) for n in comp}
        hub_degree = max(degrees.values())
        interior = [n for n, d in degrees.items() if d == hub_degree]
        leaves    = [n for n, d in degrees.items() if d != hub_degree]

        if any(d != 1 for n, d in degrees.items() if n in leaves):
            raise SystemExit(
                f"{variant}: a valley component has a degree tier other "
                f"than {{max={hub_degree}, leaf=1}} — {sorted(set(degrees.values()))}. "
                f"Structure doesn't match the assumed spine+branch shape."
            )
        if len(leaves) < 2:
            raise SystemExit(
                f"{variant}: a valley component has only {len(leaves)} "
                f"degree-1 node(s), need >= 2 (the two spine endpoints)."
            )

        leaves_by_r = sorted(leaves, key=lambda n: _radius(P[n - 1]))
        spine_min, spine_max = leaves_by_r[0], leaves_by_r[-1]
        minor = [n for n in leaves if n not in (spine_min, spine_max)]

        main_points.extend(P[n - 1] for n in interior)
        main_points.append(P[spine_min - 1])
        main_points.append(P[spine_max - 1])
        minor_count += len(minor)

    print(f"  {variant}: {len(comps)} gore(s), "
          f"{len(main_points)} main-spine points, {minor_count} minor branch tips excluded")
    return main_points


# ── Building the z-tie LMPC list ──────────────────────────────────────────────

def build_valley_z_tie_lmpc(
    surrogate: "Surrogate",
    spine_points: list[tuple[float, float, float]],
    *,
    tol: float = 1e-3,
    delta: float = 0.05,
) -> list[dict]:
    """
    Soft-tie the z-displacement of every main-valley-spine node to a single
    shared reference node, within +-delta of each other (NOT to a fixed z).

    Resolves spine_points to surrogate node IDs via NodeQuery.near_any, then
    collapses hinge-duplicate copies to their pre-duplication original via
    surrogate.node_origin (see this module's docstring for why) before
    pairing every remaining node against one arbitrarily-chosen reference
    (the lowest surviving ID — a star topology, so the choice doesn't matter
    physically: any two tied nodes differ by at most 2*delta either way).

    Returns a list of {"type": "custom", ...} dicts — pass straight into
    add_physics(..., lmpc=this_list) or splice with other lmpc entries via
    lmpc=[*this_list, {...other spec...}].
    """
    from pyaeroori.physics import NodeQuery   # local import: avoid a hard
                                               # dependency on pyaeroori for
                                               # callers that only want the
                                               # geometry (main_valley_spine_points)

    matched = NodeQuery.near_any(spine_points, tol=tol).resolve(surrogate.nodes, label="valley z-tie")
    if len(matched) < len(spine_points):
        print(f"  WARNING: only {len(matched)} of {len(spine_points)} spine points "
              f"matched a surrogate node within tol={tol} — increase tol or check "
              f"the coarse mesh for gaps at these points.")

    originals = sorted({surrogate.node_origin.get(nid, nid) for nid in matched})
    if len(originals) < len(spine_points):
        print(f"  {len(matched)} matched surrogate nodes collapsed to "
              f"{len(originals)} original (non-duplicate) nodes.")

    if len(originals) < 2:
        raise SystemExit(
            f"build_valley_z_tie_lmpc: only {len(originals)} original node(s) "
            f"resolved — need >= 2 to form a tie. Check spine_points/tol."
        )

    reference, *rest = originals
    ref_xyz = surrogate.nodes[reference]
    print(f"  valley z-tie: reference node {reference} at "
          f"({ref_xyz[0]:.4f}, {ref_xyz[1]:.4f}, {ref_xyz[2]:.4f}); "
          f"tying {len(rest)} other node(s) within +-{delta} m")

    lmpc: list[dict] = []
    for nid in rest:
        # u_z(nid) - u_z(reference) <= delta
        lmpc.append({"type": "custom", "nid": nid, "dof": 3, "coeff": 1.0,
                     "nid2": reference, "dof2": 3, "coeff2": -1.0, "rhs": delta})
        # u_z(reference) - u_z(nid) <= delta
        lmpc.append({"type": "custom", "nid": reference, "dof": 3, "coeff": 1.0,
                     "nid2": nid, "dof2": 3, "coeff2": -1.0, "rhs": delta})

    print(f"  valley z-tie: {len(lmpc)} LMPC rows for {len(originals)} tied nodes "
          f"(2 rows/node, star topology to 1 reference)")
    return lmpc


# ── Standalone check ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--variant", default=DEFAULT_VARIANT)
    ap.add_argument("--csv-dir", type=Path, default=CSV_DIR)
    ap.add_argument("--expected-gores", type=int, default=10)
    args = ap.parse_args()

    pts = main_valley_spine_points(args.csv_dir, args.variant,
                                    expected_gores=args.expected_gores)
    print(f"\n{len(pts)} main-spine points (no surrogate needed for this check):")
    for p in pts[:8]:
        print(f"    ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})  r={_radius(p):.4f}")
    if len(pts) > 8:
        print(f"    ... and {len(pts) - 8} more")
