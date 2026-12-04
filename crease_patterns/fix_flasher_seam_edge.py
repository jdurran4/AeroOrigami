"""
Repair the missing wrap-around seam edge in Alexandra's flasher band CSVs.

THE BUG
-------
The flasher band is 10-fold rotationally symmetric, so its `*_edges_band.csv`
should contain 10 identical copies of every structural edge — one per sector.
Alexandra's exporter emits only 9 copies of one particular hub edge: the one
that closes the band around the seam (the sector that wraps from the last
column of nodes back to node 1). Every other sector's copy is present.

The pattern still *meshes* — a single absent crease edge doesn't break
Gmsh — but the seam panel is left unbounded, so that one sector folds
differently from the other nine (or the Newton solve wanders), which is how
this shows up downstream rather than as a conversion error.

Symptom you can check for by eye: in `*_edges_band.csv`, the band's hub
nodes should all have degree 5. In an unrepaired file exactly one of them
has degree 4, and it is always node 1 (the seam).

    flasher_N10          10 hubs at degree 5   → already repaired
    flasher_loose_N10     9 hubs + node 1 at 4 → broken
    flasher_looser_N10    9 hubs + node 1 at 4 → broken

THE FIX
-------
Append the missing edge to both rows of `*_edges_band.csv` and its fold angle
to `*_angles_band.csv`. That is all the previous fix was — a pure text append
of 6 bytes and 17 bytes respectively. Nothing else in the files changes.

For flasher_N10 the appended edge was (1, 154) with angle 3.22013246992954.
Do NOT hardcode those: both the node index and the angle differ per
resolution (looser's hub angle is pi/40, not 3.2201...). This script derives
the edge from the 9 intact sectors and copies the angle from them, so it is
correct for any variant — including whatever Alexandra sends next.

HOW IT DERIVES THE EDGE
-----------------------
For each maximum-degree (hub) node, take its sorted neighbour list and the
differences between consecutive neighbours. The leading difference scales
with the sector, but the trailing differences are an invariant signature of
the hub — [5, 1, 7] in every flasher variant checked. A hub whose signature
is a truncation of that has lost its last neighbour, so the missing partner
is `last_neighbour + next_expected_difference`. The candidate is then
validated geometrically: its length must match the 9 intact copies (they
agree to ~1e-12, being exact rotations of each other).

USAGE
-----
    python fix_flasher_seam_edge.py --check              # report only, no writes
    python fix_flasher_seam_edge.py                      # repair the active variant
    python fix_flasher_seam_edge.py --variant flasher_loose_N10
    python fix_flasher_seam_edge.py --all                # every variant found

Idempotent: a file whose hubs are all at full degree is left untouched.
Writes a `.csv.bak` beside each file it changes (never overwriting an
existing .bak, so the pristine export stays recoverable).

Run BEFORE convert_alexandra_creases.py — the converter reads these CSVs.
"""

import argparse
import csv
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CSV_DIR = HERE / "flasher" / "csv"

# The variant convert_alexandra_creases.py::convert_flasher currently reads.
# Keep in sync if you repoint the converter at a different export.
ACTIVE_VARIANT = "flasher_looser_N10"

# Candidate edge length must match the intact sectors to this relative
# tolerance. They are exact rotations, so agreement is ~1e-12; 1e-6 is loose
# enough to survive a re-export at different precision, tight enough that a
# wrong partner node (a different edge of the hub) is rejected.
LENGTH_RTOL = 1e-6


# ── Reading ───────────────────────────────────────────────────────────────────

def _read_floats(path: Path) -> list[list[float]]:
    with open(path, newline="") as f:
        return [[float(v) for v in row] for row in csv.reader(f) if row]


def _points(mat: list[list[float]]) -> list[tuple[float, float, float]]:
    """Alexandra's node files are 3 rows (x, y, z) x N cols."""
    xs, ys, zs = mat[0], mat[1], mat[2]
    return [(xs[i], ys[i], zs[i]) for i in range(len(xs))]


def _adjacency(edges: list[list[float]]) -> dict[int, set[int]]:
    nbr: dict[int, set[int]] = defaultdict(set)
    for a, b in zip(edges[0], edges[1]):
        a, b = int(a), int(b)
        nbr[a].add(b)
        nbr[b].add(a)
    return nbr


def _signature(neighbours: set[int]) -> tuple[int, ...]:
    """
    Differences between consecutive sorted neighbours, dropping the first.

    The dropped leading gap is the distance from the hub's local neighbour
    (hub+2) to its first band neighbour, and that grows sector by sector.
    What remains is identical at every intact hub.
    """
    ns = sorted(neighbours)
    return tuple(ns[i + 1] - ns[i] for i in range(1, len(ns) - 1))


# ── Detection ─────────────────────────────────────────────────────────────────

def find_missing_seam_edge(nodes_path: Path, edges_path: Path, angles_path: Path):
    """
    Return (n1, n2, angle_text) for the absent seam edge, or None if the
    file's hubs are already complete.

    Node indices are 1-based, as stored. `angle_text` is the fold angle taken
    verbatim as text from the intact copies, so the repaired file keeps the
    exporter's number formatting.
    """
    pts = _points(_read_floats(nodes_path))
    edges = _read_floats(edges_path)
    nbr = _adjacency(edges)

    # Raw angle tokens, so we can copy one through without reformatting it.
    with open(angles_path, newline="") as f:
        angle_text = next(r for r in csv.reader(f) if r)

    degrees = Counter({n: len(v) for n, v in nbr.items()})
    hub_degree = max(degrees.values())
    hubs = [n for n, d in degrees.items() if d == hub_degree]

    # The intact hubs must agree on one signature, or our model is wrong.
    sigs = Counter(_signature(nbr[h]) for h in hubs)
    if len(sigs) != 1:
        raise SystemExit(
            f"{edges_path.name}: hubs at degree {hub_degree} disagree on "
            f"structure ({dict(sigs)}). The exporter's layout has changed — "
            f"re-derive the seam edge by hand before trusting this script."
        )
    full_sig = next(iter(sigs))

    # A deficient hub is one degree short and its signature is a truncation
    # of the full one (i.e. it lost its LAST neighbour, which is the case
    # for the seam).
    deficient = [
        n for n, d in degrees.items()
        if d == hub_degree - 1 and _signature(nbr[n]) == full_sig[: len(full_sig) - 1]
    ]
    if not deficient:
        return None
    if len(deficient) > 1:
        raise SystemExit(
            f"{edges_path.name}: {len(deficient)} deficient hubs {sorted(deficient)}, "
            f"expected exactly 1 (the seam). Inspect before repairing."
        )

    seam = deficient[0]
    partner = max(nbr[seam]) + full_sig[-1]
    if not 1 <= partner <= len(pts):
        raise SystemExit(
            f"{edges_path.name}: derived partner node {partner} is out of range "
            f"1..{len(pts)}."
        )

    # Geometric check: the new edge must be the same length as the copies
    # that survived, and they must be a single consistent length themselves.
    def length(a: int, b: int) -> float:
        return math.dist(pts[a - 1], pts[b - 1])

    sibling_lengths = [length(h, max(nbr[h])) for h in hubs]
    ref = sibling_lengths[0]
    if any(abs(L - ref) > LENGTH_RTOL * max(abs(ref), 1.0) for L in sibling_lengths):
        raise SystemExit(
            f"{edges_path.name}: the intact hub edges are not all the same "
            f"length ({min(sibling_lengths)}..{max(sibling_lengths)}); the "
            f"10-fold symmetry this script relies on does not hold."
        )
    cand = length(seam, partner)
    if abs(cand - ref) > LENGTH_RTOL * max(abs(ref), 1.0):
        raise SystemExit(
            f"{edges_path.name}: candidate edge ({seam},{partner}) has length "
            f"{cand:.12g} but the intact copies are {ref:.12g}. Wrong partner "
            f"node — do not append this."
        )

    # Fold angle: copy from the intact copies, which must agree exactly.
    idx = {frozenset((int(a), int(b))): i
           for i, (a, b) in enumerate(zip(edges[0], edges[1]))}
    sibling_angles = {angle_text[idx[frozenset((h, max(nbr[h])))]] for h in hubs}
    if len(sibling_angles) != 1:
        raise SystemExit(
            f"{angles_path.name}: intact hub edges carry differing fold angles "
            f"{sorted(sibling_angles)}; cannot infer the seam's angle."
        )

    return seam, partner, next(iter(sibling_angles))


# ── Repair ────────────────────────────────────────────────────────────────────

def _append_to_rows(path: Path, values: list[str]) -> None:
    """
    Append one value to each row, in place, preserving the file's CRLF line
    terminators and every existing byte. These are MATLAB exports: 2 rows for
    edges (node 1, node 2), 1 row for angles.
    """
    raw = path.read_bytes()
    terminator = b"\r\n" if b"\r\n" in raw else b"\n"
    lines = raw.split(terminator)
    trailing = lines.pop() if lines and lines[-1] == b"" else None

    if len(lines) != len(values):
        raise SystemExit(
            f"{path.name}: has {len(lines)} rows, expected {len(values)}."
        )
    lines = [ln + b"," + v.encode() for ln, v in zip(lines, values)]

    out = terminator.join(lines)
    if trailing is not None:
        out += terminator
    path.write_bytes(out)


def _backup(path: Path) -> None:
    bak = path.with_suffix(path.suffix + ".bak")
    if not bak.exists():          # never clobber the pristine export
        shutil.copy2(path, bak)


def repair_variant(csv_dir: Path, variant: str, *, check_only: bool) -> bool:
    """Repair one variant's band files. Returns True if a fix was needed."""
    nodes_path = csv_dir / f"{variant}_nodes_band.csv"
    edges_path = csv_dir / f"{variant}_edges_band.csv"
    angles_path = csv_dir / f"{variant}_angles_band.csv"
    for p in (nodes_path, edges_path, angles_path):
        if not p.is_file():
            raise SystemExit(f"Missing input: {p}")

    found = find_missing_seam_edge(nodes_path, edges_path, angles_path)
    if found is None:
        print(f"  {variant}: hubs complete — nothing to do.")
        return False

    n1, n2, angle = found
    if check_only:
        print(f"  {variant}: MISSING seam edge ({n1},{n2}) angle {angle} "
              f"— run without --check to append it.")
        return True

    _backup(edges_path)
    _backup(angles_path)
    _append_to_rows(edges_path, [str(n1), str(n2)])
    _append_to_rows(angles_path, [angle])
    print(f"  {variant}: appended seam edge ({n1},{n2}) angle {angle}")

    # Re-read and confirm the repair took.
    if find_missing_seam_edge(nodes_path, edges_path, angles_path) is not None:
        raise SystemExit(f"  {variant}: still deficient after repair!")
    hubs = Counter({n: len(v) for n, v in
                    _adjacency(_read_floats(edges_path)).items()})
    top = max(hubs.values())
    print(f"           verified: {sum(1 for d in hubs.values() if d == top)} "
          f"hubs now at degree {top}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="report what would change; write nothing")
    ap.add_argument("--variant", default=ACTIVE_VARIANT,
                    help=f"variant prefix (default: {ACTIVE_VARIANT})")
    ap.add_argument("--all", action="store_true",
                    help="every flasher_*_nodes_band.csv variant in the csv dir")
    ap.add_argument("--csv-dir", type=Path, default=CSV_DIR)
    args = ap.parse_args()

    if args.all:
        variants = sorted(p.name[: -len("_nodes_band.csv")]
                          for p in args.csv_dir.glob("flasher*_nodes_band.csv"))
    else:
        variants = [args.variant]

    print(f"{'Checking' if args.check else 'Repairing'} band seam edge in {args.csv_dir}")
    changed = sum(repair_variant(args.csv_dir, v, check_only=args.check)
                  for v in variants)
    if changed and not args.check:
        print("\nRepaired. Now re-run:  python convert_alexandra_creases.py")
    elif changed:
        print(f"\n{changed} variant(s) need repair.")
    else:
        print("\nAll clean.")


if __name__ == "__main__":
    main()
