"""
fix_frozen_disk_nodes.py — one-off repair for a handful of DISK nodes whose
y/z (and, in gdisplac6.xpost, rotation) output is frozen at exact zero for
every timestep of the fold simulation, even though the node clearly moved
(x is real, non-zero, smoothly varying data).

Background
----------
AERO-S with LMPCs active has been observed to leave a small number of coarse
nodes with an all-placeholder-zero output row (see AeroOrigami/pyaeroori/
mapping.py's _repair_zero_output_nodes / map_displacements docstrings). That
existing repair only fires when ALL 6 DOF are exactly zero, so it does not
catch these DISK nodes: x is real, only y/z (and rotations in gdisplac6) are
stuck at zero. All frozen nodes found so far sit exactly on a "tie-x" LMPC
crease line (see run.py's _vertex_nodes_along_line docstring), consistent
with that being the root cause.

What this script does
----------------------
1. Loads sim_files/pipeline_state.pkl for coarse node coordinates + topology
   (surrogate.elements, surrogate.joints, config.cable_nodes).
2. Identifies DISK nodes: original z ~= DISK_Z.
3. Flags a DISK node as "frozen" if y AND z are exactly 0.0 in EVERY output
   frame past t=0 (t=0 is legitimately all-zero for every node, so it's
   excluded from the check).
4. Builds a topological neighbor graph (shared shell/quad element edges +
   joint pairs — real mesh connectivity, never 3D proximity, so a repair can
   never blend across a fold gap between panels that are geometrically close
   but topologically unrelated).
5. For each frozen node, at each frame independently, replaces y/z (and, for
   gdisplac6.xpost, rx/ry/rz) with the average of its topological neighbors'
   values at that same frame. x is left untouched — it's real solved data.
6. Rewrites only the affected rows, in the exact fixed-width %12.4E format
   AERO-S already uses (measured from the files themselves), into new files:
   gdisplac3_fixed.xpost / gdisplac6_fixed.xpost. Originals are untouched.

Usage
-----
    python fix_frozen_disk_nodes.py
"""

import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SIM_FILES = HERE / "sim_files"

# pipeline_state.pkl was pickled with pyaeroori's Surrogate/ModelConfig
# classes in scope — need the same package importable to unpickle it.

DISK_Z = 47.5
DISK_Z_TOL = 0.05      # matches the tolerance used to isolate disk nodes in run.py
ZERO_TOL = 1e-9        # "exactly zero" threshold for the frozen-node signature

FILES = [
    # (input name, output name, n_components, dof labels)
    ("gdisplac3.xpost", "gdisplac3_fixed.xpost", 3, ("x", "y", "z")),
    ("gdisplac6.xpost", "gdisplac6_fixed.xpost", 6, ("x", "y", "z", "rx", "ry", "rz")),
]


# ─────────────────────────────────────────────────────────────────────────────
# xpost I/O — generic fixed-stride parser/writer for the single-header,
# repeated (time-line + n_nodes data rows) format written by AERO-S under
# NLDynamic with LMPCs active (see read_xpost()'s docstring in
# AeroOrigami/pyaeroori/mapping.py for the two formats AERO-S can produce;
# this script only supports the positional, no-node-ID variant, which is
# what both gdisplac3.xpost and gdisplac6.xpost use here).
# ─────────────────────────────────────────────────────────────────────────────

def parse_xpost(path, ncomp):
    """
    Returns
    -------
    lines        : list[str]   raw file lines, unmodified (for surgical rewrite)
    data_start    : int        line index of block 0's first node row
    stride        : int        lines per block (n_nodes + 1 for the time line)
    n_nodes       : int
    n_blocks      : int
    values        : np.ndarray, shape (n_blocks, n_nodes, ncomp)
    """
    with open(path, "r") as f:
        lines = f.readlines()

    if not lines[0].strip().startswith("Vector DISP"):
        raise RuntimeError(f"{path}: expected 'Vector DISP' header on line 1")
    n_nodes = int(lines[1].strip())

    data_lines = lines[2:]
    first_parts = data_lines[0].strip().split()
    has_time_line = len(first_parts) != ncomp
    stride = n_nodes + (1 if has_time_line else 0)
    if len(data_lines) % stride != 0:
        raise RuntimeError(
            f"{path}: {len(data_lines)} data lines not a multiple of "
            f"stride={stride} (n_nodes={n_nodes}, has_time_line={has_time_line})"
        )
    n_blocks = len(data_lines) // stride
    data_start = 2 + (1 if has_time_line else 0)

    values = np.zeros((n_blocks, n_nodes, ncomp))
    for b in range(n_blocks):
        base = 2 + b * stride + (1 if has_time_line else 0)
        for i in range(n_nodes):
            values[b, i, :] = [float(v) for v in lines[base + i].split()]

    return lines, data_start, stride, n_nodes, n_blocks, values


def format_row(vals):
    """Match AERO-S's fixed-width field format: no separator, each value
    right-justified in a 12-char %.4E field (measured directly from the
    original files — e.g. ' -2.0556E-06 -3.5117E-06  3.8275E-03')."""
    return "".join(f"{v:12.4E}" for v in vals) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    with open(SIM_FILES / "pipeline_state.pkl", "rb") as f:
        state = pickle.load(f)
    surrogate = state["surrogate"]
    config = state["config"]

    coarse_nodes = dict(surrogate.nodes)
    if config.cable_nodes:
        coarse_nodes.update(config.cable_nodes)
    coarse_ids = list(coarse_nodes.keys())
    if coarse_ids != sorted(coarse_ids):
        raise RuntimeError(
            "coarse node IDs are not sorted ascending — xpost row order "
            "(row i = i-th smallest node ID) can't be assumed positionally; "
            "this script needs updating to map row->node explicitly."
        )
    row_to_nid = {i: nid for i, nid in enumerate(coarse_ids)}
    nid_to_row = {nid: i for i, nid in enumerate(coarse_ids)}
    disk_row_idx = [
        i for i, nid in enumerate(coarse_ids)
        if abs(coarse_nodes[nid][2] - DISK_Z) < DISK_Z_TOL
    ]
    print(f"Coarse nodes: {len(coarse_ids)}  |  DISK nodes (z~{DISK_Z}): {len(disk_row_idx)}")

    # ── Topological adjacency: shared element edges + joint pairs ───────────
    adj = defaultdict(set)
    for etype, nids in surrogate.elements.values():
        n = len(nids)
        if n < 2:
            continue
        for i in range(n):
            a, b = nids[i], nids[(i + 1) % n]
            adj[a].add(b)
            adj[b].add(a)
    for j in surrogate.joints:
        adj[j.node_a].add(j.node_b)
        adj[j.node_b].add(j.node_a)

    # ── Parse both files, identify frozen DISK nodes from gdisplac3 (3-DOF;
    #    y/z definition doesn't depend on rotation columns) ─────────────────
    parsed = {}
    for in_name, out_name, ncomp, dof_labels in FILES:
        path = SIM_FILES / in_name
        print(f"\nParsing {in_name} ...")
        lines, data_start, stride, n_nodes, n_blocks, values = parse_xpost(path, ncomp)
        print(f"  {n_nodes} nodes x {n_blocks} timesteps")
        parsed[in_name] = dict(
            out_name=out_name, ncomp=ncomp, dof_labels=dof_labels,
            lines=lines, stride=stride, n_nodes=n_nodes, n_blocks=n_blocks,
            values=values,
        )

    ref = parsed["gdisplac3.xpost"]
    yz = ref["values"][1:, :, 1:3]                       # skip frame 0 (legitimately all-zero)
    frozen_mask = np.all(np.abs(yz) < ZERO_TOL, axis=(0, 2))
    frozen_rows = [i for i in disk_row_idx if frozen_mask[i]]
    frozen_ids = [row_to_nid[i] for i in frozen_rows]
    print(f"\nFrozen DISK nodes (y=z=0 in every frame past t=0): {frozen_ids}")
    if not frozen_ids:
        print("Nothing to repair.")
        return

    # Sanity: same nodes should show the same signature in gdisplac6.
    other = parsed["gdisplac6.xpost"]
    yz6 = other["values"][1:, :, 1:3]
    frozen6_mask = np.all(np.abs(yz6) < ZERO_TOL, axis=(0, 2))
    mismatch = [row_to_nid[i] for i in frozen_rows if not frozen6_mask[i]]
    if mismatch:
        print(f"  WARNING: {mismatch} frozen in gdisplac3.xpost but not in "
              f"gdisplac6.xpost — check manually before trusting the repair.")

    # ── Repair each file ──────────────────────────────────────────────────
    for in_name, out_name, ncomp, dof_labels in FILES:
        p = parsed[in_name]
        values, lines = p["values"], list(p["lines"])  # copy of line list, values array
        n_blocks, stride = p["n_blocks"], p["stride"]
        data_start = 2 + (stride - p["n_nodes"])  # 2 + (1 if has_time_line else 0)

        # DOF component indices to repair: y,z always; rotations too for the
        # 6-DOF file (they show the same frozen-at-zero signature — see the
        # module docstring).
        repair_comps = [1, 2] if ncomp == 3 else [1, 2, 3, 4, 5]

        print(f"\nRepairing {in_name} (components: "
              f"{[dof_labels[c] for c in repair_comps]}) ...")

        for row in frozen_rows:
            nid = row_to_nid[row]
            neighbor_rows = [
                nid_to_row[n] for n in adj.get(nid, ())
                if nid_to_row[n] not in frozen_rows
            ]
            if not neighbor_rows:
                print(f"  WARNING: node {nid} has no clean topological "
                      f"neighbor in {in_name} — left as-is.")
                continue

            for b in range(1, n_blocks):  # frame 0 is legitimately all-zero
                repaired = values[b, row, :].copy()
                for c in repair_comps:
                    repaired[c] = np.mean([values[b, r, c] for r in neighbor_rows])
                values[b, row, :] = repaired

                line_idx = data_start + b * stride + row
                lines[line_idx] = format_row(repaired)

            print(f"  node {nid}: repaired using neighbors "
                  f"{[row_to_nid[r] for r in neighbor_rows]} "
                  f"across {n_blocks - 1} frames")

        out_path = SIM_FILES / out_name
        with open(out_path, "w") as f:
            f.writelines(lines)
        print(f"  Wrote {out_path}")

        # Quick sanity sample at the last frame.
        for row in frozen_rows:
            nid = row_to_nid[row]
            print(f"  node {nid} last-frame values now: "
                  f"[{', '.join(f'{v:.4E}' for v in values[-1, row, :])}]")

    print("\nDone. Originals untouched; corrected files written as "
          "*_fixed.xpost in sim_files/.")
    print("Next: point postpro.sh / step7.py at the _fixed files once you've "
          "spot-checked them (e.g. reconvert to .exo and look at nodes "
          f"{frozen_ids} in ParaView).")


if __name__ == "__main__":
    main()
