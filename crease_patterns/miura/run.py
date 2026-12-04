"""
DGB Parachute — Miura-Ori Crease Pattern
============================================
Runs the full 7-step AeroOrigami pipeline for the DGB parachute (disk + band)
with the flat Miura-Ori crease pattern (miura_flat_alpha85, variant v2).

Runs from any directory once pyaeroori is installed; needs dgb_mesh.fem (see ../README.md).

To (re)generate the crease CSVs first:
    python ../convert_alexandra_creases.py       # disk + band (from miura_flat_alpha85_v2_*.csv)
"""

import os
import sys
from pathlib import Path


from pyaeroori import *
from pyaeroori.plot import (
    mesh_stats,
    crease_stats,
    plot_mesh,
    plot_creases,
    plot_creases_on_mesh,
    check_crease_coverage,
    check_mesh_crease_resolution,
    plot_panel_colors,
    plot_surrogate_axes,
    plot_physics,
)

HERE = Path(__file__).resolve().parent

# =============================================================================
# CONFIGURATION
# =============================================================================

# dgb_mesh.fem is shared across all crease-pattern variants (radmiura, radmap,
# miura, ...) — it lives in crease_patterns/ (or $DGB_MESH), not inside this example dir.
mesh_file        = Path(os.environ.get("DGB_MESH", HERE.parent / "dgb_mesh.fem"))  # not distributed; see crease_patterns/README.md
disk_crease_file = HERE / "data/miura_disk_creases.csv"
band_crease_file = HERE / "data/miura_band_creases.csv"

disk_mesh_size     = 0.6    # add_edge_midpoints guarantees crease coverage
band_mesh_size     = 0.4    # regardless of mesh_size — see Step 3
penalty_stiffness  = 8e8
actuator_ramp_time = 3.0
end_time           = 7.0
include_cables     = True
output_dir         = HERE / "sim_files"

parallel           = True    # run.sh: mpirun with a `--dec` domain decomposition, vs. serial
nsub               = 4      # number of subdomains (only used when parallel=True)

# =============================================================================
# STEP 1 — Load the original mesh
# =============================================================================

mesh = load_mesh(mesh_file)

print("=" * 50)
print("STEP 1 — Mesh")
print("=" * 50)
mesh_stats(mesh)

# plot_mesh(mesh, title="Miura — Mesh (Step 1)")

# =============================================================================
# STEP 2 — Load the crease pattern
# =============================================================================

# To (re)generate the crease CSVs first:
#   python ../convert_alexandra_creases.py

disk_creases = load_creases(disk_crease_file)
band_creases = load_creases(band_crease_file)
all_creases  = load_creases(disk_crease_file, band_crease_file)

print()
print("=" * 50)
print("STEP 2 — Crease Pattern")
print("=" * 50)
print("Disk:")
crease_stats(disk_creases)
print("Band:")
crease_stats(band_creases)
print()
check_crease_coverage(mesh, all_creases, tol=0.1)

# plot_creases(all_creases, title="Miura — Crease Pattern (Step 2)")
# plot_creases_on_mesh(mesh, all_creases,
#                      title="Miura — Crease on Mesh (Step 2 alignment)")

# =============================================================================
# STEP 3 — Remesh
# =============================================================================
# Path A (Gmsh remesh). Disk is flat (z=47.5 plane); band is the conical
# strip below it (z=43.996–46.597). miura_flat_alpha85_v2_*.csv is already
# in dgb_mesh.fem's global frame — no offset needed (see convert_miura).
#
# add_edge_midpoints=True bisects every panel-boundary crease edge that
# isn't already split (by a T-junction or a pre-split CSV row, e.g. a cable
# attachment), guaranteeing at least one interior node per crease edge
# regardless of mesh_size — a curve endpoint is always meshed by Gmsh,
# unlike interior subdivision, which mesh_size only requests. Boundary-only
# edges (rim, vent) are never bisected since they don't get joints.
# mesh_size can now be set purely for how much *extra* interior refinement
# you want. check_mesh_crease_resolution() below should always report 0%
# missing. Viewer: Gmsh GUI.
# =============================================================================

disk_region = Region(disk_creases, mesh_size=disk_mesh_size, name="disk",
                     add_edge_midpoints=True)
band_region = Region(band_creases, mesh_size=band_mesh_size, name="band",
                     add_edge_midpoints=True)
coarse      = remesh(mesh, disk_region, band_region,
                     out_file=str(output_dir / "origami.msh"),
                     show=True)
print(f"  Coarse mesh : {len(coarse.nodes)} nodes, "
      f"{len(coarse.elements)} elements, "
      f"{len(set(coarse.panel_map.values()))} panels")
print()
check_mesh_crease_resolution(coarse, all_creases)

# =============================================================================
# STEP 4 — Build surrogate (node duplication + driver joints)
# =============================================================================

print()
print("=" * 50)
print("STEP 4 — Build surrogate")
print("=" * 50)

surrogate = build_surrogate(
    coarse,
    all_creases,
    penalty_stiffness=penalty_stiffness,
    actuator_ramp_time=actuator_ramp_time,
    fold_fraction=-0.98,
    split_quads=False
)

plot_panel_colors(coarse, surrogate, title="Miura — Panel 2-Coloring (Step 4)")
plot_surrogate_axes(surrogate, title="Miura — Hinge Axes (Step 4)", arrow_length=0.1)

# =============================================================================
# STEP 5 — Add physics (BCs, loads, cables)
# =============================================================================

# NodeQuery resolves at runtime and prints matched nodes — no separate
# node-ID lookup run needed.

# Same triple-bridle / riser / cable BCs as radmiura/radmap — these attach to
# Suspension_Lines / Riser_Line / TripleBridle_Lines blocks in the shared
# dgb_mesh.fem and are independent of which crease pattern folds disk/band.
#
# LMPC: tie x-displacement along each vertical crease line (x = const) to
# equal-within-tol, so that line stays straight and folds toward the center
# instead of drifting sideways. Vertex-only: filters out the interior nodes
# add_edge_midpoints/Gmsh add along each crease, which would otherwise dilute
# the constraint with non-corner points. dof 1=x, 2=y, 3=z.

def _vertex_coords(creases, digits=3):
    """Coordinate set of the crease pattern's own vertices (mountain/valley/
    boundary endpoints) — excludes edge-midpoints and Gmsh refinement nodes."""
    pts = set()
    for p1, p2, *_ in creases.mountain + creases.valley:
        pts.add(tuple(round(c, digits) for c in p1))
        pts.add(tuple(round(c, digits) for c in p2))
    for p1, p2 in creases.boundary:
        pts.add(tuple(round(c, digits) for c in p1))
        pts.add(tuple(round(c, digits) for c in p2))
    return pts

_VERTEX_XYZ = _vertex_coords(all_creases)

def _vertex_nodes_along_line(p1, p2, tol=0.05, digits=3):
    """One representative node per distinct physical vertex location on the
    line — not every duplicate panel-copy. build_surrogate duplicates each
    crease vertex once per adjacent panel, and a revolute/spherical joint
    already pins those duplicates coincident in x/y/z; including all of them
    here would add an LMPC row that's already redundant with the joint's own
    constraint (found via inspection: ~1460 joint-pairs-within-the-same-line
    on x=-6.973 alone, all provably already-satisfied by their own joint —
    pure numerical waste, and a likely source of the handful of nodes seen
    frozen at 0 y/z displacement post-fold)."""
    candidates = N.along_line(p1, p2, tol=tol).resolve(surrogate.nodes, label="tie-x")
    seen = set()
    reps = []
    for n in candidates:
        key = tuple(round(c, digits) for c in surrogate.nodes[n])
        if key in _VERTEX_XYZ and key not in seen:
            seen.add(key)
            reps.append(n)
    return reps

def _tie_dof(nids, dof, tol):
    """Pairwise 'equal within tol' constraint, tied in a star to nids[0]."""
    if len(nids) < 2:
        return []
    ref = nids[0]
    rows = []
    for nid in nids[1:]:
        rows.append({"type": "custom", "nid": nid, "dof": dof, "coeff": 1.0,
                      "nid2": ref, "dof2": dof, "coeff2": -1.0, "rhs": tol})
        rows.append({"type": "custom", "nid": ref, "dof": dof, "coeff": 1.0,
                      "nid2": nid, "dof2": dof, "coeff2": -1.0, "rhs": tol})
    return rows

DISK_Z = 47.5
DISK_R = 7.826
# Vertical crease-line x-positions in the dense flat miura pattern, plus
# their mirror on the other side of the vent (x=0 dedupes automatically).
_tie_x_half = [0.0, 1.224, 2.418, 3.553, 4.6, 5.534, 6.331, 6.973]
tie_x_values = sorted(set(_tie_x_half) | {-x for x in _tie_x_half})

lmpc_rows = []
for x in tie_x_values:
    line_nodes = _vertex_nodes_along_line((x, -DISK_R, DISK_Z), (x, DISK_R, DISK_Z), tol=0.05)
    lmpc_rows += _tie_dof(line_nodes, dof=1, tol=0.01)
print(f"  Built {len(lmpc_rows)} tie-x LMPC rows across {len(tie_x_values)} crease lines")

config = add_physics(
    surrogate,
    mesh=mesh,                          # required for block= and all_bars= lookups
    disp=[
        # Triple bridle: pin all DOF to keep connection to payload
        (N.near(x=-0.146,y=-0.253,z=-0.738,tol=0.1), [1, 2, 3, 4, 5, 6]),
        (N.near(x=0.292,y=0.0,z=-0.738,tol=0.05), [1, 2, 3, 4, 5, 6]),
        (N.near(x=-0.146,y=0.253,z=-0.738,tol=0.05), [1, 2, 3, 4, 5, 6]),
        # Pin riser to keep it straight
        (N.near(x=0.0,y=0.0,z=8.314,tol=0.05), [1, 2, 3, 4, 5, 6]),
        (N.near(x=0.0,y=0.0,z=0.5285,tol=0.05), [1, 2, 3, 4, 5, 6]),
        # Pin x and y disp for center vent hub (z=0.7525) to keep it centered in the vent hole
        (N.near(x=0.0,y=0.0,z=47.5,tol=0.01), [1, 2]),
    ],
    lmpc=lmpc_rows,
    cables=[
        {"blocks": ["Suspension_Lines", "Riser_Line", "TripleBridle_Lines"], "tol": 0.05},
        # Gap_Lines split into 2 segments each: adds one free interior node per
        # line so it can sag/bow out of plane instead of staying a single rigid
        # spring — lets the gap close (line effectively shortens) without the
        # line ever elastically stretching. Segment stiffness auto-scales to
        # 2 * cable_stiffness so the two springs in series reproduce the same
        # end-to-end stiffness as the unsplit line. See add_physics()'s cables=
        # "segments" docstring in AeroOrigami/pyaeroori/physics.py.
        {"blocks": ["Gap_Lines"], "tol": 0.05, "segments": 2},
        # Vent_Lines' hub sits at the vent's true center (0,0,z), inside the
        # excluded vent hole — no coarse node is ever expected there, unlike
        # the default anchor_threshold=1.0 assumes. That hub is 0.7525 m
        # (the vent radius) from the nearest real structural node, which is
        # ALSO the exact legitimate match for one of the 80 individual
        # Vent_Lines' own rim endpoints — with the default threshold both
        # ends of that one line snapped to the same node, a zero-length
        # spring that made MUMPS report structurally singular. A tighter
        # anchor_threshold (< 0.7525) forces the hub to get its own
        # dedicated new anchor node instead.
        {"blocks": ["Vent_Lines"], "tol": 0.05, "anchor_threshold": 0.2},
    ],
)
plot_physics(surrogate, config, title="Miura — Physics Overview (Step 5)", arrow_length=0.1)

# =============================================================================
# STEP 6 — Write AEROS files
# =============================================================================

print()
print("=" * 50)
print("STEP 6 — Write AEROS files")
print("=" * 50)

# Physics + simulation config:
sim = SimConfig(
    project_name    = "Miura_Parachute",
    sim_name        = "miura",
    end_time        = end_time,
    shell_E         = 5e7,
    shell_nu        = 0.4,
    shell_rho       = 40000.0,
    shell_t         = 1.0,
    cable_stiffness = 10000.0,
    a_damp          = 1e-7,
    b_damp          = 4.0,
    time_step       = 1e-3,
    parallel        = parallel,
    nsub            = nsub,
    output_freq     = 50
)
write_aeros(surrogate, output_dir=output_dir, config=config, sim=sim, beta_factor=1.0)

print(f"Done. Files written to {output_dir}")

# Cache pipeline state so step7.py can reload it without re-running Steps 1–6.
# The pickle contains surrogate, mesh, and config — everything Step 7 needs.
import pickle
with open(output_dir / "pipeline_state.pkl", "wb") as _f:
    pickle.dump({"surrogate": surrogate, "mesh": mesh, "config": config}, _f)
print(f"  Pipeline state cached → {output_dir / 'pipeline_state.pkl'}")
print(f"  To iterate on Step 7 without re-running Steps 1–6, use: python miura/step7.py")

# =============================================================================
# STEP 7 — Post-fold displacement mapping
# =============================================================================
# Maps folded displacements from the coarse surrogate back onto the original
# fine mesh so the FSI simulation starts from the folded configuration.
#
# This step runs automatically if gdisplac6.xpost is present in sim_files/.
# Copy it back from the cluster after the fold simulation completes.
#
# Outputs:
#   IDISP6.include       — 6-DOF initial displacements for the fine FSI mesh
#   folded_fine_mesh.vtk — deformed fine mesh for ParaView quality check
#
# To iterate on mapping settings without re-running Steps 1–6, edit
# miura/step7.py and run that instead (~1 s vs ~30 s here).
# =============================================================================

# disp_file  = output_dir / "gdisplac6.xpost"
# idisp_file = output_dir / "IDISP6.include"
# vtk_file   = output_dir / "folded_fine_mesh.vtk"

# if disp_file.exists():
#     print()
#     print("=" * 50)
#     print("STEP 7 — Displacement mapping")
#     print("=" * 50)

#     displacements = map_displacements(
#         surrogate,
#         mesh,
#         disp_file,
#         config=config,             # carries cable endpoint nodes
#         step=-1,                   # use last time step in xpost
#         method="rbf",
#         rbf_neighbors=50,          # only used by method="rbf"
#         rbf_smoothing=1e-6,
#     )

#     write_idisp6(displacements, mesh, idisp_file)
#     write_folded_vtk(mesh, displacements, vtk_file)
#     print("  Open folded_fine_mesh.vtk in ParaView to visually verify the mapping.")
#     print("  Displacement vectors are stored as VECTORS 'displacement' on each node.")
# else:
#     print()
#     print(f"Step 7 skipped — {disp_file} not found.")
#     print("  Run the fold simulation on the cluster, copy gdisplac6.xpost to sim_files/,")
#     print("  then re-run this script.")
