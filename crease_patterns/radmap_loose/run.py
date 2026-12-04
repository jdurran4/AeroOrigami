"""
DGB Parachute — Radial Map Crease Pattern
============================================
Runs the full 7-step AeroOrigami pipeline for the DGB parachute (disk + band)
with the Radial Map crease pattern.

To (re)generate the crease CSVs first:
    python ../convert_alexandra_creases.py       # disk (from Alexandra's map_*.csv)
    python generate_band_creases.py              # band (from the fine mesh gore seams)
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

fold_fraction     = 0.9   # looser than radmap to test FSI sensitivity to initial projected area

# dgb_mesh.fem is shared across all crease-pattern variants (radmiura, radmap,
# ...) — it lives in crease_patterns/ (or $DGB_MESH), not inside this example dir.
mesh_file        = Path(os.environ.get("DGB_MESH", HERE.parent / "dgb_mesh.fem"))  # not distributed; see crease_patterns/README.md
disk_crease_file = HERE / "data/radmap_disk_creases.csv"
band_crease_file = HERE / "data/radmap_band_creases.csv"

disk_mesh_size     = 100    # add_edge_midpoints guarantees crease coverage
band_mesh_size     = 0.5    # regardless of mesh_size — see Step 3
penalty_stiffness  = 8e8
actuator_ramp_time = 3.0
end_time           = 6.0
min_radius         = 0.1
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

# plot_mesh(mesh, title="Radial Map — Mesh (Step 1)")

# =============================================================================
# STEP 2 — Load the crease pattern
# =============================================================================

# To (re)generate the crease CSVs first:
#   python ../convert_alexandra_creases.py
#   python generate_band_creases.py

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

# plot_creases(all_creases, title="Radial Map — Crease Pattern (Step 2)")
# plot_creases_on_mesh(mesh, all_creases,
#                      title="Radial Map — Crease on Mesh (Step 2 alignment)")

# =============================================================================
# STEP 3 — Remesh
# =============================================================================
# Path A (Gmsh remesh). Disk is flat (z=47.5 plane, see convert_radmap's
# z_offset); band is the conical strip below it (z=43.996–46.597).
#
# generate_band_creases.py's rim loops only include the corners of *drawn*
# seams (every_nth), not every raw gore-boundary point — each band panel is
# therefore an exact 4-vertex rectangle. Earlier this filtered to all 80 raw
# seam endpoints, so a panel spanning 2 gore-widths picked up an extra vertex
# at the skipped seam's rim point — genuinely off the panel's flat plane
# (it's on the true curved rim arc, not the chord between drawn corners) —
# and Gmsh's addPlaneSurface rejected those hexagons outright.
#
# add_edge_midpoints=True bisects every panel-boundary crease edge that
# isn't already split (by a T-junction or a pre-split CSV row, e.g. a cable
# attachment), guaranteeing at least one interior node per crease edge
# regardless of mesh_size — a curve endpoint is always meshed by Gmsh,
# unlike interior subdivision, which mesh_size only requests. Boundary-only
# edges (rim, vent) are never bisected since they don't get joints (splitting
# them was the cause of the earlier skewed-panel bug near the vent/outer
# edge — fixed in remesh.py's _build_region to only bisect crease edges).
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
    fold_fraction=fold_fraction,
    split_quads=False
)

plot_panel_colors(coarse, surrogate, title="Radial Map — Panel 2-Coloring (Step 4)")
plot_surrogate_axes(surrogate, title="Radial Map — Hinge Axes (Step 4)", arrow_length=0.1)

# =============================================================================
# STEP 5 — Add physics (BCs, loads, cables)
# =============================================================================

# NodeQuery resolves at runtime and prints matched nodes — no separate
# node-ID lookup run needed.

# Same triple-bridle / riser / cable BCs as radmiura — these attach to
# Suspension_Lines / Riser_Line / TripleBridle_Lines blocks in the shared
# dgb_mesh.fem and are independent of which crease pattern folds disk/band.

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
    ],
    lmpc=[
        {"type": "min_z",      "z_min":  46.7, "nodes": N.above(z=46.8)},
        {"type": "min_radius", "r_min":   min_radius}, # Defaults to use all canopy nodes
        {"type": "radial_motion", "delta": 0.02}
    ],
    cables=[
        {"blocks": ["Suspension_Lines", "Gap_Lines", "Riser_Line", "TripleBridle_Lines"], "tol": 0.05},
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
plot_physics(surrogate, config, title="Radial Map — Physics Overview (Step 5)", arrow_length=0.1)

# =============================================================================
# STEP 6 — Write AEROS files
# =============================================================================

print()
print("=" * 50)
print("STEP 6 — Write AEROS files")
print("=" * 50)

# Physics + simulation config:
sim = SimConfig(
    project_name    = "RadMap_Parachute",
    sim_name        = "radmap",
    end_time        = end_time,
    shell_E         = 1e7,
    shell_nu        = 0.4,
    shell_rho       = 40000.0,
    shell_t         = 1.0,
    cable_stiffness = 10000.0,
    a_damp          = 1e-7,
    b_damp          = 3.0,
    time_step       = 2e-4,
    parallel        = parallel,
    nsub            = nsub,
)
write_aeros(surrogate, output_dir=output_dir, config=config, sim=sim, beta_factor=1.0)

print(f"Done. Files written to {output_dir}")

# Cache pipeline state so step7.py can reload it without re-running Steps 1–6.
# The pickle contains surrogate, mesh, and config — everything Step 7 needs.
import pickle
with open(output_dir / "pipeline_state.pkl", "wb") as _f:
    pickle.dump({"surrogate": surrogate, "mesh": mesh, "config": config}, _f)
print(f"  Pipeline state cached → {output_dir / 'pipeline_state.pkl'}")
print(f"  To iterate on Step 7 without re-running Steps 1–6, use: python radmap/step7.py")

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
# radmap/step7.py and run that instead (~1 s vs ~30 s here).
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
