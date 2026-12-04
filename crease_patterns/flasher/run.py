"""
DGB Parachute — Flasher Crease Pattern
============================================
Runs the full 7-step AeroOrigami pipeline for the DGB parachute with the
Flasher crease pattern (flasher_N10), same shared dgb_mesh.fem geometry as
radmiura/radmap/miura (disk z=47.5, band z=43.9955-46.597, disk radius
7.826) — copied from radmiura/run.py since it's the closest geometric match
(radial N-fold pattern, not a parallel-column grid like miura).

Runs from any directory once pyaeroori is installed; needs dgb_mesh.fem (see ../README.md).

This is the "no-skip" demonstration: Steps 1-6 build and fold the coarse
surrogate through an actual AERO-S run, and step7.py maps the result back
onto the fine mesh once gdisplac6.xpost returns from the cluster. It's kept
side by side with step7_apriori.py, which instead uses Alexandra's directly
pre-solved fold displacements to skip Steps 1-6 entirely (see that script's
docstring). The two write to separate output dirs (sim_files/ vs
sim_files_apriori/) so neither clobbers the other.

To (re)generate the crease CSVs first:
    python ../convert_alexandra_creases.py       # disk + band (from flasher_N10_*.csv)
"""

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # crease_patterns/ — for flasher_valley_spines, flasher_vent_ring

from pyaeroori import *
from flasher_valley_spines import main_valley_spine_points, build_valley_z_tie_lmpc
from flasher_vent_ring import vent_nominal_geometry, build_vent_radius_tie_lmpc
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
# miura, flasher, ...) — it lives in crease_patterns/ (or $DGB_MESH), not inside this
# example dir.
mesh_file        = Path(os.environ.get("DGB_MESH", HERE.parent / "dgb_mesh.fem"))  # not distributed; see crease_patterns/README.md
disk_crease_file = HERE / "data/flasher_disk_creases.csv"
band_crease_file = HERE / "data/flasher_band_creases.csv"

disk_mesh_size_coarse = 1.0   # add_edge_midpoints guarantees crease coverage
band_mesh_size        = 0.4    # regardless of mesh_size — see Step 3
penalty_stiffness  = 1e8
actuator_ramp_time = 6.0
end_time           = 15.0
# Band-top keep-out (Step 5): the band's top edge ends up folded into the
# middle and a few of its nodes were poking into the disk. Only the top-edge
# nodes are constrained — they don't wrap far around z from where they start,
# so min_radius's linearization (fixed initial radial direction) holds up
# there; it wouldn't for the lower band, which swings further around.
band_min_radius    = 3.55 / 2   # m — keep-out circle about the z axis (3.55 m dia)
band_top_z         = 46.597     # m — band top edge (0.9 m below the disk at 47.5)
band_top_z_tol     = 1e-3
fold_fraction      = -0.99    # note positive vs negative
include_cables     = True
output_dir         = HERE / "sim_files"

# Disk vent refinement (Step 3) — 10 gores converge at the vent (r=0.752 m),
# so a uniform disk_mesh_size_coarse (0.4 m, comparable to the wedge width
# there) was producing skewed, super-skinny elements right at the center.
# disk_mesh_size() below asks Gmsh for progressively smaller elements as
# points approach the vent instead of refining the whole disk — Gmsh
# linearly interpolates mesh size between requested point sizes, so this
# needs no separate Gmsh Field setup (see Region.mesh_size's docstring in
# pyaeroori/remesh.py). Values below picked 2026-09-18 to target the vent
# specifically, not derived from a convergence study — retune if the
# skinny elements persist just outside vent_refine_radius.
vent_refine_radius     = 0.8    # m — full vent_fine_size out to here
vent_transition_width  = 0.25    # m — linear ramp back up to disk_mesh_size_coarse over this band
vent_fine_size         = 0.008  # m — target element size at/inside vent_refine_radius

# Disk rim refinement (Step 3, 2026-09-23) — same mismatch as the vent, just
# at the other edge of the disk: super-skinny elements were showing up in the
# simulations right at the outer boundary (r=7.826 m). Checked
# flasher_disk_creases.csv directly — the rim has its own short boundary
# segments (~0.083 m, vs. disk_mesh_size_coarse's 0.5 m target), so a coarse
# uniform mesh size there produces the same badly-skewed-triangle situation
# as the vent's narrow gore wedges did, just from tight local segments
# instead of radial convergence. Mirrors the vent's approach: ramp element
# size down again as r approaches the rim instead of refining the whole
# disk. rim_fine_size is sized to that ~0.083 m measurement (not as extreme
# as the vent's 0.008 m, since this isn't a 10-fold convergence point);
# rim_refine_radius/rim_transition_width are a narrow band since the short
# segments sit right at r=7.826, not spread over the outer disk broadly.
# Not derived from a convergence study — retune if skinny elements persist
# just inside rim_refine_radius, or loosen rim_fine_size if it's finer than
# actually needed.
rim_refine_radius      = 7.75    # m — full rim_fine_size from here out to the rim
rim_transition_width   = 0.25    # m — linear ramp down from disk_mesh_size_coarse over this band
rim_fine_size          = 0.1   # m — target element size at/beyond rim_refine_radius

def disk_mesh_size(xyz) -> float:
    r = math.hypot(xyz[0], xyz[1])
    if r <= vent_refine_radius:
        return vent_fine_size
    if r < vent_refine_radius + vent_transition_width:
        t = (r - vent_refine_radius) / vent_transition_width
        return vent_fine_size + t * (disk_mesh_size_coarse - vent_fine_size)
    if r >= rim_refine_radius:
        return rim_fine_size
    if r > rim_refine_radius - rim_transition_width:
        t = (rim_refine_radius - r) / rim_transition_width
        return rim_fine_size + t * (disk_mesh_size_coarse - rim_fine_size)
    return disk_mesh_size_coarse

# Disk main-valley z-tie (Step 5) — see flasher_valley_spines.py. Bounds how
# far any two tied valley-spine nodes' z-displacement can drift apart; it
# does NOT pin them to a fixed z. 0.05 m is a starting point (2026-09-18),
# not a derived value — tune down for a flatter valley network, up if the
# tie is fighting the fold.
valley_z_tie_delta = 0.05
valley_z_tie_tol   = 1e-3   # coordinate-match tol resolving spine points to surrogate nodes

# Vent-ring radius tie (Step 5) — see flasher_vent_ring.py. Ties every vent
# boundary node's linearized in-plane radius within +-delta of the others;
# NOT pinned to a fixed radius. 0.001 m (2026-09-18): the vent is where all
# 10 gores converge and is the hardest part of the fold to control — even
# one node bending out by about one element edge length can collapse an
# adjacent element, hence the much tighter tolerance than the valley z-tie.
vent_radius_tie_delta       = 0.001
vent_radius_tie_z_tol       = 1e-3
vent_radius_tie_radius_band = 0.005   # isolates the true vent ring from the
                                       # next interior ring — see
                                       # flasher_vent_ring.DEFAULT_RADIUS_BAND
# True ties every hinge-duplicate copy individually (roughly doubles the LMPC
# row count) instead of collapsing to one original node per location — at
# this delta (1mm) the small residual gap the joint's own penalty stiffness
# allows between two copies is close enough to matter, so (2026-09-18)
# every copy gets tied directly rather than trusting the joint alone.
vent_radius_tie_all_nodes   = True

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

# plot_mesh(mesh, title="Flasher — Mesh (Step 1)")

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

# plot_creases(all_creases, title="Flasher — Crease Pattern (Step 2)")
# plot_creases_on_mesh(mesh, all_creases,
#                      title="Flasher — Crease on Mesh (Step 2 alignment)")

# =============================================================================
# STEP 3 — Remesh
# =============================================================================
# Path A (Gmsh remesh). Disk is flat (z=47.5 plane); band is the conical
# strip below it (z=43.9955-46.597). flasher_N10_*.csv is already in
# dgb_mesh.fem's global frame — no offset needed (see convert_flasher).
#
# add_edge_midpoints=True bisects every panel-boundary crease edge that
# isn't already split, guaranteeing at least one interior node per crease
# edge regardless of mesh_size. check_mesh_crease_resolution() below should
# always report 0% missing. Viewer: Gmsh GUI.
# =============================================================================

disk_region = Region(disk_creases, mesh_size=disk_mesh_size,
                     mesh_size_bounds=(min(vent_fine_size, rim_fine_size), disk_mesh_size_coarse),
                     name="disk", add_edge_midpoints=True)
band_region = Region(band_creases, mesh_size=band_mesh_size, name="band", add_edge_midpoints=True)
coarse      = remesh(mesh, disk_region, band_region,
                     out_file=str(output_dir / "origami.msh"),
                     show=True)
print(f"  Coarse mesh : {len(coarse.nodes)} nodes, "
      f"{len(coarse.elements)} elements, "
      f"{len(set(coarse.panel_map.values()))} panels")
print()
check_mesh_crease_resolution(coarse, all_creases)

# ── Step 3.5 — refine near-degenerate panels ────────────────────────────────
# flasher_N10's band has ~20 panels with one genuinely tiny edge (~1.4cm vs.
# ~0.4-0.6m neighbors, 10-fold symmetric — a real feature of the pattern,
# not a CSV artifact) that were collapsing to zero area mid-fold and
# blowing up the AERO-S Newton solve. This is a post-process (not a remesh()
# option) because Gmsh's OCC surfacer is fragile on this exact shape — see
# AeroOrigami/pyaeroori/remesh.py's refine_skinny_panels() docstring for why
# and the tuning knobs below.
# Tune here:
#   skinny_min_edge   : a panel is only flagged if its shortest edge is below
#                       this (m). Keep this well under the shortest INTENDED
#                       crease edge in your pattern, so normal thin gores
#                       aren't caught too.
#   skinny_edge_ratio : ...AND longest/shortest edge ratio is at least this.
#   max_target_edge   : stop refining a panel once its longest internal edge
#                       is at or below this (m) — may not always be reached
#                       (see docstring), refinement stops early if so.
#   max_subdivisions  : hard cap on bisections per flagged panel.
# coarse = refine_skinny_panels(
#     coarse,
#     skinny_min_edge=0.04,
#     skinny_edge_ratio=3.0,
#     max_target_edge=0.01,
#     max_subdivisions=20,
# )

# =============================================================================
# STEP 4 — Build surrogate (node duplication + driver joints)
# =============================================================================

print()
print("=" * 50)
print("STEP 4 — Build surrogate")
print("=" * 50)

# Vent-ring joint experiment (2026-09-23): each of the flasher's 10 little
# triangle panels at the vent (confirmed by panel area from the built mesh —
# ~0.006 m^2 vs. ~0.05-0.15 m^2 for its neighbors) is bounded by exactly 2
# creases meeting at one apex junction: a mountain crease (the corner the
# user pinpointed at (-0.141021, 0.738597, ...)) and a valley crease. Both
# are CSV vertices that also touch the free vent boundary edge, so
# build_surrogate()'s Path-A default classifies both as ambiguous
# multi-crease junctions (spherical/undriven) — wrong for either, since each
# is really just one well-defined fold axis, same as the pattern's actual
# junctions 1-2 rings further in.
#
# Attempt 1: drive just the vent-ring endpoint (force_revolute_coords) —
# didn't fix the area-collapse/blowup.
# Attempt 2: undrive the WHOLE mountain-side crease instead (force_spherical_coords
# via single_crease_segments(fold_sign="mountain") + segment_membership_predicate,
# matching every node on the line including whatever interior nodes Gmsh adds
# when it remeshes, not just the two CSV endpoints) — fixed that side, but the
# valley-side crease started showing the identical problem, since it was still
# being driven (kept on the attempt-1 force_revolute_coords fix, under the
# mistaken assumption it was a separate, unrelated feature).
# Attempt 3 (this one): undrive BOTH creases — fold_sign="any" instead of
# "mountain" catches both per triangle.
#
# Caveat worth remembering: the valley-side crease is ALSO the first segment
# of that gore's MAIN radial valley spine per flasher_valley_spines.py's own
# topology walk (main_valley_spine_points() includes it) — so this isn't
# purely a local fix to one small gusset, it also removes explicit actuation
# from the innermost bit of the primary fold for all 10 gores. The valley
# z-tie + vent radius-tie should be enough to still carry it into place, but
# after this run it's worth checking the main fold shape, not just whether
# the blowup is gone.
#
# This general mechanism (force_spherical_coords + single_crease_segments +
# segment_membership_predicate, all in pyaeroori/surrogate.py) is meant to be
# reusable as-is for "leave this crease unactuated" elsewhere — see those
# functions' docstrings. This same "single crease into a boundary" shape also
# occurs ~60 more times around the disk rim / band edges, which aren't
# reported as broken — `within=` scopes this fix to just the vent ring so
# those are left alone.
vent_r0, vent_z = vent_nominal_geometry(HERE / "csv", variant="flasher_looser_N10")
vent_joint_fix_band = 0.01   # m — generous vs. the ring's own ~0.6mm radius spread
vent_within = lambda p: abs(math.hypot(p[0], p[1]) - vent_r0) < vent_joint_fix_band

vent_triangle_segments = single_crease_segments(
    all_creases, within=vent_within, fold_sign="any",
)

# Major-fold-lines-only experiment (2026-09-23) — checked fold angle
# MAGNITUDE (not component topology — see below for why that was misleading)
# against flasher_disk_creases.csv / flasher_band_creases.csv directly, and
# there's a large, clean gap in both regions with no edges falling in it:
#   disk : minor <= 0.7025 rad ... gap ... major >= 1.8181 rad
#   band : minor <= 0.6364 rad ... gap ... major >= 3.0900 rad (~177 deg,
#          i.e. the major band lines are nearly folded flat back on themselves)
# Keeping only edges above the threshold and walking connectivity gives
# EXACTLY 10 mountain + 10 valley continuous chains in the disk (vent to rim,
# 12 nodes each) and 10 mountain + 10 valley chains in the band (top to
# bottom, 4 nodes each) — nothing fragmented, nothing left over. That
# matches the count you expected, and is a much simpler/more robust way to
# pick out "major" than the topological spine-walk this file was using
# before (main_valley_spine_points() et al.): a per-edge angle threshold,
# not a connected-component or degree analysis.
#
# NOTE why this isn't just "grab the big topological components": a spine's
# component (see the old attempts above) also CONTAINS its own minor branch
# stubs, joined to it through shared hub nodes — component size mixes major
# and minor edges together and hides the magnitude gap. Filtering by each
# EDGE's own angle first, then looking at connectivity, avoids that.
#
# disk_major_angle_threshold / band_major_angle_threshold sit centered in
# each measured gap (comfortable margin either side, not tuned/derived
# further) — retune only if a future crease-pattern variant shifts the
# angle values and this stops giving a clean 10+10 split.
#
# Known conflict with the vent-triangle fix directly above: the vent
# triangle's valley-side crease (~1.818 rad) is technically >= the disk
# threshold, i.e. "major" by this rule alone — but forcing it spherical was
# what actually fixed the area-collapse/blowup on that side (see the
# Attempt 1-3 notes above), so vent_triangle_segments is explicitly unioned
# in below rather than superseded, keeping that already-validated fix intact
# even though the general rule alone would drive it again.
#
# DISABLED (2026-09-28): back to actuating every fold except the vent
# triangles — that's the configuration that works. To re-enable major-only,
# uncomment below and pass minor_fold_spherical to build_surrogate instead.
# disk_major_angle_threshold = 1.2   # rad — disk gap is (0.7025, 1.8181)
# band_major_angle_threshold = 1.8   # rad — band gap is (0.6364, 3.0900)
#
# disk_minor_segments = [
#     (p1, p2) for p1, p2, angle, *_ in disk_creases.mountain + disk_creases.valley
#     if abs(angle) < disk_major_angle_threshold
# ]
# band_minor_segments = [
#     (p1, p2) for p1, p2, angle, *_ in band_creases.mountain + band_creases.valley
#     if abs(angle) < band_major_angle_threshold
# ]
# minor_fold_segments = disk_minor_segments + band_minor_segments + vent_triangle_segments
# minor_fold_spherical = segment_membership_predicate(minor_fold_segments, tol=1e-3)

vent_triangle_spherical = segment_membership_predicate(vent_triangle_segments, tol=1e-3)

surrogate = build_surrogate(
    coarse,
    all_creases,
    penalty_stiffness=penalty_stiffness,
    actuator_ramp_time=actuator_ramp_time,
    fold_fraction=fold_fraction,
    split_quads=False,
    force_spherical_coords=vent_triangle_spherical,
)

# plot_panel_colors(coarse, surrogate, title="Flasher — Panel 2-Coloring (Step 4)")
# plot_surrogate_axes(surrogate, title="Flasher — Hinge Axes (Step 4)", arrow_length=0.1)

# =============================================================================
# STEP 5 — Add physics (BCs, loads, cables)
# =============================================================================

# NodeQuery resolves at runtime and prints matched nodes — no separate
# node-ID lookup run needed.

# Same triple-bridle / riser / cable BCs as miura/radmap/radmiura — these
# attach to Suspension_Lines / Riser_Line / TripleBridle_Lines blocks in the
# shared dgb_mesh.fem and are independent of which crease pattern folds
# disk/band (also mirrored in step7_apriori.py's _BC_ANCHOR_XYZ).

# Disk main-valley z-tie: hold the disk's main valley spines (vent-to-rim,
# one per gore — NOT the minor accordion branches) roughly coplanar with
# EACH OTHER, while leaving the mountains free to fold up as they like. This
# is a soft LMPC tie (via the library's existing "custom" type — no fixed z,
# no new LMPC type needed), not a DISP pin, because a hard 0-disp constraint
# here was judged too strong. See flasher_valley_spines.py for the full
# writeup of why this needs a spine-topology walk rather than a straight
# NodeQuery.along_line, and why it collapses to original (non-duplicate)
# hinge nodes before tying (to keep the LMPC row count down).
valley_spine_points = main_valley_spine_points(HERE / "csv", variant="flasher_looser_N10",
                                                expected_gores=10)
valley_z_tie_lmpc = build_valley_z_tie_lmpc(surrogate, valley_spine_points,
                                             tol=valley_z_tie_tol, delta=valley_z_tie_delta)

# Vent-ring radius tie: the vent is where all 10 gores converge and is the
# hardest part of the fold to control — a node bending outward even one
# element edge length can collapse an adjacent element and stall the Newton
# solve. Ties every vent-ring node's linearized in-plane radius within
# +-vent_radius_tie_delta of the others (not pinned to a fixed radius). Also
# a soft LMPC tie via "custom" — see flasher_vent_ring.py for why it needs
# the "terms" list form (a radius tie needs 4 terms/row, x,y per node,
# unlike the z-tie's 1 term/node) and why it selects nodes geometrically off
# the built mesh rather than from Alexandra's raw vent.csv (the disk vent
# refinement above subdivides that boundary well beyond her original points).
# vent_r0, vent_z already computed in Step 4, above, for the joint-type fix.
vent_radius_tie_lmpc = build_vent_radius_tie_lmpc(
    surrogate, vent_r0, vent_z,
    z_tol=vent_radius_tie_z_tol,
    radius_band=vent_radius_tie_radius_band,
    delta=vent_radius_tie_delta,
    include_duplicates=vent_radius_tie_all_nodes,
)

# Band-top min-radius: membrane nodes (incl. hinge duplicates) on the band's
# top edge. Explicit IDs rather than N.near/N.below, since NodeQuery also
# resolves against cable nodes.
band_top_nids = {
    nid for etype, ns in surrogate.elements.values() if len(ns) >= 3
    for nid in ns if abs(surrogate.nodes[nid][2] - band_top_z) < band_top_z_tol
}
_band_top_r = [math.hypot(*surrogate.nodes[n][:2]) for n in band_top_nids]
print(f"  Band-top min-radius: {len(band_top_nids)} nodes, "
      f"r0 in [{min(_band_top_r):.4f}, {max(_band_top_r):.4f}] m, "
      f"r_min = {band_min_radius:.4f} m")
if min(_band_top_r) <= band_min_radius:
    raise ValueError("band-top node starts inside band_min_radius — LMPC infeasible at t=0")
band_top_min_radius_lmpc = [
    {"type": "min_radius", "r_min": band_min_radius, "nodes": band_top_nids},
]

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
    # valley_z_tie_lmpc / vent_radius_tie_lmpc built above; splice in other
    # LMPC specs alongside them as needed, e.g.:
    #   lmpc=[*valley_z_tie_lmpc, *vent_radius_tie_lmpc, *band_top_min_radius_lmpc],
    # lmpc=[*valley_z_tie_lmpc, *vent_radius_tie_lmpc],
    # lmpc=[*vent_radius_tie_lmpc],
    lmpc=[*band_top_min_radius_lmpc],
    cables=[
        # Use named blocks (recommended for DGB — avoids beam elements
        # embedded in the canopy surface).  Each chain of bar elements
        # in the block becomes a single type-203 tension-only spring.
        {"blocks": ["Suspension_Lines", "Gap_Lines", "Riser_Line", "TripleBridle_Lines"], "tol": 0.05},
        # Vent_Lines' hub sits at the vent's true center (0,0,z), which is
        # inside the excluded vent hole — no coarse node is ever expected
        # there, unlike the default anchor_threshold=1.0 assumes. That hub
        # is 0.7525 m (the vent radius) from the nearest real structural
        # node, which is ALSO the exact legitimate match for one of the 80
        # individual Vent_Lines' own rim endpoints — with the default
        # threshold both ends of that one line snapped to the same node,
        # a zero-length spring that made MUMPS report structurally singular.
        # A tighter anchor_threshold (< 0.7525) forces the hub to get its
        # own dedicated new anchor node instead.
        {"blocks": ["Vent_Lines"], "tol": 0.05, "anchor_threshold": 0.2},
    ],
)
plot_physics(surrogate, config, title="Flasher — Physics Overview (Step 5)", arrow_length=0.1)

# =============================================================================
# STEP 6 — Write AEROS files
# =============================================================================

print()
print("=" * 50)
print("STEP 6 — Write AEROS files")
print("=" * 50)

# Physics + simulation config
sim = SimConfig(
    project_name    = "Flasher_Parachute",
    sim_name        = "flasher",
    end_time        = end_time,
    shell_E         = 1e7,
    shell_nu        = 0.4,
    shell_rho       = 20000.0,
    shell_t         = 1.0,
    cable_stiffness = 30000.0,
    a_damp          = 1e-7,
    b_damp          = 2.0,
    time_step       = 8e-4,
    parallel        = parallel,
    nsub            = nsub,
    output_freq     = 40,
)
write_aeros(surrogate, output_dir=output_dir, config=config, sim=sim, beta_factor=1.0)

print(f"Done. Files written to {output_dir}")

# Cache pipeline state so step7.py can reload it without re-running Steps 1–6.
# The pickle contains surrogate, mesh, and config — everything Step 7 needs.
import pickle
with open(output_dir / "pipeline_state.pkl", "wb") as _f:
    pickle.dump({"surrogate": surrogate, "mesh": mesh, "config": config}, _f)
print(f"  Pipeline state cached → {output_dir / 'pipeline_state.pkl'}")
print(f"  To iterate on Step 7 without re-running Steps 1–6, use: python flasher/step7.py")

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
# flasher/step7.py and run that instead (~1 s vs ~30 s here).
#
# For the alternative a-priori (skip Steps 1-6) demonstration, see
# flasher/step7_apriori.py, which writes to sim_files_apriori/ instead.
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
