"""
Quick Step 7 iteration — loads pipeline state from run.py's cache.

Usage:
    python flasher/step7.py

Tweak method, rbf_neighbors, etc. below and re-run; no need to redo Steps 1-6.
Run run.py at least once first to generate pipeline_state.pkl.

This is the standard (non-skip) Step 7, mapping an actual AERO-S fold run's
gdisplac6.xpost back onto the fine mesh. For the a-priori demonstration that
skips Steps 1-6 entirely, see step7_apriori.py instead.
"""

import sys
import pickle
from pathlib import Path


from pyaeroori import map_displacements, write_idisp6, write_folded_vtk

HERE      = Path(__file__).parent
state_pkl = HERE / "sim_files" / "pipeline_state.pkl"
output_dir = HERE / "sim_files"

with open(state_pkl, "rb") as f:
    state = pickle.load(f)

surrogate = state["surrogate"]
mesh      = state["mesh"]
config    = state["config"]

disp_file  = output_dir / "gdisplac6.xpost"
idisp_file = output_dir / "IDISP6.include"
vtk_file   = output_dir / "folded_fine_mesh.vtk"

# ── Tweak these ───────────────────────────────────────────────────────────────
METHOD        = "rbf"   # "rbf" or "panel_rigid"
RBF_NEIGHBORS = 100             # only used by method="rbf"
RBF_SMOOTHING = 1e-5
# ─────────────────────────────────────────────────────────────────────────────

displacements = map_displacements(
    surrogate,
    mesh,
    disp_file,
    config=config,
    step=-1,
    method=METHOD,
    rbf_neighbors=RBF_NEIGHBORS,
    rbf_smoothing=RBF_SMOOTHING,
)

write_idisp6(displacements, mesh, idisp_file)
write_folded_vtk(mesh, displacements, vtk_file)
print("Done.")
