# DGB parachute crease patterns

The five folded disk-gap-band (DGB) parachute configurations of the journal paper,
as they were generated: crease-pattern exports, conversion scripts, and fold drivers.

| Directory | Configuration in the paper | Crease source | Notes |
|---|---|---|---|
| `radmap/` | Radial Map | `csv/map_*_mid.csv` (disk); band from the mesh gore seams | `fold_fraction = 0.95` |
| `radmap_loose/` | Radial Map Loose | same crease CSVs as `radmap/` | `fold_fraction = 0.9` (looser) |
| `radmiura/` | Radial Miura-Ori | `data/alexandra_csv_miura/miura_N40_*.csv` | `fold_fraction = -0.99` |
| `miura/` | Miura-Ori | `data/miura_flat_alpha85_dense_v2_*.csv` | `fold_fraction = -0.98` |
| `flasher/` | Flasher | `csv/flasher_looser_N10_*.csv` | `fold_fraction = -0.99`; uses `flasher_valley_spines.py`, `flasher_vent_ring.py` |

The crease patterns were designed by Alexandra Haraszti; the raw exports
(`csv/`, `data/*_N40_*`, `data/miura_flat_*`) are column-major node/edge/angle/boundary files.

## What is not included: the DGB mesh

**The DGB parachute finite-element mesh (`dgb_mesh.fem`) is not distributed with this
repository.** Every fold driver needs it: Step 3 builds the crease-aligned surrogate on its
canopy, Step 5 builds the line springs from its suspension, gap, vent, riser and bridle
elements, and Step 7 maps the folded shape back onto it. If you have the mesh, place it at
`crease_patterns/dgb_mesh.fem` or point the `DGB_MESH` environment variable at it.

To try the full pipeline without it, use `examples/simple_chute/`.

## What runs without the mesh

Converting the raw exports to the AeroOrigami crease format (all patterns except the
Radial Map band):

```bash
cd crease_patterns
python convert_alexandra_creases.py        # rewrites */data/*_creases.csv
```

This reproduces the shipped `*/data/*_creases.csv` files exactly. The flasher band export
had a missing seam edge; the shipped `flasher/csv/` files are already repaired
(`python fix_flasher_seam_edge.py --check` reports them clean).

## With the mesh

```bash
pip install .                              # from the repository root
python crease_patterns/radmap/generate_band_creases.py   # Radial Map band (from the mesh seams)
python crease_patterns/<pattern>/run.py    # Steps 1–6: writes <pattern>/sim_files/
# run the fold in AERO-S (sim_files/run.sh), copy results/gdisplac6.xpost into sim_files/
python crease_patterns/<pattern>/step7.py  # Step 7: IDISP6.include for the full-order model
```

`miura/fix_frozen_disk_nodes.py` repairs a few coarse nodes whose AERO-S output was
frozen at zero in the Miura-Ori fold; run it before `step7.py` if `gdisplac6.xpost`
shows the same symptom (see its docstring).

The drivers are the versions used for the paper, with only their file paths changed so
they run from any directory. Their comments record the reasoning behind each parameter.
