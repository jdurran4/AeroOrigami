# AeroOrigami

Python library for setting up origami-inspired parachute folding simulations in AERO-S.

Given a high-fidelity parachute FEM mesh and a crease pattern, AeroOrigami generates all
AERO-S input files needed to simulate the fold. After the simulation runs, it maps the
folded displacements back onto the original fine mesh for use in downstream FSI simulations.

If you use AeroOrigami, please cite the archived release (see `CITATION.cff`, or
"Cite this repository" on GitHub) and the paper:

> Durrant, J. T., Haraszti, A., and Farhat, C., "A Computational Framework for
> Origami-Inspired Folding in High-Fidelity Fluid–Structure Interaction Simulations,"
> 28th AIAA Aerodynamic Decelerator Systems Technology Conference, London, 2026,
> AIAA 2026-3849. https://doi.org/10.2514/6.2026-3849

## Installation

```bash
git clone https://github.com/jdurran4/AeroOrigami.git
cd AeroOrigami
pip install .                     # library + dependencies (numpy, scipy, matplotlib, gmsh)
# or, for the exact tested versions:
pip install -r requirements.txt && pip install --no-deps .
```

Python ≥ 3.10 (tested with 3.12).

### AERO-S

The fold simulations themselves run in [AERO-S](https://bitbucket.org/frg/aero-s), which is
not installed by pip. The generated models use its revolute driver (type 126) and spherical
joint (type 120) elements and its LMPC inequality constraints. Tested with AERO-S
`master` at commit `c4fc3304` (Aug 2026). The generated `run.sh` / `postpro.sh` read the
executable locations from the environment (`AEROS`, `XP2EXO`, and `AEROSDIR`, `GSLDIR`,
`EIGENDIR` for compiling the optional `control.C` force driver).

## Quickstart

```python
from pyaeroori import (
    load_mesh, load_creases, Region, remesh,
    build_surrogate, add_physics, write_aeros, SimConfig, N,
)

# Steps 1–2: load mesh and crease pattern
mesh    = load_mesh("mesh.fem")
creases = load_creases("disk_creases.csv", "band_creases.csv")

# Step 3: generate crease-aligned surrogate mesh
region  = Region(creases, name="chute", use_crease_mesh=True)
coarse  = remesh(mesh, region)

# Step 4: build surrogate (node duplication + driver joints)
surrogate = build_surrogate(coarse, creases, penalty_stiffness=8e9)

# Step 5: add boundary conditions, constraints, and cables
config = add_physics(
    surrogate,
    mesh=mesh,
    disp=[(N.near(0, 0, 47.5, tol=0.1), [1, 2, 3])],
    lmpc=[
        {"type": "min_z", "z_min": 46.8, "nodes": N.above(z=46.8)},  # disk floor
        {"type": "min_radius", "r_min": 0.1},                          # all membrane nodes
    ],
    cables=[{"blocks": ["Suspension_Lines"], "tol": 0.05}],
)

# Step 6: write all AERO-S files + cluster run scripts
sim = SimConfig(project_name="MyChute", sim_name="my_fold", end_time=1.0, shell_E=1e7)
write_aeros(surrogate, output_dir="sim_files/", config=config, sim=sim)
```

See `examples/simple_chute/run.py` for a complete, self-contained example that runs
out of the box (`python examples/simple_chute/run.py`), and `crease_patterns/` for the
annotated DGB parachute drivers used in the paper (`crease_patterns/radmiura/run.py`
shows both the Path A (Gmsh remesh) and Path B (crease-as-mesh) options).

## DGB parachute crease patterns (journal paper)

`crease_patterns/` holds the five folded configurations of the paper (Flasher, Miura-Ori,
Radial Map, Radial Map Loose, Radial Miura-Ori): the crease-pattern exports, the scripts that
convert them to the CSV format below, and the fold drivers with the exact parameters used.
**The DGB parachute finite-element mesh is not distributed**, so the drivers cannot run as
shipped; see [`crease_patterns/README.md`](crease_patterns/README.md).

## Crease pattern CSV format

Each CSV file has one row per fold-line segment:

```
x1, y1, z1, x2, y2, z2, angle, type
```

| Column | Meaning |
|---|---|
| `x1,y1,z1` / `x2,y2,z2` | 3D endpoints in metres |
| `angle` | Target fold angle in radians — positive = mountain, negative = valley |
| `type` | `C` (crease fold) or `B` (boundary edge, no folding) |

Multiple CSV files can be passed to `load_creases()`; rows are merged into one `CreasePattern`.

## Output files

`write_aeros()` writes AERO-S include files and cluster run scripts into `output_dir/`:

| File | Contents | Written when |
|---|---|---|
| `ORIGAMI_MESH.include` | NODES, TOPOLOGY, ATTRIBUTES, spherical-joint MATERIAL | always |
| `ACTUATORS.include` | MATERIAL: one CONMAT RAMP per revolute joint | always |
| `EFRAMES.include` | EFRAMES: local axes per revolute joint | always |
| `MATERIAL.include` | Shell + cable spring material properties | `sim=` provided |
| `fold.fem` | Main AERO-S input file | `sim=` provided |
| `run.sh` | Shell script to compile `control.so` and launch AERO-S | `sim=` provided |
| `run.sbatch` | SLURM batch script | `sim=` provided |
| `postpro.sh` | Post-processing: generate `.top` + convert to Exodus | `sim=` provided |
| `clean.sh` | Wipe AERO-S output while keeping directory structure | `sim=` provided |
| `DISP.include` | Dirichlet BCs | `config` has `disp_bcs` |
| `LMPC.include` | Inequality constraints | `config` has `lmpc_rows` |
| `USDF.include` | User-defined force DOF list | `config` has `force_bcs` |
| `control.C` | C++ force driver (compile → `control.so`) | `config` has `force_bcs` |

`fold.fem` is ready to run immediately — `INCLUDE` lines for unused sections are
automatically omitted.

## Running the fold simulation

After running the Python pipeline, copy `sim_files/` to the machine with AERO-S and run
`run.sh` (or submit `run.sbatch` on a SLURM cluster). `postpro.sh` generates the `.top`
file and converts the results to Exodus for ParaView; `clean.sh` wipes the output so the
fold can be re-run. Set the `AEROS`/`XP2EXO` environment variables (or edit the defaults at
the top of the scripts) to point at your installation.

## Project structure

```
AeroOrigami/
├── pyaeroori/              # The library
│   ├── __init__.py         # Public exports
│   ├── mesh.py             # Step 1: load original FEM mesh
│   ├── crease.py           # Step 2: load crease pattern CSVs
│   ├── remesh.py           # Step 3: surrogate mesh (Gmsh or crease-as-mesh)
│   ├── surrogate.py        # Step 4: node duplication, hinge joints, actuators
│   ├── physics.py          # Step 5: add_physics — BCs, LMPCs, cable springs
│   ├── writer.py           # Step 6: write_aeros — AERO-S files + run scripts
│   ├── mapping.py          # Step 7: map_displacements, write_idisp6, write_folded_vtk
│   └── plot.py             # Visualization helpers
├── examples/
│   └── simple_chute/       # Flat rectangular membrane — minimal, self-contained example
│       ├── run.py
│       ├── generate_mesh.py, generate_creases.py
│       ├── simple_chute_mesh.fem
│       └── simple_chute_creases.csv
├── crease_patterns/        # DGB crease patterns + fold drivers from the journal paper
│   ├── README.md           # What is included, and what needs the (undistributed) DGB mesh
│   ├── convert_alexandra_creases.py, fix_flasher_seam_edge.py,
│   ├── flasher_valley_spines.py, flasher_vent_ring.py
│   └── flasher/ miura/ radmap/ radmap_loose/ radmiura/
├── pyproject.toml
├── requirements.txt        # Tested versions
├── CITATION.cff
└── docs/
    ├── architecture.md     # Pipeline overview, module layout, data structures
    └── design_notes.md     # Rationale behind key technical decisions
```

## Documentation

- [Architecture](docs/architecture.md) — pipeline overview, module layout, data structures
- [Design notes](docs/design_notes.md) — rationale behind key technical decisions
