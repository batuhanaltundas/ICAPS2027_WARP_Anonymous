# Reproducing the warm-start paper on Linux

Run this command from the directory containing both `analysis/` and `evaluation_results/`.

```bash
python3 analysis/run.py
```

Open [the report index](output/quick/latest/report/index.html) after the command finishes.
For a preview, [paper/](paper/) contains the two manuscript PDFs, Table 1,
the integral heatmap and the supplement tables. The runner generates its own
copies from the CSVs and numerical fit exports. It never reads the preview files.

## Requirements

Use 64-bit Python 3.11–3.13 with `venv` and `pip`. Python 3.13 is the
reference version. On Debian or Ubuntu with a compatible default Python,
install missing prerequisites with `sudo apt install python3 python3-venv python3-pip`.
The analysis uses the headless Matplotlib Agg backend. The default command
requires no R installation, GPU, solver license, display server or LaTeX installation.

If the five [pinned dependencies](statistical_analysis/requirements.txt) are
already installed, the command uses the active Python environment. Otherwise
it creates `analysis/.venv/` and installs them there with pip. Allow internet
access for this first installation or provide a local wheel directory with
`PIP_NO_INDEX=1 PIP_FIND_LINKS=/path/to/wheels python3 analysis/run.py`.
Use a writable copy of the project and allow about 1 GB of free space.

## Input layout

```text
project/
├── analysis/
│   ├── run.py
│   ├── figures/
│   ├── statistical_analysis/
│   ├── inference/
│   ├── manifest.json
│   └── paper/
└── evaluation_results/
    └── warmstart_eval_problem_set_<scale>_s15_f35_tw15_w25_no_capacity_schedule_first.csv
```

Replace `<scale>` in the filename pattern with each of `r6_t20`, `r6_t40`,
`r12_t80`, `r24_t160`, `r48_t160`, `r48_t320` and `r96_t640`.
The runner resolves paths relative to its own file, so `cd analysis && python3 run.py`
also works. It reads these seven top-level files only. It leaves the source files
unchanged and writes a frozen copy to the run's `inputs/` directory.

The snapshot retains every evaluation row and all measured overhead fields.
The column named `Wandb Hash` identifies training runs. Its values are mapped
to anonymous labels consistently across the seven files. This preserves shared
training runs in the mixed models. The runner checks SHA-256 after normalizing
these labels, CSV quoting and line endings. The [manifest](manifest.json)
binds the paper's inputs to the saved statistical exports.

## What the command computes

The **quick run** recomputes reference objectives, per-run timings and integrals,
initial schedule summaries, seed selection, hourly outcomes, schedule comparisons,
plots, grouping letters and tables. It reads numerical estimates, uncertainty,
adjusted comparisons and diagnostics from `inference/`. These are the published
model outputs. A quick run takes a few minutes on a typical workstation.

The **full refit** reruns the R mixed models, Cox model, statistical tests and
selected-seed contrasts from the evaluation CSVs. It does not load the saved
estimates. Allow several hours for the Cox fit.
Both modes use the same snapshot, figure code, table templates and checks.

## Find the results

Paths below are relative to `analysis/output/quick/latest/`. For a full refit
use `analysis/output/refit/latest/`. A successful rerun replaces only the
previous output for that mode.

| Paper or appendix item | Generated file |
| --- | --- |
| Main figure through 320 tasks | `figures/main_results_median_iqr_log.pdf` |
| Transfer figure at 640 tasks | `figures/partial_640_results_median_iqr_log_best_seeds_from_320.pdf` |
| Table 1, time to optimum and optimal attainment | `report/tto_oa_through_320_heatmap.tex` |
| Normalized primal and primal–dual integral heatmap | `report/npi_npdi_through_320_heatmap.tex` |
| All 15 supplement tables in manuscript order | `report/supplement_tables.tex` |
| Individual supplement tables | `report/supplement/<label>.tex` |
| All 29 PDF and PNG variants, including ablations | `report/figures.html` |
| Extended statistical appendix | `report/appendix.tex` |
| Per-scale summaries | `report/mean_sd.html`, `report/median_quartiles.html` |
| Selected-seed comparisons and hourly results | `report/selected_seeds_from_320_groups.html`, `report/hourly_640_comparison_best_seed_from_320.html` |
| Per-evaluation metrics and plot coordinates | `data/analysis.csv`, `figures/plot_coordinates.csv` |
| Inference and diagnostics | `results/primary/`, `results/selected_seeds_from_320/`, `results/initial_quality/` |

For individual tables omit the `tab:` prefix of the LaTeX label.
The setup tables `domain_parameters`, `features`, `training_parameters` and
`solver_parameters` reproduce the stated experimental settings from the
template. The code computes `scales`, `cover640`, `seedcheck`, `pairs`, `scale1`,
`scale2`, `scale3`, `contrasts`, `conditional`, `transfer` and `hourly`.
The two heatmaps also have CSV and JSON companions.

To include the tables in LaTeX, load `booktabs`, `array`, `tabularx`, `graphicx`,
`xcolor` and `colortbl`. Use the combined supplement file or its individual
fragments once each to avoid duplicate labels. The following commands work from the project root.

```tex
\input{analysis/output/quick/latest/report/tto_oa_through_320_heatmap.tex}
\input{analysis/output/quick/latest/report/supplement_tables.tex}
```

## Full statistical reproduction

Install R with `Rscript` on PATH. The reference fit used R 4.6.1, lme4 2.0-6,
glmmTMB 1.1.15.2, survival 3.8-6, coxme 2.2-22, Matrix 1.7-5,
bdsmatrix 1.3-7, TMB 1.9.25, lmerTest 3.2-1, emmeans 2.0.4 and
numDeriv 2016.8-1.1. Building packages from source on Linux requires development
headers and a compiler toolchain. On Debian or Ubuntu these are available
through `r-base-dev`, `build-essential`, `gfortran` and `cmake`.

For a project-local R library, run these commands once. The installer uses
CRAN for missing packages and prints the versions it finds.

```bash
export R_LIBS_USER="$PWD/analysis/statistical_analysis/.r-library"
mkdir -p "$R_LIBS_USER"
Rscript --vanilla analysis/check_packages.R --install
```

In the same shell, or with the same `R_LIBS_USER` set, run

```bash
python3 analysis/run.py --refit
```

Use `--rscript /path/to/Rscript` for another installation. Run
`Rscript --vanilla analysis/check_packages.R` to check dependencies without
installing anything. Inspect `output/refit/.in-progress/status.json` and
`logs/` during fitting. The refit checks Cox convergence and covariance
before publishing inference. Version and numerical-library differences can
affect fitted values, especially at variance boundaries. Consult the exported
diagnostics for convergence and singular-fit warnings.

## Interpretation and checks

- The primary analysis uses checkpoint 2000 and seed labels 10–14. It has
  13,672 evaluations and 9,331 attainments. The figure export also includes
  the 50% Neural Diving ablation, for 15,172 curve checks.
- Time to optimum (TTO) measures first attainment of the certified objective.
  Generation and measured overhead consume the original budget. A feasible
  initial schedule is available at generation end. Solver events occur after
  overhead. Nonattainment is censored at the budget.
- A run with no feasible incumbent receives 100% normalized primal integral
  (NPI) and zero optimal attainment (OA). The normalized primal–dual integral
  (NPDI) retains dual progress. GRB uses native heuristics and GRB/H disables them.
- For the 640-task comparison, seeds minimize mean capped elapsed proof time
  on the 320-task benchmark, with ties resolved by seed number. WARP 11 and
  CP-SAT 13 each have 15 observations, GRB 12 has 12, MS 11 has four and PI 14
  has five. The figure also includes CA-EDF 11 with four observations.
  The conditional comparisons average over each selected pair's observed
  problems. Earlier hourly cutoffs are descriptive.
- The runner verifies agreement between the primary metrics and figure curves
  and checks the 12-hour summaries against the selected-seed results. See
  `status.json`, `snapshot_manifest.json` and `figures/validation.json`.

If a checksum fails, check the filenames and restore the matching paper CSVs
or fit exports. If interrupted, confirm the run and its workers have stopped,
then move that mode's `.in-progress/` directory aside and repeat the command.
The last complete output remains in `latest/`. Use an unoptimized Python
interpreter so that numerical assertions remain enabled.
