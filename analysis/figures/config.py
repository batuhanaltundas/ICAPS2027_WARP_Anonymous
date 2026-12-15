"""Evaluation selections, labels, colors, and figure dimensions."""

from pathlib import Path

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = FIGURE_DIR.parent / "evaluation_results"
PUBLISHED_RUN_DIR = FIGURE_DIR.parent / "output" / "analysis" / "latest"
DEFAULT_OUTPUT_DIR = PUBLISHED_RUN_DIR / "figures"

SCALE_SPECS = {
    "r6_t20": (6, 20, 30.0),
    "r6_t40": (6, 40, 30.0),
    "r12_t80": (12, 80, 30.0),
    "r24_t160": (24, 160, 600.0),
    "r48_t160": (48, 160, 600.0),
    "r48_t320": (48, 320, 3600.0),
    "r96_t640": (96, 640, 43200.0),
}
PAPER_SCALES = [env for env in SCALE_SPECS if env != "r96_t640"]
PANEL_COLUMNS = 3
SEEDS = (10, 11, 12, 13, 14)
CHECKPOINT = 2000
EXPECTED_PROBLEMS = 50
ATOL = 1e-6
SUMMARY_MODES = ("mean_std", "median_iqr")
X_SCALES = ("linear", "log")
BAND_ALPHA = 0.2
INCUMBENT_Y_MAX = 110
TIME_LEFT = {
    "r6_t20": 0.01,
    "r6_t40": 0.01,
    "r12_t80": 0.1,
    "r24_t160": 1.0,
    "r48_t160": 1.0,
    "r48_t320": 10.0,
    "r96_t640": 10.0,
}
# Display limits are independent of the evaluation budgets above.
TIME_RIGHT = {
    environment: {20: 1.0, 40: 5.0}.get(tasks, budget)
    for environment, (_, tasks, budget) in SCALE_SPECS.items()
}
FIGURE_WIDTH = 210 / 25.4  # full A4 width, inches
PARTIAL_640_WIDTH = FIGURE_WIDTH / 3  # 70 mm single-column companion figure
MAX_FIGURE_HEIGHT = (297 / 4) / 25.4  # quarter of portrait A4
COMBINED_FONT_SIZE = 12
COMBINED_TICK_SIZE = 10
COMBINED_HEIGHT_SCALE = 0.75
COMBINED_PLOT_HEIGHT_SCALE = 1.25  # enlarge only the plotting area; footer stays fixed
COMBINED_WIDTH = FIGURE_WIDTH * 1.25
COMBINED_BLOCK_HEIGHT = (297 / 4) / 25.4  # reference grid height before the 25% reduction
PNG_DPI = 600
assert PAPER_SCALES and len(set(PAPER_SCALES)) == len(PAPER_SCALES)
assert set(PAPER_SCALES) <= set(SCALE_SPECS)

METHOD_LABELS = {
    "Gurobi_Empty_w_Heuristics": "Gurobi Empty w/ Heuristics",
    "Gurobi_Empty_wo_Heuristics": "Gurobi Empty w/o Heuristics",
    "Improved EDF": "Coded Heuristic",
    "CP-SAT": "CP-SAT",
    "neural_diving - c33_greedy": "Neural Diving (33% Greedy)",
    "neural_diving - c50_greedy": "Neural Diving (50% Greedy)",
    "neural_diving - c67_greedy": "Neural Diving (67% Greedy)",
    "hgt_edge_resnet_v3 - ws": "GNN (Warmstart)",
    "hgt_edge_resnet_v3 - ms": "GNN (Makespan)",
    "hgt_edge_resnet_v3 - primal_accept": "GNN (Primal Integral Accept)",
}
MAIN_METHODS = [
    "Gurobi Empty w/ Heuristics",
    "CP-SAT",
    "Coded Heuristic",
    "Neural Diving (33% Greedy)",
    "GNN (Warmstart)",
]
MAIN_LEGEND_LABELS = {
    "Coded Heuristic": "CA-EDF",
    "Neural Diving (33% Greedy)": "Neural Diving",
}

ABLATION_METHODS = [
    "GNN (Makespan)",
    "GNN (Primal Integral Accept)",
    "GNN (Warmstart)",
]
OPTIONAL_METHODS = {"CP-SAT"}
CORE_METHODS = set(METHOD_LABELS.values()) - OPTIONAL_METHODS
ABLATIONS = {
    "objective": dict(
        label="Training objective",
        methods=ABLATION_METHODS,
        incumbent_stem="objective_ablation",
        time_stem="objective_ablation_time_to_optimum_cdf",
    ),
    "neural_diving_percentage": dict(
        label="Neural Diving percentage",
        methods=[f"Neural Diving ({p}% Greedy)" for p in (33, 50, 67)],
        incumbent_stem="neural_diving_percentage_ablation",
        time_stem="neural_diving_percentage_ablation_time_to_optimum_cdf",
    ),
}
STYLES = {
    "Gurobi Empty w/ Heuristics": dict(
        label="GRB", color="#555555", marker="o", linestyle=(0, (3.0, 1.4))
    ),
    "Gurobi Empty w/o Heuristics": dict(
        label="Gurobi w/o heuristics", color="#888888", marker="p", linestyle="-."
    ),
    "Coded Heuristic": dict(
        label="CA-EDF", color="#B97700", marker="s", linestyle=(0, (5.0, 1.6))
    ),
    "Neural Diving (33% Greedy)": dict(
        label="Neural Diving (33% greedy)", color="#0072B2", marker="D", linestyle=":"
    ),
    "GNN (Warmstart)": dict(label="WARP (Ours)", color="#D62728", marker="^", linestyle="-"),
    "GNN (Makespan)": dict(
        label="Makespan objective", color="#7B2CBF", marker="P", linestyle=(0, (0.9, 1.3))
    ),
    "GNN (Primal Integral Accept)": dict(
        label="Primal-integral objective", color="#0072B2", marker="X",
        linestyle=(0, (3.2, 1.2, 0.8, 1.2, 0.8, 1.2))
    ),
    "CP-SAT": dict(
        label="CP-SAT", color="#009E73", marker="h", linestyle=(0, (3.2, 1.2, 0.8, 1.2))
    ),
    "Neural Diving (50% Greedy)": dict(
        label="Neural Diving (50% greedy)", color="#56B4E9", marker="s", linestyle="--"
    ),
    "Neural Diving (67% Greedy)": dict(
        label="Neural Diving (67% greedy)", color="#009E73", marker="^", linestyle="-."
    ),
}

PLOT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.65,
    "lines.linewidth": 1.35,
    "lines.markersize": 2.8,
    "lines.markeredgewidth": 0.8,
    # Keep dash lengths in physical points, including in the narrow 640-task panels.
    "lines.scale_dashes": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "figure.dpi": 150,
    "savefig.dpi": PNG_DPI,
}
