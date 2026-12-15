"""Shared settings for the warm-start analysis."""

BUDGETS = {
    "r6_t20": 30,
    "r6_t40": 30,
    "r12_t80": 30,
    "r24_t160": 600,
    "r48_t160": 600,
    "r48_t320": 3600,
    "r96_t640": 43200,
}
SEEDS = [10, 11, 12, 13, 14]
CHECKPOINT = 2000
MAX_640_PROBLEM = 15


def included_problem(scale, problem_index):
    """Keep the agreed 640-task cohort; leave other scales unchanged."""
    return scale != "r96_t640" or 1 <= float(problem_index) <= MAX_640_PROBLEM

BASELINES = {
    "Gurobi_Empty_wo_Heuristics": "Gurobi Empty w/o Heuristics",
    "Gurobi_Empty_w_Heuristics": "Gurobi Empty w/ Heuristics",
    "Improved EDF": "Improved EDF",
    "CP-SAT": "CP-SAT",
}
DIVING = {
    "c33_greedy": "Neural Diving (33% Greedy)",
    "c67_greedy": "Neural Diving (67% Greedy)",
}
GNN = {
    "ms": "GNN (Makespan)",
    "primal_accept": "GNN (Primal Integral Accept)",
    "ws": "GNN (Warmstart)",
}
METHODS = list(BASELINES.values()) + list(DIVING.values()) + list(GNN.values())
INITIAL_METHODS = ["Improved EDF", "GNN (Makespan)", "GNN (Primal Integral Accept)", "GNN (Warmstart)"]
INITIAL_METRICS = ("initial_feasibility", "initial_task_coverage", "initial_makespan")
HEADINGS = [
    ["Gurobi Empty", "w/o heuristics"],
    ["Gurobi Empty", "w/ heuristics"],
    ["CA-EDF"],
    ["CP-SAT"],
    ["Neural dive", "33% greedy"],
    ["Neural dive", "67% greedy"],
    ["GNN", "makespan"],
    ["GNN", "primal integral"],
    ["GNN", "warmstart"],
]
METRICS = {
    "time": "TotalTime",
    # "pdi": "PrimalDualIntegral",  # Raw integrals omitted from this paper.
    "pdi_normalized": "NormalizedPDI",
    # "primal_raw": "PrimalIntegral",
    "primal": "NormalizedPrimalIntegral",
    "optima": "OptimalReached",
}
TITLES = {
    "time": "Time to optimum (s), capped",
    "pdi": "PDI, raw",
    "pdi_normalized": "PDI, normalized (%)",
    "primal_raw": "Primal, raw",
    "primal": "Primal, normalized (%)",
    "optima": "Optima reached (%)",
    "initial_feasibility": "Initial fully feasible (%)",
    "initial_task_coverage": "Initial tasks feasible (%)",
    "initial_makespan": "Initial makespan (fully feasible)",
}
ALPHA = 0.05


SEEDS = tuple(SEEDS)
FOLLOWUP_BUDGETS = {scale: budget for scale, budget in BUDGETS.items() if scale != "r96_t640"}


def input_name(scale):
    return f"warmstart_eval_problem_set_{scale}_s15_f35_tw15_w25_no_capacity_schedule_first.csv"


def method_label(method):
    return {"Improved EDF": "CA-EDF", "EDF": "CA-EDF", "MS": "GNN Makespan",
            "Primal": "GNN Primal Integral", "WS": "GNN Warmstart",
            "GNN (Primal Integral Accept)": "GNN (Primal Integral)"}.get(method, method)
