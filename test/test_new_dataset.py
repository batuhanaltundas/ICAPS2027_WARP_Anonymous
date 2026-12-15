import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import inspect

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

# ========= YOU FILL THIS =========
# Map each directory to its TW percentage (use 10 for 10%, not 0.10)
PROB_SIZE = 'r6t20'

if PROB_SIZE == 'r6t20':
    # TW_MAP = {
    #     # 'data/problem_set_r6_t20_s15_f35_tw0_capacity_test': 0,
    #     'data/problem_set_r6_t20_s15_f35_tw10_capacity_test': 10,
    #     'data/problem_set_r6_t20_s15_f35_tw25_capacity_test': 25,
    #     'data/problem_set_r6_t20_s15_f35_tw50_capacity_test': 50,
    #     'data/problem_set_r6_t20_s15_f35_tw75_capacity_test': 75,
    #     'data/problem_set_r6_t20_s15_f35_tw90_capacity_test': 90
    # }
    TW_MAP = {
        # 'data/problem_set_r6_t20_s15_f35_tw0_capacity_test': 0,
        '../data/problem_set_r6_t20_s15_f35_tw15_w80_capacity_test': 10,
        '../data/problem_set_r6_t20_s15_f35_tw15_w90_capacity_test': 25,
        '../data/problem_set_r6_t20_s15_f35_tw25_w80_capacity_test': 50,
        '../data/problem_set_r6_t20_s15_f35_tw25_w90_capacity_test': 75
    }
elif PROB_SIZE == 'r3t10':
    TW_MAP = {
        # 'data/problem_set_r6_t20_s15_f35_tw0_capacity_test': 0,
        'data/problem_set_r3_t10_s15_f35_tw10_capacity_test': 10,
        'data/problem_set_r3_t10_s15_f35_tw25_capacity_test': 25,
        'data/problem_set_r3_t10_s15_f35_tw50_capacity_test': 50,
        'data/problem_set_r3_t10_s15_f35_tw75_capacity_test': 75,
        'data/problem_set_r3_t10_s15_f35_tw90_capacity_test': 90
    }
else:
    TW_MAP = {}
# Which metrics to pull from each *_info.json
METRICS = [
    "sol_time", "presolve_time", "total_time",
    "nnodes", "num_sol",
]
OUT_DIR = Path("schedule_data/test_train_data")

# ================================

def find_info_files(root_dir: Path):
    # Recursively find files ending with _info.json
    return sorted(root_dir.rglob("*_info.json"))

def collect_rows():
    rows = []
    for d, tw in TW_MAP.items():
        dpath = Path(d)
        if not dpath.exists():
            print(f"[WARN] directory not found: {dpath}")
            continue
        for f in find_info_files(dpath):
            try:
                with open(f, "r") as fh:
                    data = json.load(fh)
            except Exception as e:
                print(f"[WARN] skip {f}: {e}")
                continue

            row = {"tw_percent": float(tw), "dir": str(dpath), "file": f.name}
            # copy known metrics if present; fill NaN otherwise
            for k in METRICS:
                row[k] = data.get(k, np.nan)

            # convenience: if ratio missing but num_* present, compute it
            if np.isnan(row.get("ratio", np.nan)):
                nv, nc = row.get("num_vars", np.nan), row.get("num_cons", np.nan)
                if not np.isnan(nv) and nv != 0 and not np.isnan(nc):
                    row["ratio"] = float(nc) / float(nv)

            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["tw_percent", "dir", "file"]).reset_index(drop=True)
    return df

def plot_time_summary(df: pd.DataFrame, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    time_metrics = [m for m in ["presolve_time", "sol_time", "total_time"] if m in df.columns]
    if not time_metrics:
        print("[WARN] no time metrics found to summarize")
        return

    # group and compute mean/std
    g = df.groupby("tw_percent").agg({m: ["mean", "std"] for m in time_metrics})
    # flatten columns: ('sol_time','mean') -> 'sol_time_mean'
    g.columns = ["_".join(col) for col in g.columns]
    g = g.reset_index()

    plt.figure()
    x = g["tw_percent"].values
    for m in time_metrics:
        plt.errorbar(
            x,
            g[f"{m}_mean"].values,
            yerr=g[f"{m}_std"].values,
            fmt="-o",
            capsize=3,
            label=m
        )

    plt.xlabel("TW (%)")
    plt.ylabel("Time (s)")
    plt.title("Average ± STD of Times vs TW (%)")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend(title="Metric")
    plt.tight_layout()
    out = outdir / f"tw_time_summary_{PROB_SIZE}.png"
    plt.savefig(out, dpi=160)
    plt.close()
    print(f"[saved] {out}")


def summarize(df: pd.DataFrame):
    aggs = {m: ["mean", "std", "count"] for m in METRICS if m in df.columns}
    g = df.groupby("tw_percent", as_index=False).agg(aggs)
    # flatten MultiIndex columns
    cols = ["tw_percent"]
    for m in METRICS:
        if m in df.columns:
            cols += [f"{m}_mean", f"{m}_std", f"{m}_count"]
    g.columns = cols
    return g

def plot_metric(df: pd.DataFrame, metric: str, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    tws = sorted(df["tw_percent"].unique())
    plt.figure()

    # scatter all instances (jitter x a bit when multiple points share the same TW)
    for tw in tws:
        sub = df[df["tw_percent"] == tw]
        xs = np.full(len(sub), tw, dtype=float)
        if len(sub) > 1:
            xs = xs + (np.random.rand(len(sub)) - 0.5) * (0.6 if len(tws) > 1 else 0.2)
        ys = sub[metric].astype(float).values
        plt.scatter(xs, ys, alpha=0.6)

    # mean ± std per TW
    grp = df.groupby("tw_percent")[metric].agg(["mean", "std"]).reset_index()
    plt.errorbar(grp["tw_percent"], grp["mean"], yerr=grp["std"], fmt="-o")

    plt.xlabel("Has Time Window (%)")
    plt.ylabel(metric)
    plt.title(f"{metric} vs TW (%)")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    out = outdir / f"tw_{metric}_{PROB_SIZE}.png"
    plt.savefig(out, dpi=600)
    plt.close()
    print(f"[saved] {out}")

def main():
    df = collect_rows()
    if df.empty:
        print("No *_info.json found. Check TW_MAP paths.")
        return
    df.to_csv("tw_instances.csv", index=False)
    print("[saved] tw_instances.csv")

    summ = summarize(df)
    # summ.to_csv("tw_summary.csv", index=False)
    print("[saved] tw_summary.csv")

    for m in METRICS:
        if m in df.columns:
            plot_metric(df, m, OUT_DIR)

    plot_time_summary(df, OUT_DIR)

if __name__ == "__main__":
    main()
