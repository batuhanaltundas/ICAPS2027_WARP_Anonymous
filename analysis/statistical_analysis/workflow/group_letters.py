"""Display the significance decisions already computed by R."""
from string import ascii_lowercase

import pandas as pd

from .settings import ALPHA


def letters_for(ranked_methods, significant_pairs):
    """Split groups at significant pairs and remove redundant subsets."""
    groups = [frozenset(ranked_methods)]
    for first, second in significant_pairs:
        split = []
        for group in groups:
            if first in group and second in group:
                split.extend([group - {first}, group - {second}])
            else:
                split.append(group)
        groups = [group for group in dict.fromkeys(split)
                  if not any(group < other for other in split)]

    ordered = []
    for method in ranked_methods:
        for group in groups:
            if method in group and group not in ordered:
                ordered.append(group)

    letters = {method: [] for method in ranked_methods}
    for number, group in enumerate(ordered):
        cycle, letter = divmod(number, len(ascii_lowercase))
        label = "." * cycle + ascii_lowercase[letter]
        for method in group:
            letters[method].append(label)
    return {method: "".join(labels) for method, labels in letters.items()}


def write_groups(results, metrics):
    for metric in metrics:
        estimates = pd.read_csv(results / f"{metric}_estimates.csv")
        comparisons = pd.read_csv(results / f"{metric}_comparisons.csv")
        rows = []
        for scale, cells in estimates.groupby("Environment", sort=False):
            if metric == "initial_makespan" and len(cells) < 2:
                continue
            higher_is_better = ("optima", "time", "initial_feasibility", "initial_task_coverage")
            best_first = cells.sort_values("Estimate", ascending=metric not in higher_is_better,
                                           kind="stable")["Method"].tolist()
            significant = comparisons.loc[
                comparisons["Environment"].eq(scale) & comparisons["AdjustedP"].lt(ALPHA),
                ["First", "Second"],
            ]
            letters = letters_for(best_first, significant.itertuples(index=False, name=None))
            for method in cells["Method"]:
                rows.append({"Environment": scale, "Method": method, "Group": letters[method]})
        pd.DataFrame(rows, columns=["Environment", "Method", "Group"]).to_csv(
            results / f"{metric}_groups.csv", index=False)
