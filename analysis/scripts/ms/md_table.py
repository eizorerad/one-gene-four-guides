"""Print a CSV of a run (or a pandas frame) as a markdown table, for the series' reports. Writes nothing.

    python scripts/ms/md_table.py results/runs/<run>/strata.csv line,pathway,cells,nt_cells
"""
import sys

import pandas as pd


def fmt(value):
    if isinstance(value, float):
        if value != value:
            return "—"
        return f"{value:,.0f}" if abs(value) >= 1000 and float(value).is_integer() else f"{value:.4g}"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def markdown(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *rows])


if __name__ == "__main__":
    table = pd.read_csv(sys.argv[1])
    if len(sys.argv) > 2:
        table = table[sys.argv[2].split(",")]
    print(markdown(table))
