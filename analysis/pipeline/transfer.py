"""Rebuild cell memberships and compare held-out guides at a fixed 60-cell budget."""

from study import ROOT, RUNS, CHECKS, PAPER, CORES, BASE
from ogfg import common_direction as cd, guide_transfer as gt
from concurrent.futures import ProcessPoolExecutor
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(BASE.parent / "scripts"))
import results

cfg = cd.Settings()
folder = RUNS / results.TRANSFER.name
results.TRANSFER = folder


def estimate(d):
    weights = [
        cd.sample_weights(
            len(g) - int(np.floor(cfg.fit_fraction * len(g))), d["target_index"], i, cfg
        )
        for i, g in enumerate(d["groups"])
    ]
    observed, orders = [], {}
    for split in range(cfg.splits):
        _, assessment, ordering = cd.split_cells(d, split, cfg)
        for i, order in enumerate(ordering):
            orders[f"split{split:02d}_g{i + 1}"] = order
        real = cd.evaluate_real(d, assessment, weights)
        observed.append(real.rename_axis("repeat").reset_index().assign(split=split))
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)
        pd.concat(
            [
                pd.DataFrame(
                    dict(
                        guide=f"g{i + 1}",
                        position_in_source=np.arange(len(cells)),
                        cell=cells,
                    )
                )
                for i, cells in enumerate(d["cells"])
            ]
        ).to_csv(path / "cell_index.csv", index=False)
        pd.concat(observed).to_csv(path / "observed_partitions.csv", index=False)
        np.savez(path / "split_orders.npz", **orders)
        tables = gt.run_target(d, cfg, path)
    print(d["target"], flush=True)
    return {
        k: tables[k].assign(target=d["target"])
        for k in ("combination_summary", "decomposition")
    }


if __name__ == "__main__":
    folder.mkdir(exist_ok=True)
    panel = sorted(cd.load_yaml(ROOT / "config/cohort.yml")["genes"])
    data, _, _ = cd.prepare_data(ROOT, panel, cfg)
    with ProcessPoolExecutor(max_workers=min(CORES, len(data))) as pool:
        parts = list(pool.map(estimate, data.values()))
    for k in parts[0]:
        df = pd.concat([r[k] for r in parts])
        df[["target", *df.columns.drop("target")]].to_csv(
            folder / f"{k}.csv", index=False
        )
    delta, summary = results.transfer()
    delta.to_csv(CHECKS / "paired_changes.csv")
    summary.to_csv(PAPER / "pool.csv")
    mismatch = df.groupby(["target", "split", "k"]).mean_mismatch.mean().unstack()
    mismatch["ratio"] = mismatch[3] / mismatch[1]
    mismatch["estimated_offset"] = 3 * mismatch[3] - 2 * mismatch[1]
    mismatch.to_csv(CHECKS / "mean_mismatch.csv")
