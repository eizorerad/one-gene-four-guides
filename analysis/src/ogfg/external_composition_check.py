"""Independent direct-row/SciPy reconstruction for external-composition-v1.

Does not import model fitting, aggregation, transfer, pooling or decomposition.
Shared score preparation is separately hash-bridged to the historical exports.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, cosine, euclidean

MODEL_METRICS = ["same", "other", "E", "same_RMSE", "other_RMSE", "construction_norm", "reference_norm"]
TRANSFER_METRICS = ["cosine", "mse", "rmse", "query_norm", "reference_norm", "same_cosine",
                    "same_mse", "same_rmse", "excess_cosine"]


def check_unit(d, folder, cfg):
    labels = ["g1", "g2", "g3"]
    identities = pd.read_csv(folder / "cell_index.csv")
    by_id = []
    for i, label in enumerate(labels):
        saved = identities.loc[identities.guide == label].sort_values("position_in_source")
        assert np.array_equal(saved.Guide, np.repeat(d["ids"][i], len(saved)))
        positions = pd.Index(d["cells"][i]).get_indexer(saved.cell)
        assert np.array_equal(positions, np.arange(len(d["groups"][i])))
        by_id.append(d["groups"][i][positions])
    real = pd.read_csv(folder / "observed_partitions.csv")
    sim = pd.read_csv(folder / "simulations.csv.gz").query("simulation == 0")
    fits = pd.read_csv(folder / "fit_summary.csv")
    axes = pd.read_csv(folder / "axes.csv")
    statuses = pd.read_csv(folder / "model_status.csv")
    transfer = pd.read_csv(folder / "transfer_partitions.csv.gz")
    combo = pd.read_csv(folder / "combination_summary.csv").set_index(["split", "heldout", "k", "sources"])
    decomp = pd.read_csv(folder / "decomposition.csv").set_index(["split", "heldout", "k", "sources"])
    indices = []
    with np.load(folder / "assessment_indices.npz", allow_pickle=False) as saved_indices:
        for i, g in enumerate(by_id):
            size = len(g) - int(np.floor(cfg.fit_fraction * len(g)))
            perms = np.array([np.random.default_rng(np.random.SeedSequence(
                [cfg.seed, 5002, d["target_index"], r, i])).permutation(size) for r in range(cfg.repeats)])
            ref, build = perms[:, :60], perms[:, 60:120]
            assert all(len(set(a) | set(b)) == 120 for a, b in zip(ref, build))
            assert np.array_equal(build, saved_indices[f"build_g{i+1}"])
            assert np.array_equal(ref, saved_indices[f"reference_g{i+1}"])
            indices.append((build, ref))

    def direct(groups):
        rows = []
        for r in range(cfg.repeats):
            a = np.array([g[ix[0][r]].mean(axis=0) - d["build"] for g, ix in zip(groups, indices)])
            b = np.array([g[ix[1][r]].mean(axis=0) - d["eval"] for g, ix in zip(groups, indices)])
            angular = cdist(a, b, "cosine")
            errors = cdist(a, b, "euclidean") / np.sqrt(len(d["names"]))
            diag = np.eye(3, dtype=bool)
            same, other = angular[diag].mean(), angular[~diag].mean()
            rows.append([same, other, other-same, errors[diag].mean(), errors[~diag].mean(),
                         np.linalg.norm(a, axis=1).mean(), np.linalg.norm(b, axis=1).mean()])
        return np.array(rows)

    def transfer_metrics(q, ref, same):
        return np.array([[cosine(x, y), euclidean(x, y)**2 / len(x), euclidean(x, y) / np.sqrt(len(x)),
                          euclidean(x, np.zeros_like(x)), euclidean(y, np.zeros_like(y)),
                          cosine(z, y), euclidean(z, y)**2 / len(z), euclidean(z, y) / np.sqrt(len(z)),
                          cosine(x, y)-cosine(z, y)] for x, y, z in zip(q, ref, same)])

    maxima = dict(observed=0., simulated=0., fitting=0., transfer=0., combination=0., decomposition=0., identity=0.)
    model_cases = transfer_cases = 0

    def close(label, a, b):
        error = float(np.max(np.abs(np.asarray(a, dtype=float)-np.asarray(b, dtype=float))))
        assert np.isfinite(error) and error < 1e-10, (d["target"], label, error)
        maxima[label] = max(maxima[label], error)

    with np.load(folder / "split_orders.npz", allow_pickle=False) as orders:
        for split in range(cfg.splits):
            fitting, assessment = [], []
            for i, g in enumerate(by_id):
                order = orders[f"split{split:02d}_g{i+1}"]
                seed = ([cfg.seed, 5001, d["target_index"], i] if split == 0 else
                        [cfg.seed, 6001, d["target_index"], split, i])
                assert np.array_equal(order, np.random.default_rng(np.random.SeedSequence(seed)).permutation(len(g)))
                cut = int(np.floor(cfg.fit_fraction * len(g)))
                assert set(order[:cut]).isdisjoint(order[cut:])
                fitting.append(g[order[:cut]])
                assessment.append(g[order[cut:]])
            close("observed", direct(assessment),
                  real.loc[real.split == split].sort_values("repeat")[MODEL_METRICS])
            R = np.array([g.mean(axis=0)-d["cal"] for g in fitting])
            fit = fits.loc[fits.split == split].sort_values("guide")
            close("fitting", R, fit[d["names"]])
            axis_row = axes.loc[axes.split == split].iloc[0]
            axis = axis_row[d["names"]].to_numpy(float)
            values, vectors = np.linalg.eigh(R @ R.T)
            singular = np.sqrt(np.maximum(values, 0))
            identified = singular[-1] > 1e-12 and singular[-1] > singular[-2]*(1+1e-8)
            assert bool(identified) == bool(axis_row.identified)
            if identified:
                alternative = R.T @ vectors[:, -1]
                alternative /= np.linalg.norm(alternative)
                assert abs(abs(axis @ alternative)-1) < 1e-10
            close("fitting", R @ axis, fit.amplitude)
            close("fitting", np.linalg.norm(R, axis=1), fit.fitting_norm)
            for case in statuses.loc[statuses.split == split].itertuples():
                strength = R @ axis if case.scenario == "fitted" else np.linalg.norm(R, axis=1)
                available = case.scenario == "zero" or (identified and (strength > 1e-12).all())
                assert (case.status == "available") == bool(available)
                if not available:
                    continue
                means = np.zeros_like(R) if case.scenario == "zero" else strength[:, None]*axis
                artificial = []
                for i, g in enumerate(fitting):
                    residual = (g-g.mean(axis=0))*np.sqrt(len(g)/(len(g)-1))
                    assert np.allclose(residual.T@residual/len(g), np.cov(g, rowvar=False), atol=1e-10, rtol=0)
                    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 5003, d["target_index"], 0, i]))
                    artificial.append(residual[rng.integers(0, len(g), size=len(assessment[i]))]+means[i]+d["cal"])
                expected = sim.loc[(sim.split == split) & (sim.scenario == case.scenario)]
                assert len(expected) == 1
                close("simulated", direct(artificial).mean(axis=0), expected.iloc[0][MODEL_METRICS])
                model_cases += 1

            means = [g.sum(axis=0)/len(g) for g in assessment]
            variances = [np.sum((g-mu)**2)/((len(g)-1)*len(d["names"])) for g, mu in zip(assessment, means)]
            mismatches = {1: [], 2: []}
            for h in range(3):
                ref = assessment[h][indices[h][1]].mean(axis=1)-d["eval"]
                same = assessment[h][indices[h][0]].mean(axis=1)-d["build"]
                baseline = None
                for k in (1, 2):
                    members = []
                    for sources in combinations([g for g in range(3) if g != h], k):
                        cells = np.concatenate([assessment[g][indices[g][0][:, :60//k]] for g in sources], axis=1)
                        assert cells.shape[1] == 60 and h not in sources
                        query = cells.mean(axis=1)-d["build"]
                        got = transfer_metrics(query, ref, same)
                        members.append(got)
                        key = (split, labels[h], k, "+".join(labels[g] for g in sources))
                        close("combination", got.mean(axis=0), combo.loc[key, TRANSFER_METRICS])
                        mismatch = np.sum((sum(means[g] for g in sources)/k-means[h]-d["build"]+d["eval"])**2)/len(d["names"])
                        source_noise = sum(variances[g]*(k/60-1/len(assessment[g]))/k**2 for g in sources)
                        ref_noise = variances[h]*(1/60-1/len(assessment[h]))
                        close("decomposition", [mismatch, source_noise, ref_noise, mismatch+source_noise+ref_noise],
                              decomp.loc[key, ["mean_mismatch", "source_sampling", "reference_sampling", "expected_mse"]])
                        mismatches[k].append(mismatch)
                        transfer_cases += cfg.repeats
                    values = np.mean(members, axis=0)
                    if baseline is None:
                        baseline = values.copy()
                    expected = transfer.loc[(transfer.split == split) & (transfer.heldout == labels[h]) & (transfer.k == k)].sort_values("repeat")
                    close("transfer", np.column_stack([values, values[:, :3]-baseline[:, :3]]),
                          expected[TRANSFER_METRICS+["delta_cosine", "delta_mse", "delta_rmse"]])
            C = np.sum((d["eval"]-d["build"])**2)/len(d["names"])
            close("identity", np.mean(mismatches[2])-C, .75*(np.mean(mismatches[1])-C))
    return dict(observed_partitions=cfg.splits*cfg.repeats, simulated_datasets=model_cases,
                transfer_comparisons=transfer_cases, **{"maximum_"+k+"_error":v for k,v in maxima.items()})
