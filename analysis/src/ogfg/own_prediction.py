"""Equal-flexibility held-out prediction on frozen primary programme scores."""
import numpy as np
import pandas as pd

from .own_designation import membership_digest

FEATURES = {"marginal": (), "depth": ("log2_umi",), "target": ("kappa_tilde",),
            "joint": ("kappa_tilde", "log2_umi"), "calibration_marginal": (),
            "calibration_depth": ("log2_umi",)}


def guide_folds(sizes, target_index, seed=20260908, folds=5):
    labels = []
    for g, n in enumerate(sizes):
        order = np.random.default_rng(np.random.SeedSequence([seed, 9403, target_index, g])).permutation(n)
        assigned = np.empty(n, dtype=np.int64)
        assigned[order] = np.arange(n) % folds
        labels.append(assigned)
    return np.concatenate(labels)


def linear_fit(x, y):
    """OLS with training-only transforms; reject rank loss explicitly."""
    centre = x.mean(axis=0)
    scale = x.std(axis=0)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (scale <= 0).any():
        return dict(available=False, rank=0, reason="nonfinite or constant predictor", centre=centre, scale=scale)
    design = np.column_stack([np.ones(len(x)), (x - centre) / scale])
    rank = int(np.linalg.matrix_rank(design))
    if rank != design.shape[1]:
        return dict(available=False, rank=rank, reason="rank-deficient design", centre=centre, scale=scale)
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    raw = coefficients[1:] / scale[:, None]
    intercept = coefficients[0] - centre @ raw
    return dict(available=True, rank=rank, reason="", centre=centre, scale=scale,
                intercept=intercept, coefficient=raw, standardised_coefficient=coefficients)


def predict(fit, x):
    return fit["intercept"] + x @ fit["coefficient"]


def prediction_tables(payload, seed=20260908, folds=5):
    """Keep all test rows, all programmes and every model, including unavailable."""
    sizes = [len(payload[f"g{g}_z"]) for g in range(4)]
    gids = np.repeat(np.arange(4), sizes)
    cells = np.concatenate([payload[f"g{g}_cells"] for g in range(4)])
    z = np.vstack([payload[f"g{g}_z"] for g in range(4)])
    umi = np.concatenate([payload[f"g{g}_umi"] for g in range(4)]).astype(float)
    cp = np.concatenate([payload[f"g{g}_target_cp10k"] for g in range(4)])
    baseline = float(payload["calibration_target_cp10k"].mean())
    target_available = bool(np.isfinite(baseline) and baseline > 0)
    predictors = dict(log2_umi=np.log2(umi), kappa_tilde=1 - cp / baseline if target_available else np.full(len(cp), np.nan))
    cal_predictors = dict(log2_umi=np.log2(payload["calibration_umi"].astype(float)))
    fold_ids = guide_folds(sizes, int(payload["target_index"]), seed, folds)
    membership, fits, coefficients, losses = [], [], [], []
    for g in range(4):
        for fold in range(folds):
            test = (gids == g) & (fold_ids == fold)
            train = (gids == g) & (fold_ids != fold)
            membership.append(dict(guide=f"g{g + 1}", Guide=str(payload["guide_ids"][g]), fold=fold,
                test_cells=int(test.sum()), train_cells=int(train.sum()),
                test_sha256=membership_digest(cells[test]), train_sha256=membership_digest(cells[train])))
    fixed = {}
    for model, features in FEATURES.items():
        calibration = model.startswith("calibration_")
        for fold in ([-1] if calibration else range(folds)):
            training = np.ones(len(payload["calibration_z"]), dtype=bool) if calibration else fold_ids != fold
            training_ids = payload["calibration_cells"] if calibration else cells[training]
            source = cal_predictors if calibration else predictors
            y = payload["calibration_z"] if calibration else z[training]
            x = np.column_stack([source[f] for f in features]) if features else np.empty((len(training), 0))
            if not calibration:
                x = x[training]
            if "kappa_tilde" in features and not target_available:
                fit = dict(available=False, rank=0, reason="zero or nonfinite calibration target mean",
                           centre=np.full(len(features), np.nan), scale=np.full(len(features), np.nan))
            else:
                fit = linear_fit(x, y)
            info = dict(model=model, fold=fold, training_population="calibration" if calibration else "guides",
                        parameters=len(features) + 1, train_cells=len(training_ids),
                        train_sha256=membership_digest(training_ids), rank=fit["rank"],
                        available=fit["available"], reason=fit["reason"])
            for f in ("log2_umi", "kappa_tilde"):
                info[f + "_centre"] = float(fit["centre"][features.index(f)]) if f in features else np.nan
                info[f + "_scale"] = float(fit["scale"][features.index(f)]) if f in features else np.nan
            fits.append(info)
            if fit["available"]:
                for p, programme in enumerate(payload["names"]):
                    row = dict(model=model, fold=fold, programme=str(programme), intercept=float(fit["intercept"][p]))
                    for f in ("log2_umi", "kappa_tilde"):
                        row["coefficient_" + f] = float(fit["coefficient"][features.index(f), p]) if f in features else 0.0
                    coefficients.append(row)
            if calibration:
                fixed[model] = fit
            for evaluation_fold in (range(folds) if calibration else [fold]):
                for g in range(4):
                    test = (fold_ids == evaluation_fold) & (gids == g)
                    if fit["available"]:
                        xtest = np.column_stack([predictors[f][test] for f in features]) if features else np.empty((test.sum(), 0))
                        squared = (z[test] - predict(fit, xtest)) ** 2
                        sse = squared.sum(axis=0)
                    else:
                        sse = np.full(z.shape[1], np.nan)
                    for p, programme in enumerate(payload["names"]):
                        losses.append(dict(model=model, fold=evaluation_fold, guide=f"g{g + 1}",
                            Guide=str(payload["guide_ids"][g]), programme=str(programme),
                            test_cells=int(test.sum()), sse=float(sse[p]), available=fit["available"]))
    correlation = float(np.corrcoef(predictors["log2_umi"], predictors["kappa_tilde"])[0, 1]) if target_available and np.std(cp) > 0 else np.nan
    baseline_info = dict(calibration_cells=len(payload["calibration_z"]),
        calibration_target_nonzero=int(np.count_nonzero(payload["calibration_target_cp10k"])),
        calibration_target_detection=float(np.mean(payload["calibration_target_cp10k"] > 0)),
        calibration_target_cp10k_mean=baseline, target_models_available=target_available,
        guide_cells=len(z), programmes=z.shape[1], predictor_correlation=correlation)
    return (pd.DataFrame(membership), pd.DataFrame(fits), pd.DataFrame(coefficients),
            pd.DataFrame(losses), baseline_info, fixed)


def aggregate_losses(losses, folds=5):
    rows = []
    for (model, guide, programme), group in losses.groupby(["model", "guide", "programme"], sort=False):
        if len(group) != folds or set(group.fold) != set(range(folds)):
            raise ValueError("Each model must evaluate the same five folds")
        available = bool(group.available.all() and np.isfinite(group.sse).all() and group.test_cells.gt(0).all())
        rows.append(dict(model=model, guide=guide, programme=programme, test_cells=int(group.test_cells.sum()),
                         available=available, mse=float(group.sse.sum() / group.test_cells.sum()) if available else np.nan))
    table = pd.DataFrame(rows)
    result = {}
    for model, group in table.groupby("model", sort=False):
        result[model] = float(group.mse.mean()) if group.available.all() else np.nan
    return table, result


def prediction_summary(losses):
    rows = []
    for name, a, b in (("target-depth", "target", "depth"), ("joint-depth", "joint", "depth"),
                       ("joint-target", "joint", "target"), ("depth-marginal", "depth", "marginal"),
                       ("calibration_depth-calibration_marginal", "calibration_depth", "calibration_marginal")):
        delta = losses["mse_" + a] - losses["mse_" + b]
        good = np.isfinite(delta)
        values = delta[good].to_numpy()
        normalised = delta / losses.mse_marginal.where(losses.mse_marginal > 0)
        rows.append(dict(comparison=name, denominator=len(losses), available=int(good.sum()),
            unavailable=int((~good).sum()), mean=float(np.mean(values)) if len(values) else np.nan,
            median=float(np.median(values)) if len(values) else np.nan,
            minimum=float(np.min(values)) if len(values) else np.nan,
            maximum=float(np.max(values)) if len(values) else np.nan,
            fraction_negative=float(np.mean(values < 0)) if len(values) else np.nan,
            negative_lower=int(np.sum(values < 0)), negative_upper=int(np.sum(values < 0) + (~good).sum()),
            fraction_negative_lower=float(np.sum(values < 0) / len(losses)),
            fraction_negative_upper=float((np.sum(values < 0) + (~good).sum()) / len(losses)),
            normalised_available=int(normalised.notna().sum()),
            normalised_mean=float(normalised.mean()) if normalised.notna().any() else np.nan,
            normalised_median=float(normalised.median()) if normalised.notna().any() else np.nan))
    return pd.DataFrame(rows)
